"""JAX all-points CBF baseline for the Jaco2 Cartesian benchmark.

The point cloud is kept as one fixed-shape batch. Geometry, capsule-point
Jacobians, CBF rows, and the QP solve are all expressed as JAX arrays so this
provides an OSCBF-style baseline rather than a Python per-point loop.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import qpax


def _rotation_matrix(orientation_wxyz):
    w, x, y, z = orientation_wxyz
    return jnp.asarray((
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    ))


@jax.jit
def _build_rows(points, center, orientation_wxyz, radius, half_segment,
                center_linear, angular, query_range, safe_distance, alpha):
    rotation = _rotation_matrix(orientation_wxyz)
    axis = rotation[:, 2]
    endpoint_a = center - axis * half_segment
    segment = axis * (2.0 * half_segment)
    segment_squared = jnp.maximum(jnp.dot(segment, segment), 1e-12)
    fractions = jnp.clip(((points - endpoint_a) @ segment) / segment_squared, 0.0, 1.0)
    axis_points = endpoint_a + fractions[:, None] * segment
    offsets = axis_points - points
    axis_distances = jnp.linalg.norm(offsets, axis=1)
    valid_geometry = axis_distances > 1e-9
    distances = axis_distances - radius
    valid = valid_geometry & jnp.isfinite(distances) & (distances <= query_range)
    normals = offsets / jnp.maximum(axis_distances[:, None], 1e-12)
    capsule_points = axis_points - radius * normals

    shape_angular = angular - jnp.outer(axis, axis @ angular)
    lever = capsule_points - center
    cross_terms = jnp.cross(shape_angular.T[None, :, :], lever[:, None, :])
    point_jacobians = center_linear[None, :, :] + jnp.transpose(cross_terms, (0, 2, 1))
    rows = jnp.einsum("ni,nij->nj", normals, point_jacobians)
    h_values = distances - safe_distance
    # qpax uses G x <= h. Convert A x >= -alpha*h to -A x <= alpha*h.
    qp_rows = jnp.where(valid[:, None], -rows, 0.0)
    qp_bounds = jnp.where(valid, alpha * h_values, 1.0e6)
    return qp_rows, qp_bounds, h_values, valid, capsule_points, normals, distances


@jax.jit
def _solve_qp(q_matrix, linear_term, inequality_matrix, upper_bounds,
              solver_tol):
    empty_a = jnp.empty((0, q_matrix.shape[0]), dtype=q_matrix.dtype)
    empty_b = jnp.empty((0,), dtype=q_matrix.dtype)
    return qpax.solve_qp(
        q_matrix,
        linear_term,
        empty_a,
        empty_b,
        inequality_matrix,
        upper_bounds,
        solver_tol=solver_tol,
    )


def _projection_fallback(
    nominal,
    coefficients,
    lower_bounds,
    lower_velocity,
    upper_velocity,
    joint_costs,
    max_iterations=12,
):
    """Return the shared finite best-effort fallback used by every JAX QP."""
    nominal = np.asarray(nominal, dtype=np.float64)
    rows = np.asarray(coefficients, dtype=np.float64)
    bounds = np.asarray(lower_bounds, dtype=np.float64)
    lower_velocity = np.asarray(lower_velocity, dtype=np.float64)
    upper_velocity = np.asarray(upper_velocity, dtype=np.float64)
    if (
        rows.ndim != 2
        or rows.shape[0] != bounds.shape[0]
        or not np.all(np.isfinite(rows))
        or not np.all(np.isfinite(bounds))
    ):
        result = np.clip(np.nan_to_num(nominal), lower_velocity, upper_velocity)
        return result, float("inf")
    result = np.clip(nominal, lower_velocity, upper_velocity).astype(np.float64, copy=True)
    inverse_diagonal = 1.0 / np.maximum(np.asarray(joint_costs, dtype=np.float64), 1e-12)
    for _iteration in range(max_iterations):
        changed = False
        for row, bound in zip(rows, bounds):
            violation = float(bound - row @ result)
            if violation <= 1e-9:
                continue
            inverse_weighted_row = row * inverse_diagonal
            denominator = float(row @ inverse_weighted_row)
            if denominator < 1e-12:
                continue
            result = np.clip(
                result + violation / denominator * inverse_weighted_row,
                lower_velocity,
                upper_velocity,
            )
            changed = True
        if not changed:
            break
    violation = bounds - rows @ result
    return result, float(max(0.0, np.max(violation))) if len(violation) else 0.0


def solve_all_points_jax(
    nominal,
    capsule,
    obstacle_points,
    center_linear,
    angular,
    query_range,
    safe_distance,
    alpha,
    lower_velocity,
    upper_velocity,
    joint_costs,
    solver_tol=1e-4,
):
    """Build and solve one fixed-shape all-points CBF QP."""
    points = np.asarray(obstacle_points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        return np.asarray(nominal, dtype=np.float64), {
            "active": False,
            "status": "no_points",
            "used_fallback": False,
            "constraint_count": 0,
            "queried_point_count": 0,
            "strategy_ms": 0.0,
            "qp_ms": 0.0,
            "strategy_timings_ms": {},
        }

    started = time.perf_counter()
    rows, cbf_bounds, h_values, valid, _capsule_points, _normals, _distances = _build_rows(
        jnp.asarray(points),
        jnp.asarray(capsule["center"], dtype=jnp.float32),
        jnp.asarray(capsule["orientation_wxyz"], dtype=jnp.float32),
        jnp.asarray(float(capsule["radius"]), dtype=jnp.float32),
        jnp.asarray(float(capsule["half_segment"]), dtype=jnp.float32),
        jnp.asarray(center_linear, dtype=jnp.float32),
        jnp.asarray(angular, dtype=jnp.float32),
        jnp.asarray(float(query_range), dtype=jnp.float32),
        jnp.asarray(float(safe_distance), dtype=jnp.float32),
        jnp.asarray(float(alpha), dtype=jnp.float32),
    )
    # Materialize before timing the QP, since JAX dispatch is asynchronous.
    rows.block_until_ready()
    row_ms = (time.perf_counter() - started) * 1000.0

    hessian = jnp.asarray(np.diag(np.asarray(joint_costs, dtype=np.float32)))
    desired = jnp.asarray(nominal, dtype=jnp.float32)
    linear_term = -(hessian @ desired)
    lower = jnp.asarray(lower_velocity, dtype=jnp.float32)
    upper = jnp.asarray(upper_velocity, dtype=jnp.float32)
    inequality_matrix = jnp.concatenate((
        rows,
        jnp.eye(6, dtype=jnp.float32),
        -jnp.eye(6, dtype=jnp.float32),
    ), axis=0)
    inequality_bounds = jnp.concatenate((
        cbf_bounds,
        upper,
        -lower,
    ))

    started = time.perf_counter()
    solution, _dual_eq, _dual_ineq, _active, status, iterations = _solve_qp(
        hessian,
        linear_term,
        inequality_matrix,
        inequality_bounds,
        float(solver_tol),
    )
    solution.block_until_ready()
    qp_ms = (time.perf_counter() - started) * 1000.0
    solution_np = np.asarray(solution, dtype=np.float64)
    valid_np = np.asarray(valid)
    h_np = np.asarray(h_values, dtype=np.float64)
    rows_np = np.asarray(rows, dtype=np.float64)
    bounds_np = np.asarray(cbf_bounds, dtype=np.float64)
    # qpax solves G @ x <= h.  ``rows`` already contains G=-A and
    # ``bounds`` contains h=alpha*h_cbf, so the slack is h-Gx.
    residual = bounds_np - rows_np @ solution_np
    finite = bool(np.all(np.isfinite(solution_np)))
    feasible = bool(finite and np.all(residual[valid_np] >= -1e-4))
    bounded = bool(finite and np.all(solution_np >= np.asarray(lower_velocity) - 1e-4) and
                   np.all(solution_np <= np.asarray(upper_velocity) + 1e-4))
    status_name = f"QPAX_{int(np.asarray(status))}"
    used_fallback = not (feasible and bounded)
    fallback_violation = 0.0
    if used_fallback and np.any(valid_np):
        solution_np, fallback_violation = _projection_fallback(
            nominal,
            -rows_np[valid_np],
            -bounds_np[valid_np],
            lower_velocity,
            upper_velocity,
            joint_costs,
        )
        status_name = f"FALLBACK_{status_name}"
    total_ms = row_ms + qp_ms
    return solution_np, {
        "active": bool(np.linalg.norm(solution_np - np.asarray(nominal)) > 1e-6),
        "h": float(np.min(h_np[valid_np])) if np.any(valid_np) else None,
        "status": status_name,
        "used_fallback": used_fallback,
        "fallback_max_constraint_violation": fallback_violation,
        "constraint_count": int(np.count_nonzero(valid_np)),
        "queried_point_count": int(np.count_nonzero(valid_np)),
        "strategy_ms": total_ms,
        "qp_ms": qp_ms,
        "strategy_timings_ms": {
            "jax_row_generation_ms": row_ms,
            "jax_qp_ms": qp_ms,
            "jax_total_ms": total_ms,
            "jax_qp_iterations": int(np.asarray(iterations)),
        },
    }


def solve_rows_jax(
    nominal,
    coefficients,
    lower_bounds,
    lower_velocity,
    upper_velocity,
    joint_costs,
    rate_reference=None,
    rate_weight=0.0,
    max_rows=None,
    solver_tol=1e-4,
):
    """Solve a fixed-size CBF row matrix with the same JAX QP backend."""
    rows = np.asarray(coefficients, dtype=np.float32)
    bounds = np.asarray(lower_bounds, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != 6 or rows.shape[0] == 0:
        return np.asarray(nominal, dtype=np.float64), {
            "active": False, "h": None, "status": "no_constraints",
            "used_fallback": False, "constraint_count": 0,
            "queried_point_count": 0, "strategy_ms": 0.0, "qp_ms": 0.0,
            "strategy_timings_ms": {},
        }
    real_row_count = int(rows.shape[0])
    if max_rows is not None and int(max_rows) > real_row_count:
        fixed_row_count = int(max_rows)
        padded_rows = np.zeros((fixed_row_count, 6), dtype=np.float32)
        # The velocity box already bounds qdot to roughly 1 rad/s.  A finite
        # inactive bound avoids unnecessarily poor QP conditioning.
        padded_bounds = np.full(fixed_row_count, -10.0, dtype=np.float32)
        padded_rows[:real_row_count] = rows
        padded_bounds[:real_row_count] = bounds
        rows = padded_rows
        bounds = padded_bounds

    started = time.perf_counter()
    base_q = np.diag(np.asarray(joint_costs, dtype=np.float32))
    rate_weight = float(rate_weight)
    if rate_reference is not None and rate_weight > 0.0:
        # Add a small quadratic preference for continuity without filtering
        # the measured state or changing the CBF half-spaces.
        q_matrix_np = base_q + rate_weight * np.eye(6, dtype=np.float32)
        linear_target = (
            base_q @ np.asarray(nominal, dtype=np.float32)
            + rate_weight * np.asarray(rate_reference, dtype=np.float32)
        )
    else:
        q_matrix_np = base_q
        linear_target = base_q @ np.asarray(nominal, dtype=np.float32)
    q_matrix = jnp.asarray(q_matrix_np)
    inequality_matrix = jnp.concatenate((
        jnp.asarray(-rows),
        jnp.eye(6, dtype=jnp.float32),
        -jnp.eye(6, dtype=jnp.float32),
    ), axis=0)
    inequality_bounds = jnp.concatenate((
        jnp.asarray(-bounds),
        jnp.asarray(upper_velocity, dtype=jnp.float32),
        -jnp.asarray(lower_velocity, dtype=jnp.float32),
    ))
    solution, _de, _di, _active, status, iterations = _solve_qp(
        q_matrix,
        -jnp.asarray(linear_target),
        inequality_matrix,
        inequality_bounds,
        float(solver_tol),
    )
    solution.block_until_ready()
    qp_ms = (time.perf_counter() - started) * 1000.0
    result = np.asarray(solution, dtype=np.float64)
    real_rows = np.asarray(coefficients, dtype=np.float64)
    real_bounds = np.asarray(lower_bounds, dtype=np.float64)
    finite = bool(np.all(np.isfinite(result)))
    residual = real_rows @ result - real_bounds if finite else np.full(real_rows.shape[0], -np.inf)
    feasible = bool(np.all(residual >= -1e-4))
    bounded = bool(
        finite
        and np.all(result >= np.asarray(lower_velocity) - 1e-4)
        and np.all(result <= np.asarray(upper_velocity) + 1e-4)
    )
    status_name = f"QPAX_{int(np.asarray(status))}"
    used_fallback = not (feasible and bounded)
    fallback_violation = 0.0
    if used_fallback:
        result, fallback_violation = _projection_fallback(
            nominal,
            real_rows,
            real_bounds,
            lower_velocity,
            upper_velocity,
            joint_costs,
        )
        status_name = f"FALLBACK_{status_name}"
    return result, {
        "active": bool(np.linalg.norm(result - np.asarray(nominal)) > 1e-6),
        "h": None,
        "status": status_name,
        "used_fallback": used_fallback,
        "fallback_max_constraint_violation": fallback_violation,
        "constraint_count": real_row_count,
        "queried_point_count": 0,
        "strategy_ms": qp_ms,
        "qp_ms": qp_ms,
        "strategy_timings_ms": {
            "jax_qp_ms": qp_ms,
            "jax_qp_iterations": int(np.asarray(iterations)),
            "rate_regularization_weight": rate_weight,
        },
    }
