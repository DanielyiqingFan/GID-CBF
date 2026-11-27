"""JAX aggregation for the basin-level CBF baseline."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np


MAX_BASIN_POINTS = 2048
# The fixed capsule atlas can expose more local minima than the reconstructed
# surface field, especially at higher point-cloud density. Keep this capacity
# above the atlas-scale worst case while retaining a fixed JAX shape.
MAX_BASINS = 64


@jax.jit
def _assign_full_basins(
    distances,
    valid,
    original_seed_mask,
    neighbor_ids,
    neighbor_mask,
    persistence_threshold,
):
    """Assign visible atlas cells to seed components using fixed arrays."""
    node_count = distances.shape[0]
    ids = jnp.arange(node_count, dtype=jnp.int32)
    safe_neighbor_ids = jnp.minimum(neighbor_ids, node_count - 1)
    valid = valid & jnp.isfinite(distances)
    seed_mask = valid & original_seed_mask
    invalid_label = jnp.asarray(node_count, dtype=jnp.int32)
    labels = jnp.where(seed_mask, ids, invalid_label)
    tolerance = jnp.asarray(persistence_threshold, dtype=distances.dtype)

    def propagate_seed_labels(_iteration, current_labels):
        neighbor_valid = (
            neighbor_mask
            & seed_mask[safe_neighbor_ids]
            & jnp.isfinite(distances[safe_neighbor_ids])
            & (
                jnp.abs(
                    distances[safe_neighbor_ids] - distances[:, None]
                )
                <= tolerance
            )
        )
        candidate_labels = jnp.where(
            neighbor_valid,
            current_labels[safe_neighbor_ids],
            invalid_label,
        )
        propagated = jnp.min(
            jnp.concatenate((current_labels[:, None], candidate_labels), axis=1),
            axis=1,
        )
        return jnp.where(seed_mask, propagated, invalid_label)

    labels = jax.lax.fori_loop(
        0,
        node_count,
        propagate_seed_labels,
        labels,
    )

    visible_neighbors = neighbor_mask & valid[safe_neighbor_ids]
    neighbor_distances = jnp.where(
        visible_neighbors,
        distances[safe_neighbor_ids],
        jnp.inf,
    )
    nearest_offsets = jnp.argmin(neighbor_distances, axis=1)
    nearest_ids = jnp.take_along_axis(
        safe_neighbor_ids,
        nearest_offsets[:, None],
        axis=1,
    )[:, 0]
    nearest_distances = jnp.take_along_axis(
        neighbor_distances,
        nearest_offsets[:, None],
        axis=1,
    )[:, 0]
    has_neighbor = jnp.any(visible_neighbors, axis=1)
    descends = has_neighbor & (
        nearest_distances < distances - 1e-10
    )
    # A seed is an absorbing basin root.  The legacy Python descent stops as
    # soon as it reaches a seed; allowing a seed to descend again merges
    # otherwise separate basins through a lower non-seed cell.
    next_ids = jnp.where(valid & ~seed_mask & descends, nearest_ids, ids)

    def follow_descent(_iteration, current_ids):
        return next_ids[current_ids]

    roots = jax.lax.fori_loop(
        0,
        node_count,
        follow_descent,
        ids,
    )
    root_labels = labels[roots]
    seed_distances = jnp.where(seed_mask, distances, jnp.inf)
    closest_seed = ids[jnp.argmin(seed_distances)]
    basin_by_id = jnp.where(
        valid,
        jnp.where(root_labels < invalid_label, root_labels, closest_seed),
        -jnp.ones_like(ids),
    )
    return basin_by_id, labels


def assign_full_basins_jax(
    distances,
    valid,
    original_seed_mask,
    neighbor_ids,
    neighbor_mask,
    persistence_threshold,
):
    """Host wrapper for fixed-shape JAX basin assignment."""
    started = time.perf_counter()
    values = _assign_full_basins(
        jnp.asarray(distances, dtype=jnp.float32),
        jnp.asarray(valid, dtype=jnp.bool_),
        jnp.asarray(original_seed_mask, dtype=jnp.bool_),
        jnp.asarray(neighbor_ids, dtype=jnp.int32),
        jnp.asarray(neighbor_mask, dtype=jnp.bool_),
        jnp.asarray(persistence_threshold, dtype=jnp.float32),
    )
    values[0].block_until_ready()
    return values, (time.perf_counter() - started) * 1000.0


@jax.jit
def _assign_full_basins_v2(
    distances,
    valid,
    original_seed_mask,
    neighbor_ids,
    neighbor_mask,
    persistence_threshold,
):
    """Fixed-array watershed labels with no host-side graph objects.

    This is kept separate from the first JAX implementation so the new
    fused strategy can be evaluated without changing the frozen path.
    """
    node_count = distances.shape[0]
    ids = jnp.arange(node_count, dtype=jnp.int32)
    safe_neighbor_ids = jnp.minimum(neighbor_ids, node_count - 1)
    valid = valid & jnp.isfinite(distances)
    seed_mask = valid & original_seed_mask
    invalid_label = jnp.asarray(node_count, dtype=jnp.int32)
    labels = jnp.where(seed_mask, ids, invalid_label)
    tolerance = jnp.asarray(persistence_threshold, dtype=distances.dtype)

    def propagate(_iteration, current_labels):
        neighbor_seed = neighbor_mask & seed_mask[safe_neighbor_ids]
        close_enough = jnp.abs(
            distances[safe_neighbor_ids] - distances[:, None]
        ) <= tolerance
        candidates = jnp.where(
            neighbor_seed & close_enough,
            current_labels[safe_neighbor_ids],
            invalid_label,
        )
        propagated = jnp.min(
            jnp.concatenate((current_labels[:, None], candidates), axis=1),
            axis=1,
        )
        return jnp.where(seed_mask, propagated, invalid_label)

    labels = jax.lax.fori_loop(0, node_count, propagate, labels)

    visible_neighbor = neighbor_mask & valid[safe_neighbor_ids]
    neighbor_distances = jnp.where(
        visible_neighbor,
        distances[safe_neighbor_ids],
        jnp.inf,
    )
    nearest_offset = jnp.argmin(neighbor_distances, axis=1)
    nearest_ids = jnp.take_along_axis(
        safe_neighbor_ids,
        nearest_offset[:, None],
        axis=1,
    )[:, 0]
    nearest_distances = jnp.take_along_axis(
        neighbor_distances,
        nearest_offset[:, None],
        axis=1,
    )[:, 0]
    descends = jnp.any(visible_neighbor, axis=1) & (
        nearest_distances < distances - 1e-10
    )
    # A seed is an absorbing basin root, matching the legacy descent loop.
    next_ids = jnp.where(valid & ~seed_mask & descends, nearest_ids, ids)

    def follow(_iteration, current_ids):
        return next_ids[current_ids]

    roots = jax.lax.fori_loop(0, node_count, follow, ids)
    root_labels = labels[roots]
    seed_distances = jnp.where(seed_mask, distances, jnp.inf)
    has_seed = jnp.any(seed_mask)
    closest_seed = ids[jnp.argmin(seed_distances)]
    assigned = jnp.where(
        root_labels < invalid_label,
        root_labels,
        closest_seed,
    )
    basin_by_id = jnp.where(
        valid & has_seed,
        assigned,
        -jnp.ones_like(ids),
    )
    return basin_by_id, labels


def assign_full_basins_fused_jax(
    distances,
    valid,
    original_seed_mask,
    neighbor_ids,
    neighbor_mask,
    persistence_threshold,
):
    """Host wrapper for the independently evaluated fused watershed path."""
    started = time.perf_counter()
    values = _assign_full_basins_v2(
        jnp.asarray(distances, dtype=jnp.float32),
        jnp.asarray(valid, dtype=jnp.bool_),
        jnp.asarray(original_seed_mask, dtype=jnp.bool_),
        jnp.asarray(neighbor_ids, dtype=jnp.int32),
        jnp.asarray(neighbor_mask, dtype=jnp.bool_),
        jnp.asarray(persistence_threshold, dtype=jnp.float32),
    )
    values[0].block_until_ready()
    return values, (time.perf_counter() - started) * 1000.0


@jax.jit
def _fixed_atlas_reduce(
    obstacle_points,
    distances,
    normals,
    center,
    rotation_body_to_world,
    atlas_nodes_body,
    surface_id_lookup,
    radius,
    half_segment,
    azimuth_count,
    cap_rows,
    cylinder_rows,
):
    """Reduce a fixed point cloud directly onto a fixed capsule atlas.

    This intentionally contains no kNN, PCA, dictionary, or variable-size
    graph operation. The atlas topology is fixed by the capsule shape; the
    only per-frame work is point-to-cell classification and segmented minima.
    """
    points_body = (obstacle_points - center) @ rotation_body_to_world
    local_x, local_y, local_z = points_body.T
    axis_z = jnp.clip(local_z, -half_segment, half_segment)
    offset_z = local_z - axis_z
    offset_norm = jnp.sqrt(local_x * local_x + local_y * local_y + offset_z * offset_z)
    safe_norm = jnp.where(offset_norm < 1e-9, 1.0, offset_norm)
    azimuth_scaled = (
        (jnp.arctan2(local_y, local_x) + jnp.pi)
        / (2.0 * jnp.pi)
        * azimuth_count
    )
    azimuth_ids = jnp.clip(
        jnp.floor(azimuth_scaled).astype(jnp.int32), 0, azimuth_count - 1
    )
    south = axis_z <= -half_segment + 1e-9
    north = axis_z >= half_segment - 1e-9
    scaled_south = (
        jnp.arccos(jnp.clip(-offset_z / safe_norm, 0.0, 1.0))
        / (jnp.pi / 2.0) * cap_rows
    )
    scaled_north = (
        jnp.arccos(jnp.clip(offset_z / safe_norm, 0.0, 1.0))
        / (jnp.pi / 2.0) * cap_rows
    )
    cylinder = ~(south | north)
    cylinder_rows_ids = cap_rows + jnp.clip(
        jnp.floor((axis_z + half_segment) / (2.0 * half_segment) * cylinder_rows)
        .astype(jnp.int32),
        0,
        cylinder_rows - 1,
    )
    row_ids = jnp.where(
        south,
        jnp.clip(jnp.floor(scaled_south).astype(jnp.int32), 0, cap_rows - 1),
        jnp.where(
            north,
            2 * cap_rows + cylinder_rows - 1
            - jnp.clip(jnp.floor(scaled_north).astype(jnp.int32), 0, cap_rows - 1),
            cylinder_rows_ids,
        ),
    )
    row_ids = jnp.where(offset_norm < 1e-9, 2 * cap_rows + cylinder_rows - 1, row_ids)
    pole = (row_ids == 0) | (row_ids == 2 * cap_rows + cylinder_rows - 1)
    azimuth_ids = jnp.where(pole, 0, azimuth_ids)
    cell_ids = surface_id_lookup[row_ids, azimuth_ids]

    cell_count = atlas_nodes_body.shape[0]
    safe_cell_ids = jnp.clip(cell_ids, 0, cell_count - 1)
    finite = jnp.isfinite(distances) & (cell_ids >= 0)
    cell_distances = jax.ops.segment_min(
        jnp.where(finite, distances, jnp.inf),
        safe_cell_ids,
        num_segments=cell_count,
    )
    winner = finite & (distances <= cell_distances[safe_cell_ids] + 1e-6)
    winner_f = winner.astype(jnp.float32)
    counts = jax.ops.segment_sum(winner_f, safe_cell_ids, num_segments=cell_count)
    obstacle_sum = jax.ops.segment_sum(
        obstacle_points * winner_f[:, None], safe_cell_ids, num_segments=cell_count
    )
    normal_sum = jax.ops.segment_sum(
        normals * winner_f[:, None], safe_cell_ids, num_segments=cell_count
    )
    obstacle_cells = obstacle_sum / jnp.maximum(counts[:, None], 1.0)
    normal_cells = normal_sum / jnp.maximum(counts[:, None], 1.0)
    normal_cells /= jnp.maximum(
        jnp.linalg.norm(normal_cells, axis=1, keepdims=True), 1e-9
    )
    nodes_world = atlas_nodes_body @ rotation_body_to_world.T + center
    occupied = counts > 0.0
    return cell_distances, obstacle_cells, normal_cells, nodes_world, occupied


def reduce_fixed_capsule_atlas_jax(
    obstacle_points,
    distances,
    normals,
    center,
    rotation_body_to_world,
    atlas,
):
    """Host wrapper for the fixed-shape atlas reduction."""
    started = time.perf_counter()
    values = _fixed_atlas_reduce(
        jnp.asarray(obstacle_points, dtype=jnp.float32),
        jnp.asarray(distances, dtype=jnp.float32),
        jnp.asarray(normals, dtype=jnp.float32),
        jnp.asarray(center, dtype=jnp.float32),
        jnp.asarray(rotation_body_to_world, dtype=jnp.float32),
        jnp.asarray(atlas.surface_body_nodes, dtype=jnp.float32),
        jnp.asarray(atlas.surface_id_lookup, dtype=jnp.int32),
        float(atlas.capsule.radius),
        float(atlas.capsule.half_segment),
        int(atlas.config.azimuth_sectors),
        int(atlas.config.cap_rows),
        int(atlas.config.cylinder_rows),
    )
    values[0].block_until_ready()
    return values, (time.perf_counter() - started) * 1000.0


@jax.jit
def _build_seed_neighborhood_rows(
    distances,
    normals,
    nodes,
    center,
    center_linear,
    shape_angular,
    basin_ids,
    original_seed_mask,
    valid,
    neighborhood_matrix,
    safe_distance,
    alpha,
):
    """Build all seed-neighborhood rows in one fixed-shape JAX pass."""
    basin_valid = basin_ids >= 0
    same_basin = (
        basin_valid[:, None]
        & basin_valid[None, :]
        & (basin_ids[:, None] == basin_ids[None, :])
    )
    selected = valid & jnp.any(
        neighborhood_matrix
        & original_seed_mask[:, None]
        & same_basin,
        axis=0,
    )
    lever = nodes - center[None, :]
    cross_terms = jnp.cross(
        shape_angular.T[None, :, :],
        lever[:, None, :],
    )
    point_jacobians = (
        center_linear[None, :, :]
        + jnp.transpose(cross_terms, (0, 2, 1))
    )
    coefficients = jnp.einsum("ni,nij->nj", normals, point_jacobians)
    h_values = distances - safe_distance
    lower_bounds = jnp.where(selected, -alpha * h_values, -10.0)
    return coefficients, lower_bounds, h_values, selected


def build_seed_neighborhood_rows_jax(
    distances,
    normals,
    nodes,
    center,
    center_linear,
    shape_angular,
    basin_ids,
    original_seed_mask,
    valid,
    neighborhood_matrix,
    safe_distance,
    alpha,
):
    """Build selected seed-neighborhood rows without Python objects."""
    started = time.perf_counter()
    values = _build_seed_neighborhood_rows(
        jnp.asarray(distances, dtype=jnp.float32),
        jnp.asarray(normals, dtype=jnp.float32),
        jnp.asarray(nodes, dtype=jnp.float32),
        jnp.asarray(center, dtype=jnp.float32),
        jnp.asarray(center_linear, dtype=jnp.float32),
        jnp.asarray(shape_angular, dtype=jnp.float32),
        jnp.asarray(basin_ids, dtype=jnp.int32),
        jnp.asarray(original_seed_mask, dtype=jnp.bool_),
        jnp.asarray(valid, dtype=jnp.bool_),
        jnp.asarray(neighborhood_matrix, dtype=jnp.bool_),
        jnp.asarray(safe_distance, dtype=jnp.float32),
        jnp.asarray(alpha, dtype=jnp.float32),
    )
    values[0].block_until_ready()
    return values, (time.perf_counter() - started) * 1000.0


@jax.jit
def _build_seed_neighborhood_rows_fused(
    distances,
    normals,
    nodes,
    center,
    center_linear,
    shape_angular,
    valid,
    original_seed_mask,
    neighbor_ids,
    neighbor_mask,
    neighborhood_matrix,
    persistence_threshold,
    safe_distance,
    alpha,
):
    """Assign basins and construct neighborhood rows in one JAX graph."""
    basin_ids, seed_labels = _assign_full_basins_v2(
        distances,
        valid,
        original_seed_mask,
        neighbor_ids,
        neighbor_mask,
        persistence_threshold,
    )
    basin_valid = basin_ids >= 0
    same_basin = (
        basin_valid[:, None]
        & basin_valid[None, :]
        & (basin_ids[:, None] == basin_ids[None, :])
    )
    selected = valid & jnp.any(
        neighborhood_matrix
        & original_seed_mask[:, None]
        & same_basin,
        axis=0,
    )
    lever = nodes - center[None, :]
    cross_terms = jnp.cross(
        shape_angular.T[None, :, :],
        lever[:, None, :],
    )
    point_jacobians = (
        center_linear[None, :, :]
        + jnp.transpose(cross_terms, (0, 2, 1))
    )
    coefficients = jnp.einsum("ni,nij->nj", normals, point_jacobians)
    h_values = distances - safe_distance
    lower_bounds = jnp.where(selected, -alpha * h_values, -10.0)
    return coefficients, lower_bounds, h_values, selected, basin_ids, seed_labels


def build_seed_neighborhood_rows_fused_jax(
    distances,
    normals,
    nodes,
    center,
    center_linear,
    shape_angular,
    valid,
    original_seed_mask,
    neighbor_ids,
    neighbor_mask,
    neighborhood_matrix,
    persistence_threshold,
    safe_distance,
    alpha,
):
    """Host wrapper for the single-call fused basin/row graph."""
    started = time.perf_counter()
    values = _build_seed_neighborhood_rows_fused(
        jnp.asarray(distances, dtype=jnp.float32),
        jnp.asarray(normals, dtype=jnp.float32),
        jnp.asarray(nodes, dtype=jnp.float32),
        jnp.asarray(center, dtype=jnp.float32),
        jnp.asarray(center_linear, dtype=jnp.float32),
        jnp.asarray(shape_angular, dtype=jnp.float32),
        jnp.asarray(valid, dtype=jnp.bool_),
        jnp.asarray(original_seed_mask, dtype=jnp.bool_),
        jnp.asarray(neighbor_ids, dtype=jnp.int32),
        jnp.asarray(neighbor_mask, dtype=jnp.bool_),
        jnp.asarray(neighborhood_matrix, dtype=jnp.bool_),
        jnp.asarray(persistence_threshold, dtype=jnp.float32),
        jnp.asarray(safe_distance, dtype=jnp.float32),
        jnp.asarray(alpha, dtype=jnp.float32),
    )
    values[0].block_until_ready()
    return values, (time.perf_counter() - started) * 1000.0


@jax.jit(static_argnums=(13, 14, 15))
def _aggregate(distances, basin_ids, normals, nodes, center, axis, angular,
               center_linear, beta, gate_width, gate_slope,
               safe_distance, alpha, basin_count, seed_gaussian, seed_average):
    # Use segmented reductions instead of a basin-by-point membership matrix.
    # Padding uses basin 0 but has +inf distance, so it contributes zero.
    safe_ids = jnp.clip(basin_ids, 0, basin_count - 1)
    finite = jnp.isfinite(distances) & (basin_ids >= 0)
    minimum = jax.ops.segment_min(
        jnp.where(finite, distances, jnp.inf),
        safe_ids,
        num_segments=basin_count,
    )
    point_minimum = minimum[safe_ids]
    gap = distances - point_minimum
    gate = 1.0 / (1.0 + jnp.exp(-jnp.clip(
        (gate_width - gap) / gate_slope, -60.0, 60.0
    )))
    # The existing metric gap is the interaction distance from the basin
    # minimum/seed. With sigma=1 cm, +1 cm keeps about 61% weight and +2 cm
    # about 14%.
    seed_weight = jnp.where(
        seed_average,
        1.0,
        jnp.where(
        seed_gaussian,
        jnp.exp(-0.5 * jnp.square(jnp.maximum(gap, 0.0) / 0.010)),
        1.0,
        ),
    )
    # The seed-average policy is deliberately a true arithmetic average:
    # once the surface stage has selected the seed cells, no gate or distance
    # weighting is allowed to perturb their relative contribution.
    weighted_raw = seed_weight * gate * jnp.exp(-beta * jnp.maximum(gap, 0.0))
    raw = jnp.where(
        finite,
        jnp.where(seed_average, 1.0, weighted_raw),
        0.0,
    )
    weight_sum = jax.ops.segment_sum(raw, safe_ids, num_segments=basin_count)
    weights = raw / jnp.maximum(weight_sum[safe_ids], 1e-12)

    shape_angular = angular - jnp.outer(axis, axis @ angular)
    lever = nodes - center[None, :]
    cross_terms = jnp.cross(shape_angular.T[None, :, :], lever[:, None, :])
    point_jacobians = center_linear[None, :, :] + jnp.transpose(cross_terms, (0, 2, 1))
    point_rows = jnp.einsum("ni,nij->nj", normals, point_jacobians)
    coefficients = jax.ops.segment_sum(
        weights[:, None] * point_rows, safe_ids, num_segments=basin_count
    )
    aggregate_normals = jax.ops.segment_sum(
        weights[:, None] * normals, safe_ids, num_segments=basin_count
    )
    aggregate_normals /= jnp.maximum(
        jnp.linalg.norm(aggregate_normals, axis=1, keepdims=True), 1e-12
    )
    applications = jax.ops.segment_sum(
        weights[:, None] * nodes, safe_ids, num_segments=basin_count
    )
    softmin_distance = minimum - jnp.log(jnp.maximum(weight_sum, 1e-12)) / beta
    # Seed-average keeps the averaged geometric row, but the CBF margin is
    # governed by the closest seed, never by an optimistic mean clearance.
    h = jnp.where(seed_average, minimum - safe_distance, softmin_distance - safe_distance)
    valid = (weight_sum > 1e-12) & jnp.all(jnp.isfinite(coefficients), axis=1)
    coefficients = jnp.where(valid[:, None], coefficients, 0.0)
    qp_bounds = jnp.where(valid, -alpha * h, 1.0e6)
    return coefficients, qp_bounds, h, aggregate_normals, applications, valid


def aggregate_basin_rows_jax(
    distances,
    basin_ids,
    normals,
    nodes,
    center,
    axis,
    angular,
    center_linear,
    beta,
    gate_width,
    gate_slope,
    safe_distance,
    alpha,
    seed_gaussian=False,
    seed_average=False,
):
    basin_ids = np.asarray(basin_ids, dtype=np.int32)
    actual_basin_count = max(int(np.max(basin_ids)) + 1, 1) if basin_ids.size else 1
    if actual_basin_count > MAX_BASINS:
        raise ValueError(
            f"Basin count {actual_basin_count} exceeds fixed JAX capacity {MAX_BASINS}"
        )
    basin_count = MAX_BASINS
    point_count = int(np.asarray(distances).shape[0])
    if point_count > MAX_BASIN_POINTS:
        raise ValueError(
            f"Basin point count {point_count} exceeds fixed JAX capacity "
            f"{MAX_BASIN_POINTS}"
        )
    pad = MAX_BASIN_POINTS - point_count
    if pad:
        distances = np.pad(
            np.asarray(distances, dtype=np.float32), (0, pad),
            constant_values=np.inf,
        )
        basin_ids = np.pad(
            basin_ids, (0, pad), constant_values=-1,
        )
        normals = np.pad(np.asarray(normals, dtype=np.float32), ((0, pad), (0, 0)))
        nodes = np.pad(np.asarray(nodes, dtype=np.float32), ((0, pad), (0, 0)))
    started = time.perf_counter()
    values = _aggregate(
        jnp.asarray(distances, dtype=jnp.float32),
        jnp.asarray(basin_ids, dtype=jnp.int32),
        jnp.asarray(normals, dtype=jnp.float32),
        jnp.asarray(nodes, dtype=jnp.float32),
        jnp.asarray(center, dtype=jnp.float32),
        jnp.asarray(axis, dtype=jnp.float32),
        jnp.asarray(angular, dtype=jnp.float32),
        jnp.asarray(center_linear, dtype=jnp.float32),
        jnp.asarray(beta, dtype=jnp.float32),
        jnp.asarray(gate_width, dtype=jnp.float32),
        jnp.asarray(gate_slope, dtype=jnp.float32),
        jnp.asarray(safe_distance, dtype=jnp.float32),
        jnp.asarray(alpha, dtype=jnp.float32),
        basin_count,
        bool(seed_gaussian),
        bool(seed_average),
    )
    values[0].block_until_ready()
    return values, actual_basin_count, (time.perf_counter() - started) * 1000.0
