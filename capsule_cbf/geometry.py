"""Frozen JAX capsule-point interactions."""
import jax
import jax.numpy as jnp
from .qp import _rotation_matrix


@jax.jit
def build_capsule_interactions(points, center, orientation_wxyz, radius, half_segment):
    axis = _rotation_matrix(orientation_wxyz)[:, 2]
    endpoint_a = center - axis * half_segment
    segment = axis * (2.0 * half_segment)
    segment_squared = jnp.maximum(jnp.dot(segment, segment), 1e-12)
    fractions = jnp.clip(((points-endpoint_a) @ segment)/segment_squared, 0., 1.)
    axis_points = endpoint_a + fractions[:, None] * segment
    offsets = axis_points - points
    axis_distances = jnp.linalg.norm(offsets, axis=1)
    normals = offsets / jnp.maximum(axis_distances[:, None], 1e-12)
    distances = axis_distances - radius
    return distances, axis_points-radius*normals, normals, jnp.isfinite(distances) & (axis_distances > 1e-9)
