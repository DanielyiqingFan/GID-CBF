"""Frozen low-score atlas cell selection."""
import jax
import jax.numpy as jnp


@jax.jit
def score(heights, valid, neighbors):
    mask = neighbors & valid[None, :]
    minimum = jnp.min(jnp.where(mask, heights[None, :], jnp.inf), axis=1)
    count = jnp.sum(mask, axis=1)
    gap = jnp.where(valid & (count > 0), jnp.maximum(heights-minimum, 0.), jnp.nan)
    return gap, count, valid & (count > 1) & (gap <= .001)
