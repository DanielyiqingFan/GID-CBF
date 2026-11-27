"""Frozen five-capsule low-score controller; no robot I/O."""
import json
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .atlas_reduction import _fixed_atlas_reduce
from .config import ATLAS, CapsuleConfig
from .geometry import build_capsule_interactions
from .kinematics import JaxSharedCapsuleKinematics
from .qp import _build_rows, solve_rows_jax
from .selection import score
from .surface_field import CapsuleSurfaceFieldAtlas
from .urdf_kinematics import _rotation_to_quaternion_wxyz


def _block(value):
    return jax.tree_util.tree_map(lambda x: x.block_until_ready(), value)


class Controller:
    def __init__(self, urdf_path, capsule_config, points, *, tip_link, joint_names, reference_link,
                 capsule_names, atlas_settings, velocity_limits, safe_distance=.05, alpha=2., capacity=100):
        data = json.loads(Path(capsule_config).read_text(encoding='utf-8')) if isinstance(capsule_config, (str, Path)) else capsule_config
        primitives = {p['name']: p for p in data['primitives']}
        self.primitives = [primitives[name] for name in capsule_names]
        self.fk = JaxSharedCapsuleKinematics(urdf_path, tip_link, joint_names, reference_link, self.primitives)
        self.points = jnp.asarray(points, dtype=jnp.float32)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points):
            raise ValueError('points must have nonempty shape (N,3) in the reference frame')
        self.velocity_limits = np.asarray(velocity_limits, dtype=float)
        self.safe_distance, self.alpha, self.capacity = float(safe_distance), float(alpha), int(capacity)
        self.geometry = []
        for primitive, setting in zip(self.primitives, atlas_settings, strict=True):
            sectors, elevation, caps = setting
            config = replace(ATLAS, azimuth_sectors=sectors, elevation_sectors=elevation, cap_rows=caps,
                             max_empty_steps=6, local_min_epsilon=.002, basin_persistence_threshold=.004)
            atlas = CapsuleSurfaceFieldAtlas(capsule_config=CapsuleConfig(radius=primitive['radius'],
                half_segment=primitive['half_length'], query_range=float('inf')), atlas_config=config)
            nodes = jnp.asarray(atlas.surface_body_nodes, dtype=jnp.float32)
            self.geometry.append((atlas, nodes, jnp.asarray(atlas.surface_id_lookup, dtype=jnp.int32),
                                  jnp.sum((nodes[:, None, :]-nodes[None, :, :])**2, axis=2) <= .03**2))

    def step(self, q, nominal, *, diagnose_all_points=True):
        started = time.perf_counter()
        q = np.asarray(q, dtype=float); nominal = np.asarray(nominal, dtype=float)
        if q.shape != (6,) or nominal.shape != (6,) or not np.all(np.isfinite(q)) or not np.all(np.isfinite(nominal)):
            raise ValueError('q and nominal must be finite arrays of shape (6,)')
        centers, rotations, linear, angular, _ = jax.device_get(self.fk.run(jnp.asarray(q, dtype=jnp.float32)))
        rows, bounds, details, raw = [], [], [], []
        for i, (primitive, (atlas, nodes, lookup, adj)) in enumerate(zip(self.primitives, self.geometry, strict=True)):
            center = jnp.asarray(centers[i], dtype=jnp.float32)
            rotation = jnp.asarray(rotations[i], dtype=jnp.float32)
            orientation = jnp.asarray(_rotation_to_quaternion_wxyz(rotations[i]), dtype=jnp.float32)
            radius, half = primitive['radius'], primitive['half_length']
            dist, cp, normals, _ = _block(build_capsule_interactions(self.points, center, orientation, radius, half))
            field, obs, _, _, occupied = _block(_fixed_atlas_reduce(self.points, dist, normals, center, rotation, nodes, lookup,
                radius, half, int(atlas.config.azimuth_sectors), int(atlas.config.cap_rows), int(atlas.config.cylinder_rows)))
            _, counts, mask = _block(score(field, occupied & jnp.isfinite(field) & (field > 1e-9), adj))
            ids = np.flatnonzero(np.asarray(mask))
            if len(ids) > self.capacity:
                raise RuntimeError('per-capsule constraint capacity exceeded')
            if len(ids):
                padded = np.zeros((self.capacity, 3), np.float32); padded[:len(ids)] = np.asarray(obs)[ids]
                g, _, *_ = _block(_build_rows(jnp.asarray(padded), center, orientation, radius, half,
                    jnp.asarray(linear[i], dtype=jnp.float32), jnp.asarray(angular[i], dtype=jnp.float32), jnp.inf,
                    self.safe_distance, self.alpha))
                rows.append(-np.asarray(g)[:len(ids)])
                bounds.append(-self.alpha * (np.asarray(field)[ids]-self.safe_distance))
            distances = np.asarray(dist); closest = int(np.argmin(distances))
            details.append(dict(name=primitive['name'], center=centers[i], rotation=rotations[i],
                radius=radius, half_segment=half, clear=float(distances[closest]), nearest=np.asarray(self.points)[closest],
                pair=np.asarray(cp)[closest], count=len(ids), isolated=int(np.sum(np.asarray(occupied)&(np.asarray(counts)<=1)))))
            raw.append((center, orientation, linear[i], angular[i], primitive))
        count = sum(len(x) for x in rows)
        if count > self.capacity: raise RuntimeError('global constraint capacity exceeded')
        if count:
            safe, info = solve_rows_jax(nominal, np.vstack(rows), np.concatenate(bounds), -self.velocity_limits,
                                        self.velocity_limits, np.ones(6), max_rows=self.capacity)
        else:
            safe, info = nominal.copy(), {'status':'no constraints', 'constraint_count':0, 'used_fallback':False}
        if info.get('used_fallback') or not np.all(np.isfinite(safe)):
            raise RuntimeError('QP failed or returned fallback: ' + str(info.get('status')))
        violation = None
        if diagnose_all_points:
            violation = 0.
            for center, orientation, lin, ang, primitive in raw:
                g, b, *_ = _block(_build_rows(self.points, center, orientation, primitive['radius'], primitive['half_length'],
                    jnp.asarray(lin, dtype=jnp.float32), jnp.asarray(ang, dtype=jnp.float32), jnp.inf, self.safe_distance, self.alpha))
                violation = max(violation, float(np.max(np.asarray(g) @ safe - np.asarray(b))))
        return np.asarray(safe), dict(qp=info, capsules=details, max_all_point_violation=violation,
                                     elapsed_ms=(time.perf_counter()-started)*1000)
