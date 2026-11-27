"""JIT-compiled fixed-chain FK/Jacobians, independent of the simulator."""
import jax
import jax.numpy as jnp
import numpy as np

from .shared_fk_capsules import SharedCapsuleKinematics


class JaxSharedCapsuleKinematics:
    def __init__(self, urdf_path, tip_link, joint_names, reference_link, primitives):
        reference = SharedCapsuleKinematics(urdf_path, tip_link, joint_names, reference_link, primitives)
        self.reference = reference
        self.n = len(joint_names)
        self.targets = tuple(tuple(reference.targets.get(link, ())) for link in
                             [reference.kin.root.root_link] + [j.child for j in reference.kin.root.path_joints])
        self.joints = tuple((j.joint_type, reference.index.get(j.name, -1),
                             jnp.asarray(j.origin, dtype=jnp.float32), jnp.asarray(j.axis, dtype=jnp.float32))
                            for j in reference.kin.root.path_joints)
        self.positions = jnp.asarray(np.stack(reference.local_positions), dtype=jnp.float32)
        self.rotations = jnp.asarray(np.stack(reference.local_rotations), dtype=jnp.float32)
        self.ref_r = jnp.asarray(reference.kin._reference_rotation_transpose, dtype=jnp.float32)
        self.ref_t = jnp.asarray(reference.kin._reference_translation, dtype=jnp.float32)
        self.run = jax.jit(self._run)

    def _run(self, q):
        tf = jnp.eye(4, dtype=q.dtype)
        axes = jnp.zeros((self.n, 3), dtype=q.dtype)
        origins = jnp.zeros((self.n, 3), dtype=q.dtype)
        active = jnp.zeros((self.n,), dtype=bool)
        prismatic = jnp.zeros((self.n,), dtype=bool)
        centers = [None] * len(self.reference.primitives)
        rotations = [None] * len(centers)
        linear = [None] * len(centers)
        angular = [None] * len(centers)
        skeleton = [tf[:3, 3]]

        def capture(indices, transform, a, o, enabled, prism):
            for i in indices:
                world = transform[:3, 3] + transform[:3, :3] @ self.positions[i]
                centers[i] = self.ref_r @ (world - self.ref_t)
                rotations[i] = self.ref_r @ transform[:3, :3] @ self.rotations[i]
                ang = jnp.where((enabled & ~prism)[:, None], a, 0.)
                lin = jnp.where(prism[:, None], a, jnp.cross(a, world - o))
                lin = jnp.where(enabled[:, None], lin, 0.)
                linear[i] = self.ref_r @ lin.T
                angular[i] = self.ref_r @ ang.T

        capture(self.targets[0], tf, axes, origins, active, prismatic)
        for n, (kind, index, origin, axis) in enumerate(self.joints):
            tf = tf @ origin
            if kind in ('revolute', 'continuous', 'prismatic'):
                origins = origins.at[index].set(tf[:3, 3])
                axes = axes.at[index].set(tf[:3, :3] @ axis)
                active = active.at[index].set(True)
                prismatic = prismatic.at[index].set(kind == 'prismatic')
                motion = jnp.eye(4, dtype=q.dtype)
                if kind == 'prismatic':
                    motion = motion.at[:3, 3].set(axis * q[index])
                else:
                    x, y, z = axis
                    skew = jnp.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]], dtype=q.dtype)
                    rot = jnp.eye(3, dtype=q.dtype) + jnp.sin(q[index]) * skew + (1. - jnp.cos(q[index])) * (skew @ skew)
                    motion = motion.at[:3, :3].set(rot)
                tf = tf @ motion
            skeleton.append(tf[:3, 3])
            capture(self.targets[n + 1], tf, axes, origins, active, prismatic)
        return (jnp.stack(centers), jnp.stack(rotations), jnp.stack(linear), jnp.stack(angular),
                (jnp.stack(skeleton) - self.ref_t) @ self.ref_r.T)
