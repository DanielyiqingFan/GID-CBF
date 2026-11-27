"""Standalone regression using reference data captured from the original controller."""
import json
from pathlib import Path
import unittest
import numpy as np
from capsule_cbf.controller import Controller

ROOT=Path(__file__).resolve().parents[1]
NAMES=('j2n6s300_link_2_auto','j2n6s300_link_3_auto','j2n6s300_link_4_auto','j2n6s300_link_5_auto','existing_end_effector')


class FrozenParity(unittest.TestCase):
    def test_reference_states(self):
        scene=np.load(ROOT/'assets/clutter_scene.npz')['points_xyz']-np.array([-.4,.025,.065])
        ctrl=Controller(ROOT/'assets/robot.urdf',ROOT/'configs/capsules.json',scene,
            tip_link='oarbot_silver/j2n6s300_link_6',reference_link='oarbot_silver/j2n6s300_link_base',
            joint_names=tuple(f'oarbot_silver/j2n6s300_joint_{i}' for i in range(1,7)),capsule_names=NAMES,
            atlas_settings=[(32,16,4),(32,16,4),(16,12,3),(16,8,2),(32,16,4)],
            velocity_limits=[.6283185307]*3+[.837758041]*3)
        self.assertEqual([len(g[1]) for g in ctrl.geometry],[450,450,162,98,450])
        for sample in json.loads((ROOT/'tests/golden_states.json').read_text()):
            qdot,diag=ctrl.step(sample['q'],sample['nominal'])
            np.testing.assert_allclose(qdot,sample['qdot'],atol=1e-4,rtol=0)
            self.assertEqual(diag['qp']['constraint_count'],sample['constraint_count'])
            self.assertAlmostEqual(diag['max_all_point_violation'],sample['violation'],places=4)


if __name__=='__main__':unittest.main()
