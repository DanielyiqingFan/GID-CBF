"""Development-only parity check, run from the original workspace root."""
import sys
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'capsule_cbf_frozen'))
from benchmark_jax_fk_control_chain import JaxFKAdapter
from clutter_five_capsule_teleop import FiveCapsuleSimulator
from capsule_cbf.controller import Controller


def main():
    sim = FiveCapsuleSimulator(); sim.shared = JaxFKAdapter(sim.shared)
    base = ROOT / 'capsule_cbf_frozen'
    ctrl = Controller(base/'assets/robot.urdf', base/'configs/capsules.json', sim.local_cloud,
        tip_link='oarbot_silver/j2n6s300_link_6',
        joint_names=tuple(f'oarbot_silver/j2n6s300_joint_{i}' for i in range(1, 7)),
        reference_link='oarbot_silver/j2n6s300_link_base', capsule_names=sim.names,
        atlas_settings=[(32,16,4), (32,16,4), (16,12,3), (16,8,2), (32,16,4)],
        velocity_limits=[.6283185307]*3+[.837758041]*3)
    q = sim.q.copy(); maximum = 0.; samples=[]
    for step in range(15):
        details, expected, nominal, info, violation = sim.compute(q, np.array([0.,0.,-1.]))
        actual, diag = ctrl.step(q, nominal)
        maximum = max(maximum, float(np.max(np.abs(actual-expected))))
        assert info['constraint_count'] == diag['qp']['constraint_count'], step
        assert abs(violation-diag['max_all_point_violation']) < 1e-4, step
        samples.append(dict(q=q.tolist(),nominal=nominal.tolist(),qdot=expected.tolist(),
                            constraint_count=info['constraint_count'],violation=violation))
        q = q + .05*expected
    assert maximum < 1e-4, maximum
    print('15 states matched; maximum qdot difference:', maximum)
    (base/'tests/golden_states.json').write_text(json.dumps(samples,indent=2),encoding='utf-8')


if __name__ == '__main__': main()
