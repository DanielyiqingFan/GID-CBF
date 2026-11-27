"""Single-pass URDF FK/Jacobian for rigid capsules on one serial arm chain.

This is an offline kinematics component; it does not implement a controller.
"""
from collections import defaultdict

import numpy as np

from .urdf_kinematics import (
    RelativeURDFKinematics, _axis_angle, _homogeneous, _rotation_to_quaternion_wxyz, _rotation_xyz,
)


class SharedCapsuleKinematics:
    def __init__(self,urdf_path,tip_link,joint_names,reference_link,primitives):
        self.kin=RelativeURDFKinematics(urdf_path,tip_link,joint_names,reference_link)
        self.joint_names=tuple(joint_names)
        self.index={name:i for i,name in enumerate(self.joint_names)}
        self.primitives=list(primitives)
        self.local_positions=[np.asarray(p['local_position'],dtype=np.float64) for p in self.primitives]
        self.local_rotations=[_rotation_xyz(p['local_rpy']) for p in self.primitives]
        self.targets=defaultdict(list)
        reachable={joint.child for joint in self.kin.root.path_joints}|{self.kin.root.root_link}
        for i,p in enumerate(self.primitives):
            if p['parent_link'] not in reachable:raise ValueError(f"Capsule link is not on tip chain: {p['parent_link']}")
            self.targets[p['parent_link']].append(i)

    def states(self,q):
        q=np.asarray(q,dtype=np.float64)
        if q.shape!=(len(self.joint_names),):raise ValueError(f'Expected {len(self.joint_names)} joint angles')
        tf=np.eye(4,dtype=np.float64);origins=[];axes=[];joint_types=[];indices=[]
        output=[None]*len(self.primitives)
        ref_r=self.kin._reference_rotation_transpose;ref_t=self.kin._reference_translation

        def capture(link):
            for i in self.targets.get(link,()):
                center_world=tf[:3,3]+tf[:3,:3]@self.local_positions[i]
                center=ref_r@(center_world-ref_t)
                rotation=ref_r@tf[:3,:3]@self.local_rotations[i]
                linear=np.zeros((3,len(q)),dtype=np.float64);angular=np.zeros_like(linear)
                if indices:
                    axes_array=np.asarray(axes);origins_array=np.asarray(origins)
                    angular_world=np.where(np.asarray(joint_types)[:,None]=='prismatic',0.,axes_array)
                    linear_world=np.where(np.asarray(joint_types)[:,None]=='prismatic',axes_array,
                        np.cross(axes_array,center_world-origins_array))
                    linear[:,indices]=ref_r@linear_world.T
                    angular[:,indices]=ref_r@angular_world.T
                p=self.primitives[i]
                cap=dict(center=center,rotation_matrix=rotation,orientation_wxyz=_rotation_to_quaternion_wxyz(rotation),
                         radius=p['radius'],half_segment=p['half_length'])
                output[i]=(cap,linear,angular)

        capture(self.kin.root.root_link)
        for joint in self.kin.root.path_joints:
            tf=tf@joint.origin
            if joint.joint_type in ('revolute','continuous','prismatic'):
                index=self.index[joint.name];indices.append(index)
                origins.append(tf[:3,3].copy());axes.append(tf[:3,:3]@joint.axis);joint_types.append(joint.joint_type)
                if joint.joint_type=='prismatic':motion=_homogeneous(np.eye(3),joint.axis*q[index])
                else:motion=_homogeneous(_axis_angle(joint.axis,q[index]),(0.,0.,0.))
                tf=tf@motion
            capture(joint.child)
        if any(item is None for item in output):raise RuntimeError('Failed to evaluate all capsule link poses')
        return output
