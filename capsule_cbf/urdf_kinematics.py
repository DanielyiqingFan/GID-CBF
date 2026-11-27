"""Small dependency-free URDF FK and spatial-Jacobian implementation.

The runtime only needs revolute/continuous/prismatic joints on the path from
the URDF root to the capsule link. This keeps the real-time path independent
of Isaac Sim and of an external robotics middleware.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _rotation_xyz(rpy):
    roll, pitch, yaw = (float(value) for value in rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # URDF rpy is fixed-axis roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll).
    return np.asarray((
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    ), dtype=np.float64)


def _homogeneous(rotation, translation):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(translation, dtype=np.float64)
    return transform


def _axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    x, y, z = axis
    c, s = math.cos(float(angle)), math.sin(float(angle))
    one = 1.0 - c
    return np.asarray((
        (c + x * x * one, x * y * one - z * s, x * z * one + y * s),
        (y * x * one + z * s, c + y * y * one, y * z * one - x * s),
        (z * x * one - y * s, z * y * one + x * s, c + z * z * one),
    ), dtype=np.float64)


def _rotation_to_quaternion_wxyz(rotation):
    """Convert a proper rotation matrix to the bridge's wxyz convention."""
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = 2.0 * math.sqrt(trace + 1.0)
        return np.asarray((
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ))
    diagonal = np.diag(matrix)
    index = int(np.argmax(diagonal))
    if index == 0:
        scale = 2.0 * math.sqrt(max(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2], 1e-12))
        result = np.asarray(((matrix[2, 1] - matrix[1, 2]) / scale, 0.25 * scale,
                             (matrix[0, 1] + matrix[1, 0]) / scale,
                             (matrix[0, 2] + matrix[2, 0]) / scale))
    elif index == 1:
        scale = 2.0 * math.sqrt(max(1.0 - matrix[0, 0] + matrix[1, 1] - matrix[2, 2], 1e-12))
        result = np.asarray(((matrix[0, 2] - matrix[2, 0]) / scale,
                             (matrix[0, 1] + matrix[1, 0]) / scale, 0.25 * scale,
                             (matrix[1, 2] + matrix[2, 1]) / scale))
    else:
        scale = 2.0 * math.sqrt(max(1.0 - matrix[0, 0] - matrix[1, 1] + matrix[2, 2], 1e-12))
        result = np.asarray(((matrix[1, 0] - matrix[0, 1]) / scale,
                             (matrix[0, 2] + matrix[2, 0]) / scale,
                             (matrix[1, 2] + matrix[2, 1]) / scale, 0.25 * scale))
    return result / max(float(np.linalg.norm(result)), 1e-12)


@dataclass(frozen=True)
class URDFJoint:
    name: str
    parent: str
    child: str
    joint_type: str
    origin: np.ndarray
    axis: np.ndarray


class URDFKinematics:
    """FK and Jacobian for one URDF link chain."""

    def __init__(self, urdf_path, target_link, joint_names=None, allow_empty=False):
        self.urdf_path = str(Path(urdf_path).resolve())
        self.target_link = str(target_link)
        root = ET.parse(self.urdf_path).getroot()
        link_names = [element.attrib["name"] for element in root.findall("link")]
        if not link_names:
            raise ValueError("URDF contains no links")
        joints = []
        child_links = set()
        for element in root.findall("joint"):
            joint_type = element.attrib.get("type", "fixed")
            parent_element = element.find("parent")
            child_element = element.find("child")
            if parent_element is None or child_element is None:
                raise ValueError(f"Joint {element.attrib.get('name')} lacks parent/child")
            origin_element = element.find("origin")
            origin_xyz = self._vector(origin_element, "xyz", (0.0, 0.0, 0.0))
            origin_rpy = self._vector(origin_element, "rpy", (0.0, 0.0, 0.0))
            axis_element = element.find("axis")
            axis = self._vector(axis_element, "xyz", (1.0, 0.0, 0.0))
            joints.append(URDFJoint(
                name=element.attrib["name"],
                parent=parent_element.attrib["link"],
                child=child_element.attrib["link"],
                joint_type=joint_type,
                origin=_homogeneous(_rotation_xyz(origin_rpy), origin_xyz),
                axis=axis / max(float(np.linalg.norm(axis)), 1e-12),
            ))
            child_links.add(child_element.attrib["link"])
        if self.target_link not in link_names:
            raise ValueError(f"Target link {self.target_link!r} is not in {self.urdf_path}")
        roots = [name for name in link_names if name not in child_links]
        if len(roots) != 1:
            raise ValueError(f"URDF must have one tree root, found {roots}")
        self.root_link = roots[0]
        self._joint_by_parent = {joint.parent: joint for joint in joints}
        self.path_joints = self._find_path(joints)
        actuated = [joint for joint in self.path_joints if joint.joint_type in ("revolute", "continuous", "prismatic")]
        if joint_names is None:
            self.joint_names = tuple(joint.name for joint in actuated)
        else:
            requested = tuple(joint_names)
            by_name = {joint.name: joint for joint in actuated}
            missing = [name for name in requested if name not in by_name]
            if missing:
                raise ValueError(f"Requested joints are not on the target-link path: {missing}")
            self.joint_names = requested
            actuated = [by_name[name] for name in requested]
        self.actuated_joints = tuple(actuated)
        if len(self.actuated_joints) == 0 and not allow_empty:
            raise ValueError(f"No actuated joints found on path to {self.target_link}")

    @staticmethod
    def _vector(element, attribute, default):
        if element is None or attribute not in element.attrib:
            return np.asarray(default, dtype=np.float64)
        return np.asarray([float(value) for value in element.attrib[attribute].split()], dtype=np.float64)

    def _find_path(self, joints):
        children = {}
        for joint in joints:
            children.setdefault(joint.parent, []).append(joint)
        path = []

        def visit(link):
            if link == self.target_link:
                return True
            for joint in children.get(link, ()):
                if visit(joint.child):
                    path.append(joint)
                    return True
            return False

        if not visit(self.root_link):
            raise ValueError(f"No path from URDF root {self.root_link} to {self.target_link}")
        path.reverse()
        return tuple(path)

    def forward(self, q, local_point=(0.0, 0.0, 0.0)):
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (len(self.actuated_joints),):
            raise ValueError(f"Expected q shape {(len(self.actuated_joints),)}, got {q.shape}")
        q_by_name = dict(zip(self.joint_names, q))
        transform = np.eye(4, dtype=np.float64)
        joint_world_origins = []
        joint_world_axes = []
        joint_types = []
        for joint in self.path_joints:
            transform = transform @ joint.origin
            if joint.joint_type in ("revolute", "continuous", "prismatic"):
                joint_world_origins.append(transform[:3, 3].copy())
                joint_world_axes.append(transform[:3, :3] @ joint.axis)
                joint_types.append(joint.joint_type)
                value = float(q_by_name[joint.name])
                if joint.joint_type in ("revolute", "continuous"):
                    transform = transform @ _homogeneous(_axis_angle(joint.axis, value), (0.0, 0.0, 0.0))
                else:
                    transform = transform @ _homogeneous(np.eye(3), joint.axis * value)
        point_world = transform[:3, :3] @ np.asarray(local_point, dtype=np.float64) + transform[:3, 3]
        linear = np.zeros((3, len(self.actuated_joints)), dtype=np.float64)
        angular = np.zeros_like(linear)
        for index, (origin, axis, joint_type) in enumerate(zip(joint_world_origins, joint_world_axes, joint_types)):
            if joint_type == "prismatic":
                linear[:, index] = axis
            else:
                angular[:, index] = axis
                linear[:, index] = np.cross(axis, point_world - origin)
        return transform, linear, angular

    def capsule_state(self, q, local_center, local_orientation_wxyz=(1.0, 0.0, 0.0, 0.0)):
        link_transform, linear, angular = self.forward(q, local_center)
        local_rotation = self.quaternion_wxyz_to_rotation(local_orientation_wxyz)
        capsule_rotation = link_transform[:3, :3] @ local_rotation
        return {
            "center": link_transform[:3, 3].copy(),
            "orientation_wxyz": _rotation_to_quaternion_wxyz(capsule_rotation),
        }, linear, angular

    @staticmethod
    def quaternion_wxyz_to_rotation(quaternion):
        w, x, y, z = (float(value) for value in quaternion)
        return np.asarray((
            (1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)),
            (2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)),
            (2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)),
        ), dtype=np.float64)


class RelativeURDFKinematics:
    """FK/Jacobian expressed relative to a fixed reference link."""

    def __init__(self, urdf_path, target_link, joint_names, reference_link):
        self.root = URDFKinematics(urdf_path, target_link, joint_names)
        self.reference = URDFKinematics(urdf_path, reference_link, allow_empty=True)
        self.urdf_path = self.root.urdf_path
        self.target_link = target_link
        self.reference_link = reference_link
        self.joint_names = self.root.joint_names
        self.actuated_joints = self.root.actuated_joints
        reference_transform, _, _ = self.reference.forward(np.empty(0), (0.0, 0.0, 0.0))
        self._reference_translation = reference_transform[:3, 3]
        self._reference_rotation_transpose = reference_transform[:3, :3].T

    def forward(self, q, local_point=(0.0, 0.0, 0.0)):
        transform, linear, angular = self.root.forward(q, local_point)
        relative = np.eye(4, dtype=np.float64)
        relative[:3, :3] = self._reference_rotation_transpose @ transform[:3, :3]
        relative[:3, 3] = self._reference_rotation_transpose @ (transform[:3, 3] - self._reference_translation)
        return relative, self._reference_rotation_transpose @ linear, self._reference_rotation_transpose @ angular

    def capsule_state(self, q, local_center, local_orientation_wxyz=(1.0, 0.0, 0.0, 0.0)):
        link_transform, linear, angular = self.forward(q, local_center)
        local_rotation = URDFKinematics.quaternion_wxyz_to_rotation(local_orientation_wxyz)
        capsule_rotation = link_transform[:3, :3] @ local_rotation
        return {
            "center": link_transform[:3, 3].copy(),
            "orientation_wxyz": _rotation_to_quaternion_wxyz(capsule_rotation),
        }, linear, angular
