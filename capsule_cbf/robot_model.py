import math
from dataclasses import dataclass

import numpy as np

from .config import CAPSULE, ROBOT, CapsuleConfig, RobotConfig


@dataclass(frozen=True)
class LinkPose:
    center: np.ndarray
    orientation_wxyz: np.ndarray


def cross3(vector_a, vector_b):
    return np.cross(
        np.asarray(vector_a, dtype=np.float64),
        np.asarray(vector_b, dtype=np.float64),
    )


def quaternion_multiply(quaternion_a, quaternion_b):
    aw, ax, ay, az = quaternion_a
    bw, bx, by, bz = quaternion_b
    return np.asarray((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), dtype=np.float64)


class TwoLinkRobotModel:
    """Five-DOF base-translation, base-yaw, revolute-joint model."""

    velocity_dimension = 5

    def __init__(
        self,
        capsule_config: CapsuleConfig = CAPSULE,
        robot_config: RobotConfig = ROBOT,
        base_position=(0.0, 0.0, 55.0),
        base_yaw=0.0,
        joint_angle=0.0,
        link_count=2,
    ):
        if link_count not in (1, 2):
            raise ValueError("link_count must be 1 or 2")
        self.capsule_config = capsule_config
        self.config = robot_config
        self.link_count = int(link_count)
        self.base_position = np.asarray(base_position, dtype=np.float64)
        self.base_yaw = float(base_yaw)
        self.joint_angle = float(joint_angle)

    @property
    def generalized_position(self):
        return np.asarray((
            *self.base_position,
            self.base_yaw,
            self.joint_angle,
        ), dtype=np.float64)

    def set_generalized_position(self, position):
        values = np.asarray(position, dtype=np.float64)
        if values.shape != (5,):
            raise ValueError("generalized position must have shape (5,)")
        self.base_position[:] = values[:3]
        self.base_yaw = float(values[3])
        self.joint_angle = float(values[4])

    def joint_position(self):
        position = self.base_position.copy()
        position[2] += self.capsule_config.characteristic_length
        return position

    @staticmethod
    def base_yaw_axis_world():
        return np.asarray((0.0, 0.0, 1.0), dtype=np.float64)

    def joint_axis_world(self):
        return np.asarray((
            -math.sin(self.base_yaw),
            math.cos(self.base_yaw),
            0.0,
        ), dtype=np.float64)

    def child_axis_direction(self):
        radial = math.sin(self.joint_angle)
        return np.asarray((
            math.cos(self.base_yaw) * radial,
            math.sin(self.base_yaw) * radial,
            math.cos(self.joint_angle),
        ), dtype=np.float64)

    def child_center(self):
        return (
            self.joint_position()
            + self.capsule_config.characteristic_length
            * self.child_axis_direction()
        )

    def link_pose(self, link_index):
        half_yaw = self.base_yaw / 2.0
        base_orientation = np.asarray((
            math.cos(half_yaw),
            0.0,
            0.0,
            math.sin(half_yaw),
        ), dtype=np.float64)
        if link_index == 0:
            return LinkPose(self.base_position.copy(), base_orientation)
        if link_index != 1:
            raise IndexError("two-link model only has link indices 0 and 1")
        half_joint = self.joint_angle / 2.0
        joint_orientation = np.asarray((
            math.cos(half_joint),
            0.0,
            math.sin(half_joint),
            0.0,
        ), dtype=np.float64)
        return LinkPose(
            self.child_center(),
            quaternion_multiply(base_orientation, joint_orientation),
        )

    def constraint_coefficients(self, link_index, application_point, normal):
        application_point = np.asarray(application_point, dtype=np.float64)
        normal = np.asarray(normal, dtype=np.float64)
        base_tangent = cross3(
            self.base_yaw_axis_world(),
            application_point - self.base_position,
        )
        joint_coefficient = 0.0
        if link_index == 1:
            joint_tangent = cross3(
                self.joint_axis_world(),
                application_point - self.joint_position(),
            )
            joint_coefficient = float(normal @ joint_tangent)
        elif link_index != 0:
            raise IndexError("two-link model only has link indices 0 and 1")
        return np.asarray((
            *normal,
            float(normal @ base_tangent),
            joint_coefficient,
        ), dtype=np.float64)

    def link_spatial_jacobian(self, link_index, reference_point):
        """Map generalized velocity to linear/angular velocity at a point."""
        reference_point = np.asarray(reference_point, dtype=np.float64)
        jacobian = np.zeros(
            (6, self.velocity_dimension), dtype=np.float64
        )
        jacobian[:3, :3] = np.eye(3)

        base_axis = self.base_yaw_axis_world()
        jacobian[:3, 3] = cross3(
            base_axis, reference_point - self.base_position
        )
        jacobian[3:, 3] = base_axis

        if link_index == 1:
            joint_axis = self.joint_axis_world()
            jacobian[:3, 4] = cross3(
                joint_axis, reference_point - self.joint_position()
            )
            jacobian[3:, 4] = joint_axis
        elif link_index != 0:
            raise IndexError("two-link model only has link indices 0 and 1")
        return jacobian

    def constraint_coefficients_batch(
        self, link_index, application_points, normals
    ):
        application_points = np.asarray(application_points, dtype=np.float64)
        normals = np.asarray(normals, dtype=np.float64)
        base_levers = application_points - self.base_position
        base_tangents = np.column_stack((
            -base_levers[:, 1],
            base_levers[:, 0],
            np.zeros(base_levers.shape[0]),
        ))
        base_coefficients = np.einsum(
            "ij,ij->i", normals, base_tangents
        )
        joint_coefficients = np.zeros(normals.shape[0], dtype=np.float64)
        if link_index == 1:
            joint_tangents = np.cross(
                self.joint_axis_world(),
                application_points - self.joint_position(),
            )
            joint_coefficients = np.einsum(
                "ij,ij->i", normals, joint_tangents
            )
        elif link_index != 0:
            raise IndexError("two-link model only has link indices 0 and 1")
        return np.column_stack((
            normals,
            base_coefficients,
            joint_coefficients,
        ))

    def base_position_bounds(self):
        if self.link_count == 1:
            radius = self.capsule_config.radius
            length = self.capsule_config.characteristic_length
            return np.asarray((
                self.config.x_min + radius,
                self.config.x_max - radius,
                self.config.y_min + radius,
                self.config.y_max - radius,
                length,
                self.config.world_ceiling - length,
            ), dtype=np.float64)
        axis_x, axis_y, axis_z = self.child_axis_direction()
        length = self.capsule_config.characteristic_length
        radius = self.capsule_config.radius
        half_segment = self.capsule_config.half_segment
        center_x_offset = length * axis_x
        center_y_offset = length * axis_y
        center_z_offset = length + length * axis_z
        child_x_extent = half_segment * abs(axis_x) + radius
        child_y_extent = half_segment * abs(axis_y) + radius
        child_z_extent = half_segment * abs(axis_z) + radius
        min_x_offset = min(-radius, center_x_offset - child_x_extent)
        max_x_offset = max(radius, center_x_offset + child_x_extent)
        min_y_offset = min(-radius, center_y_offset - child_y_extent)
        max_y_offset = max(radius, center_y_offset + child_y_extent)
        min_z_offset = min(-length, center_z_offset - child_z_extent)
        max_z_offset = max(length, center_z_offset + child_z_extent)
        return np.asarray((
            self.config.x_min - min_x_offset,
            self.config.x_max - max_x_offset,
            self.config.y_min - min_y_offset,
            self.config.y_max - max_y_offset,
            -min_z_offset,
            self.config.world_ceiling - max_z_offset,
        ), dtype=np.float64)

    def velocity_bounds(self):
        if self.link_count == 1:
            joint_lower = joint_upper = 0.0
        else:
            joint_lower = max(
                -self.config.joint_rate,
                -self.config.joint_limit_gain
                * (self.joint_angle - self.config.joint_min_angle),
            )
            joint_upper = min(
                self.config.joint_rate,
                self.config.joint_limit_gain
                * (self.config.joint_max_angle - self.joint_angle),
            )
        lower = np.asarray((
            -self.config.ball_speed,
            -self.config.ball_speed,
            -self.config.height_speed,
            -self.config.base_yaw_rate,
            joint_lower,
        ), dtype=np.float64)
        upper = np.asarray((
            self.config.ball_speed,
            self.config.ball_speed,
            self.config.height_speed,
            self.config.base_yaw_rate,
            joint_upper,
        ), dtype=np.float64)
        return lower, upper

    def integrate(self, command):
        command = np.asarray(command, dtype=np.float64)
        if command.shape != (5,):
            raise ValueError("command must have shape (5,)")
        lower, upper = self.velocity_bounds()
        command = np.clip(command, lower, upper)
        self.joint_angle = float(np.clip(
            self.joint_angle + command[4],
            self.config.joint_min_angle,
            self.config.joint_max_angle,
        ))
        self.base_yaw = float(
            (self.base_yaw + command[3] + math.pi) % (2.0 * math.pi)
            - math.pi
        )
        bounds = self.base_position_bounds()
        self.base_position[0] = np.clip(
            self.base_position[0] + command[0], bounds[0], bounds[1]
        )
        self.base_position[1] = np.clip(
            self.base_position[1] + command[1], bounds[2], bounds[3]
        )
        self.base_position[2] = np.clip(
            self.base_position[2] + command[2], bounds[4], bounds[5]
        )
        return command
