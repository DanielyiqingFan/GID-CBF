import math
from dataclasses import dataclass


def infer_local_min_distance_epsilon(
    point_noise_std,
    distance_noise_scale=1.0,
    sigma_multiplier=1.645,
    quantization_allowance=0.0,
):
    """Estimate a local-min tolerance from independent Gaussian noise."""
    values = (
        point_noise_std,
        distance_noise_scale,
        sigma_multiplier,
        quantization_allowance,
    )
    if any(value < 0.0 for value in values):
        raise ValueError("noise parameters must be non-negative")
    neighbor_difference_std = math.sqrt(2.0) * (
        point_noise_std * distance_noise_scale
    )
    return sigma_multiplier * neighbor_difference_std + quantization_allowance


def infer_midpoint_sampling_epsilon(
    point_spacing,
    capsule_radius,
    safe_distance,
):
    """Worst range excess when contact lies midway between two samples."""
    values = (point_spacing, capsule_radius, safe_distance)
    if any(value < 0.0 for value in values):
        raise ValueError("sampling geometry must be non-negative")
    axis_distance = capsule_radius + safe_distance
    return math.hypot(axis_distance, 0.5 * point_spacing) - axis_distance


POINT_NOISE_STD = 0.0
# Keep strict minima as basin anchors. Plateau growth compares noisy distance
# samples, so its tolerance uses the difference of two independent samples.
LOCAL_MIN_AUTO_EPSILON = infer_local_min_distance_epsilon(POINT_NOISE_STD)
LOCAL_MIN_EPSILON_MANUAL_ADJUSTMENT = -LOCAL_MIN_AUTO_EPSILON
LOCAL_MIN_DISTANCE_EPSILON = max(
    0.0,
    LOCAL_MIN_AUTO_EPSILON + LOCAL_MIN_EPSILON_MANUAL_ADJUSTMENT,
)


@dataclass(frozen=True)
class CapsuleConfig:
    radius: float = 8.0
    half_segment: float = 14.0
    query_range: float = 40.0

    @property
    def characteristic_length(self):
        return self.radius + self.half_segment

    @property
    def link_tip_length(self):
        return 2.0 * self.characteristic_length


@dataclass(frozen=True)
class AtlasConfig:
    azimuth_sectors: int = 48
    elevation_sectors: int = 18
    cap_rows: int = 5
    max_empty_steps: int = 10
    surfel_splat_steps: int = 1
    surfel_occlusion_gap: float = 2.0 * CapsuleConfig.radius
    local_min_epsilon: float = LOCAL_MIN_DISTANCE_EPSILON
    basin_persistence_threshold: float = LOCAL_MIN_AUTO_EPSILON

    @property
    def cylinder_rows(self):
        return self.elevation_sectors - 2 * self.cap_rows


@dataclass(frozen=True)
class RobotConfig:
    ball_speed: float = 5.0
    height_speed: float = 4.0
    base_yaw_rate: float = math.radians(3.0)
    joint_rate: float = math.radians(3.0)
    joint_min_angle: float = math.radians(-135.0)
    joint_max_angle: float = math.radians(135.0)
    joint_limit_gain: float = 0.25
    joint_preference_factor: float = 0.1
    x_min: float = -230.0
    x_max: float = 230.0
    y_min: float = -190.0
    y_max: float = 190.0
    world_ceiling: float = 165.0


@dataclass(frozen=True)
class CBFConfig:
    safe_distance: float = 18.0
    alpha: float = 1.0
    basin_softmin_beta: float = 1.0
    basin_edge_exponent: float = 1.0
    basin_edge_floor: float = 0.2
    plane_fit_enabled: bool = True
    plane_fit_min_points: int = 8
    plane_fit_planarity_ratio: float = 0.05
    plane_fit_huber_iterations: int = 2
    plane_fit_huber_scale: float = 1.345
    eps_abs: float = 1e-9
    eps_rel: float = 1e-9
    eps_duality_gap_abs: float = 1e-10
    eps_duality_gap_rel: float = 1e-10
    max_iterations: int = 100
    feasibility_tolerance: float = 1e-7


@dataclass(frozen=True)
class GUIConfig:
    width: int = 1360
    height: int = 760
    center_x: int = 510
    center_y: int = 460
    scale: float = 1.55
    frame_ms: int = 16


CAPSULE = CapsuleConfig()
ATLAS = AtlasConfig()
ROBOT = RobotConfig()
CBF = CBFConfig()
GUI = GUIConfig()

BASE_YAW_VELOCITY_WEIGHT = CAPSULE.link_tip_length ** 2
JOINT_VELOCITY_WEIGHT = (
    ROBOT.joint_preference_factor * CAPSULE.link_tip_length ** 2
)

POINT_NOISE_SEED = 20260714
OBSTACLE_POINT_STEP = 5
ARC_ANGLE_STEP_DEG = 2
ARC_HEIGHT_STEP = 4
SPATIAL_CELL_SIZE = CAPSULE.query_range
