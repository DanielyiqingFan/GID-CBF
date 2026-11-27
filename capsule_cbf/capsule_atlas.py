import math
import time
from dataclasses import dataclass, field

import numpy as np

from .config import ATLAS, CAPSULE, AtlasConfig, CapsuleConfig
from .robot_model import LinkPose


class LinkAtlasBuffer:
    def __init__(self, node_count):
        self.distance = np.full(node_count, np.inf, dtype=np.float32)
        self.point_index = np.full(node_count, -1, dtype=np.int32)
        self.occupied = np.zeros(node_count, dtype=np.bool_)

    def reset(self):
        self.distance.fill(np.inf)
        self.point_index.fill(-1)
        self.occupied.fill(False)


@dataclass
class LinkAtlasResult:
    link_index: int
    raw_points: np.ndarray
    visible_points: list
    selected_points: list
    selected_keys: set
    cluster_assignments: dict
    surface_points: dict
    raw_seed_count: int
    region_count: int
    occupied_surface_ids: np.ndarray
    timings_ms: dict = field(default_factory=dict)
    seed_persistence: dict = field(default_factory=dict)
    seed_survivors: dict = field(default_factory=dict)
    surface_basin_assignments: dict = field(default_factory=dict)


def rotation_matrix(orientation_wxyz):
    w, x, y, z = orientation_wxyz
    return np.asarray((
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    ), dtype=np.float64)


class CapsuleSurfaceAtlas:
    """Capsule z-buffer and intrinsic atlas with an explicit pose API."""

    def __init__(
        self,
        capsule_config: CapsuleConfig = CAPSULE,
        atlas_config: AtlasConfig = ATLAS,
    ):
        if atlas_config.basin_persistence_threshold < 0.0:
            raise ValueError(
                "basin_persistence_threshold must be non-negative"
            )
        self.capsule = capsule_config
        self.config = atlas_config
        self.south_pole_row = 0
        self.north_pole_row = atlas_config.elevation_sectors - 1
        self.surface_keys = tuple(self.valid_surface_keys())
        self.surface_key_to_id = {
            key: index for index, key in enumerate(self.surface_keys)
        }
        self.surface_id_to_key = self.surface_keys
        self.num_surface_nodes = len(self.surface_keys)
        self.surface_id_lookup = np.full(
            (atlas_config.elevation_sectors, atlas_config.azimuth_sectors),
            -1,
            dtype=np.int32,
        )
        for surface_id, (azimuth, row) in enumerate(self.surface_keys):
            if self.surface_row_is_pole(row):
                self.surface_id_lookup[row, :] = surface_id
            else:
                self.surface_id_lookup[row, azimuth] = surface_id
        self.surface_adjacency = self.build_surface_adjacency()
        graph_rings = self.build_surface_graph_rings(
            atlas_config.max_empty_steps
        )
        self.surface_graph_rings_id = tuple(
            tuple(
                np.asarray(
                    [self.surface_key_to_id[key] for key in ring],
                    dtype=np.int32,
                )
                for ring in graph_rings[key]
            )
            for key in self.surface_keys
        )
        self.surface_direction_rays_id = (
            self.build_surface_direction_rays_id(
                atlas_config.max_empty_steps
            )
        )
        max_ray_count = max(
            len(rays) for rays in self.surface_direction_rays_id
        )
        self.surface_direction_ray_count = np.asarray(
            [len(rays) for rays in self.surface_direction_rays_id],
            dtype=np.int32,
        )
        self.surface_direction_ray_matrix_id = np.full(
            (
                self.num_surface_nodes,
                max_ray_count,
                atlas_config.max_empty_steps,
            ),
            self.num_surface_nodes,
            dtype=np.int32,
        )
        for surface_id, rays in enumerate(
            self.surface_direction_rays_id
        ):
            for ray_index, (_direction, ray_ids) in enumerate(rays):
                self.surface_direction_ray_matrix_id[
                    surface_id, ray_index, :len(ray_ids)
                ] = ray_ids
        unknown_distance = atlas_config.max_empty_steps + 1
        self.surface_graph_distance_steps = np.full(
            (self.num_surface_nodes, self.num_surface_nodes),
            unknown_distance,
            dtype=np.uint8,
        )
        np.fill_diagonal(self.surface_graph_distance_steps, 0)
        for surface_id, rings in enumerate(self.surface_graph_rings_id):
            for steps, ring_ids in enumerate(rings, start=1):
                self.surface_graph_distance_steps[surface_id, ring_ids] = steps
        if not 0 <= atlas_config.surfel_splat_steps <= len(
            self.surface_graph_rings_id[0]
        ):
            raise ValueError("surfel_splat_steps is outside atlas rings")
        splat_ids = []
        for surface_id, rings in enumerate(
            self.surface_graph_rings_id
        ):
            neighborhoods = [np.asarray((surface_id,), dtype=np.int32)]
            neighborhoods.extend(
                rings[:atlas_config.surfel_splat_steps]
            )
            splat_ids.append(np.concatenate(neighborhoods))
        max_splat_count = max(len(ids) for ids in splat_ids)
        self.surface_surfel_splat_matrix_id = np.full(
            (self.num_surface_nodes, max_splat_count),
            self.num_surface_nodes,
            dtype=np.int32,
        )
        for surface_id, ids in enumerate(splat_ids):
            self.surface_surfel_splat_matrix_id[
                surface_id, :len(ids)
            ] = ids

    def new_buffer(self):
        return LinkAtlasBuffer(self.num_surface_nodes)

    def surface_row_is_pole(self, row):
        return row in (self.south_pole_row, self.north_pole_row)

    def canonical_surface_key(self, azimuth_index, row):
        if self.surface_row_is_pole(row):
            return 0, row
        return azimuth_index % self.config.azimuth_sectors, row

    def valid_surface_keys(self):
        for row in range(self.config.elevation_sectors):
            if self.surface_row_is_pole(row):
                yield 0, row
            else:
                for azimuth in range(self.config.azimuth_sectors):
                    yield azimuth, row

    def build_surface_adjacency(self):
        azimuth_count = self.config.azimuth_sectors
        row_count = self.config.elevation_sectors
        adjacency = {key: set() for key in self.valid_surface_keys()}
        for azimuth, row in adjacency:
            key = (azimuth, row)
            if not self.surface_row_is_pole(row):
                adjacency[key].update((
                    ((azimuth - 1) % azimuth_count, row),
                    ((azimuth + 1) % azimuth_count, row),
                ))
            for neighbor_row in (row - 1, row + 1):
                if not 0 <= neighbor_row < row_count:
                    continue
                if self.surface_row_is_pole(neighbor_row):
                    adjacency[key].add((0, neighbor_row))
                elif self.surface_row_is_pole(row):
                    adjacency[key].update(
                        (neighbor_azimuth, neighbor_row)
                        for neighbor_azimuth in range(azimuth_count)
                    )
                else:
                    adjacency[key].update(
                        ((azimuth + offset) % azimuth_count, neighbor_row)
                        for offset in (-1, 0, 1)
                    )
        return adjacency

    def build_surface_graph_rings(self, max_steps):
        rings = {}
        for start_key in self.surface_adjacency:
            visited = {start_key}
            frontier = {start_key}
            key_rings = []
            for _step in range(max_steps):
                next_frontier = set()
                for key in frontier:
                    next_frontier.update(self.surface_adjacency[key] - visited)
                if not next_frontier:
                    break
                key_rings.append(tuple(sorted(
                    next_frontier, key=lambda key: (key[1], key[0])
                )))
                visited.update(next_frontier)
                frontier = next_frontier
            rings[start_key] = tuple(key_rings)
        return rings

    def iter_surface_direction_keys(self, start_key, max_steps):
        start_azimuth, start_row = start_key
        azimuth_count = self.config.azimuth_sectors
        if self.surface_row_is_pole(start_row):
            row_direction = (
                1 if start_row == self.south_pole_row else -1
            )
            directions = [
                (azimuth, 0, row_direction)
                for azimuth in range(azimuth_count)
            ]
        else:
            directions = [
                (start_azimuth, da, dr)
                for da in (-1, 0, 1)
                for dr in (-1, 0, 1)
                if da != 0 or dr != 0
            ]
        for ray_azimuth, da, dr in directions:
            keys = []
            for steps in range(1, max_steps + 1):
                row = start_row + dr * steps
                if not 0 <= row < self.config.elevation_sectors:
                    break
                azimuth = (
                    ray_azimuth
                    if self.surface_row_is_pole(start_row)
                    else (start_azimuth + da * steps) % azimuth_count
                )
                key = self.canonical_surface_key(azimuth, row)
                keys.append(key)
                if self.surface_row_is_pole(row):
                    break
            if keys:
                yield (ray_azimuth, da, dr), tuple(keys)

    def build_surface_direction_rays_id(self, max_steps):
        return tuple(
            tuple(
                (
                    direction,
                    np.asarray(
                        [
                            self.surface_key_to_id[ray_key]
                            for ray_key in ray_keys
                        ],
                        dtype=np.int32,
                    ),
                )
                for direction, ray_keys in self.iter_surface_direction_keys(
                    key, max_steps
                )
            )
            for key in self.surface_keys
        )

    def world_points_to_body(self, points_world, pose: LinkPose):
        points_world = np.asarray(points_world, dtype=np.float64)
        return (
            rotation_matrix(pose.orientation_wxyz).T
            @ (points_world - pose.center).T
        ).T

    def body_points_to_world(self, points_body, pose: LinkPose):
        points_body = np.asarray(points_body, dtype=np.float64)
        return (
            rotation_matrix(pose.orientation_wxyz) @ points_body.T
        ).T + pose.center

    def axis_endpoints(self, pose: LinkPose):
        axis = rotation_matrix(pose.orientation_wxyz)[:, 2]
        offset = axis * self.capsule.half_segment
        return pose.center - offset, pose.center + offset

    def closest_axis_point(self, point_world, pose: LinkPose):
        point = np.asarray(point_world, dtype=np.float64)
        endpoint_a, endpoint_b = self.axis_endpoints(pose)
        segment = endpoint_b - endpoint_a
        parameter = np.clip(
            (point - endpoint_a) @ segment / (segment @ segment), 0.0, 1.0
        )
        return endpoint_a + parameter * segment

    def closest_axis_points(self, points_world, pose: LinkPose):
        points = np.asarray(points_world, dtype=np.float64)
        if points.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)
        endpoint_a, endpoint_b = self.axis_endpoints(pose)
        segment = endpoint_b - endpoint_a
        parameters = np.clip(
            (points - endpoint_a) @ segment / float(segment @ segment),
            0.0,
            1.0,
        )
        return endpoint_a + parameters[:, None] * segment

    def closest_surface_point(self, point_world, pose: LinkPose):
        point = np.asarray(point_world, dtype=np.float64)
        axis_point = self.closest_axis_point(point, pose)
        offset = point - axis_point
        length = np.linalg.norm(offset)
        if length < 1e-9:
            return axis_point + rotation_matrix(pose.orientation_wxyz)[:, 0] * self.capsule.radius
        return axis_point + offset * self.capsule.radius / length

    def closest_surface_points(self, points_world, pose: LinkPose):
        """Vectorized closest capsule surface points for one fixed pose."""
        points = np.asarray(points_world, dtype=np.float64)
        if points.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)
        axis_points = self.closest_axis_points(points, pose)
        offsets = points - axis_points
        lengths = np.linalg.norm(offsets, axis=1)
        safe_lengths = np.where(lengths < 1e-9, 1.0, lengths)
        surface_points = (
            axis_points
            + offsets * (self.capsule.radius / safe_lengths)[:, None]
        )
        zero_mask = lengths < 1e-9
        if np.any(zero_mask):
            radial_axis = rotation_matrix(pose.orientation_wxyz)[:, 0]
            surface_points[zero_mask] = (
                axis_points[zero_mask] + radial_axis * self.capsule.radius
            )
        return surface_points

    def surface_ids_from_body_points(self, points_body, include_ambiguity=False):
        radius = self.capsule.radius
        half = self.capsule.half_segment
        azimuth_count = self.config.azimuth_sectors
        cap_rows = self.config.cap_rows
        cylinder_rows = self.config.cylinder_rows
        local_x, local_y, local_z = points_body.T
        axis_z = np.clip(local_z, -half, half)
        offset_z = local_z - axis_z
        offset_norm = np.sqrt(local_x * local_x + local_y * local_y + offset_z * offset_z)
        zero_mask = offset_norm < 1e-9
        safe_norm = np.where(zero_mask, 1.0, offset_norm)
        azimuth_scaled = (
            (np.arctan2(local_y, local_x) + np.pi) / (2.0 * np.pi)
            * azimuth_count
        )
        azimuth_ids = np.clip(
            np.floor(azimuth_scaled).astype(np.int32), 0, azimuth_count - 1
        )
        row_ids = np.empty(points_body.shape[0], dtype=np.int32)
        ambiguity = (
            (offset_norm < 1e-7)
            | (np.abs(azimuth_scaled - np.rint(azimuth_scaled)) < 1e-10)
            | (np.abs(np.abs(local_z) - half) < 1e-10)
        )
        south = axis_z <= -half + 1e-9
        north = axis_z >= half - 1e-9
        cylinder = ~(south | north)
        if np.any(south):
            scaled = np.arccos(np.clip(-offset_z[south] / safe_norm[south], 0.0, 1.0)) / (np.pi / 2.0) * cap_rows
            ambiguity[south] |= np.abs(scaled - np.rint(scaled)) < 1e-10
            row_ids[south] = np.clip(np.floor(scaled).astype(np.int32), 0, cap_rows - 1)
        if np.any(north):
            scaled = np.arccos(np.clip(offset_z[north] / safe_norm[north], 0.0, 1.0)) / (np.pi / 2.0) * cap_rows
            ambiguity[north] |= np.abs(scaled - np.rint(scaled)) < 1e-10
            band = np.clip(np.floor(scaled).astype(np.int32), 0, cap_rows - 1)
            row_ids[north] = self.north_pole_row - band
        if np.any(cylinder):
            scaled = (axis_z[cylinder] + half) / (2.0 * half) * cylinder_rows
            ambiguity[cylinder] |= np.abs(scaled - np.rint(scaled)) < 1e-10
            row_ids[cylinder] = cap_rows + np.clip(
                np.floor(scaled).astype(np.int32), 0, cylinder_rows - 1
            )
        azimuth_ids[zero_mask] = 0
        row_ids[zero_mask] = self.north_pole_row
        pole_mask = (row_ids == self.south_pole_row) | (row_ids == self.north_pole_row)
        azimuth_ids[pole_mask] = 0
        surface_ids = self.surface_id_lookup[row_ids, azimuth_ids]
        if include_ambiguity:
            return surface_ids, azimuth_ids, row_ids, ambiguity
        return surface_ids, azimuth_ids, row_ids

    def surface_key(self, point_world, pose: LinkPose):
        local = self.world_points_to_body(
            np.asarray(point_world, dtype=np.float64).reshape(1, 3), pose
        )[0]
        axis_z = float(np.clip(local[2], -self.capsule.half_segment, self.capsule.half_segment))
        offset = local - np.asarray((0.0, 0.0, axis_z))
        length = np.linalg.norm(offset)
        if length < 1e-9:
            return 0, self.north_pole_row
        surface = np.asarray((0.0, 0.0, axis_z)) + self.capsule.radius * offset / length
        azimuth = (math.atan2(surface[1], surface[0]) + math.pi) / (2.0 * math.pi)
        azimuth_index = min(
            self.config.azimuth_sectors - 1,
            int(azimuth * self.config.azimuth_sectors),
        )
        half = self.capsule.half_segment
        radius = self.capsule.radius
        if axis_z <= -half + 1e-9:
            cosine = np.clip(-(surface[2] + half) / radius, 0.0, 1.0)
            row = min(self.config.cap_rows - 1, int(math.acos(cosine) / (math.pi / 2.0) * self.config.cap_rows))
        elif axis_z >= half - 1e-9:
            cosine = np.clip((surface[2] - half) / radius, 0.0, 1.0)
            band = min(self.config.cap_rows - 1, int(math.acos(cosine) / (math.pi / 2.0) * self.config.cap_rows))
            row = self.north_pole_row - band
        else:
            ratio = (axis_z + half) / (2.0 * half)
            row = self.config.cap_rows + min(
                self.config.cylinder_rows - 1,
                int(ratio * self.config.cylinder_rows),
            )
        return self.canonical_surface_key(azimuth_index, row)

    def surface_ids(self, points_world, pose: LinkPose):
        points_world = np.asarray(points_world, dtype=np.float64)
        if points_world.shape[0] == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, empty
        points_body = self.world_points_to_body(points_world, pose)
        surface_ids, azimuth_ids, row_ids, ambiguity = (
            self.surface_ids_from_body_points(points_body, True)
        )
        for point_index in np.flatnonzero(ambiguity):
            key = self.surface_key(points_world[point_index], pose)
            surface_ids[point_index] = self.surface_key_to_id[key]
            azimuth_ids[point_index], row_ids[point_index] = key
        return surface_ids, azimuth_ids, row_ids

    def surfel_z_buffer_winners(self, distances, surface_ids):
        distances = np.asarray(distances)
        surface_ids = np.asarray(surface_ids, dtype=np.int32)
        point_indices = np.arange(distances.shape[0], dtype=np.int32)
        target_matrix = self.surface_surfel_splat_matrix_id[surface_ids]
        valid = target_matrix < self.num_surface_nodes
        target_ids = target_matrix[valid]
        source_indices = np.broadcast_to(
            point_indices[:, None], target_matrix.shape
        )[valid]
        order = np.lexsort((
            source_indices,
            distances[source_indices],
            target_ids,
        ))
        sorted_ids = target_ids[order]
        first = np.empty(order.size, dtype=np.bool_)
        first[0] = True
        first[1:] = sorted_ids[1:] != sorted_ids[:-1]
        winner_entries = order[first]
        winner_indices = source_indices[winner_entries].astype(
            np.int32, copy=False
        )
        winner_ids = target_ids[winner_entries].astype(
            np.int32, copy=False
        )
        return winner_indices, winner_ids

    @staticmethod
    def sector_z_buffer_winners(distances, surface_ids):
        distances = np.asarray(distances)
        surface_ids = np.asarray(surface_ids, dtype=np.int32)
        point_indices = np.arange(distances.shape[0], dtype=np.int32)
        order = np.lexsort((point_indices, distances, surface_ids))
        sorted_ids = surface_ids[order]
        first = np.empty(order.size, dtype=np.bool_)
        first[0] = True
        first[1:] = sorted_ids[1:] != sorted_ids[:-1]
        winner_indices = order[first].astype(np.int32, copy=False)
        return winner_indices, surface_ids[winner_indices]

    @staticmethod
    def sector_z_buffer_winners_fast(distances, surface_ids):
        """Linear-time nearest winner selection for each atlas sector."""
        distances = np.asarray(distances)
        surface_ids = np.asarray(surface_ids, dtype=np.int32)
        if distances.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        minimum = np.full(
            int(np.max(surface_ids)) + 1,
            np.inf,
            dtype=distances.dtype,
        )
        np.minimum.at(minimum, surface_ids, distances)
        candidates = np.flatnonzero(
            distances <= minimum[surface_ids]
        ).astype(np.int32, copy=False)
        first = np.full(minimum.shape, distances.size, dtype=np.int32)
        np.minimum.at(first, surface_ids[candidates], candidates)
        winner_indices = first[first < distances.size]
        return winner_indices, surface_ids[winner_indices]

    def surfel_z_buffer_winners_fast(self, distances, surface_ids):
        """Linear-time nearest winner selection after surfel splatting."""
        distances = np.asarray(distances)
        surface_ids = np.asarray(surface_ids, dtype=np.int32)
        target_matrix = self.surface_surfel_splat_matrix_id[surface_ids]
        valid = target_matrix < self.num_surface_nodes
        if not np.any(valid):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        source_indices = np.broadcast_to(
            np.arange(distances.size, dtype=np.int32)[:, None],
            target_matrix.shape,
        )[valid]
        target_ids = target_matrix[valid]
        minimum = np.full(self.num_surface_nodes, np.inf, dtype=distances.dtype)
        np.minimum.at(minimum, target_ids, distances[source_indices])
        candidates = np.flatnonzero(
            distances[source_indices] <= minimum[target_ids]
        ).astype(np.int32, copy=False)
        first = np.full(self.num_surface_nodes, source_indices.size, dtype=np.int32)
        np.minimum.at(first, target_ids[candidates], candidates)
        winner_entries = first[first < source_indices.size]
        return source_indices[winner_entries], target_ids[winner_entries]

    def z_buffer(self, nearby_points, pose: LinkPose, buffer: LinkAtlasBuffer):
        buffer.reset()
        nearby_points = np.asarray(nearby_points, dtype=np.float32)
        if nearby_points.shape[0] == 0:
            return [], np.empty(0, dtype=np.int32)
        surface_ids, _azimuth_ids, _row_ids = self.surface_ids(
            nearby_points[:, 1:4], pose
        )
        winner_indices, winner_ids = self.sector_z_buffer_winners_fast(
            nearby_points[:, 0], surface_ids
        )
        if self.config.surfel_splat_steps:
            splat_indices, splat_ids = self.surfel_z_buffer_winners_fast(
                nearby_points[:, 0], surface_ids
            )
            splat_distance = np.full(
                self.num_surface_nodes, np.inf, dtype=np.float32
            )
            splat_distance[splat_ids] = nearby_points[splat_indices, 0]
            native_distance = nearby_points[winner_indices, 0]
            unoccluded = (
                native_distance
                <= splat_distance[winner_ids]
                + self.config.surfel_occlusion_gap
            )
            winner_indices = winner_indices[unoccluded]
            winner_ids = winner_ids[unoccluded]
        buffer.distance[winner_ids] = nearby_points[winner_indices, 0]
        buffer.point_index[winner_ids] = winner_indices
        buffer.occupied[winner_ids] = True
        if self.config.surfel_splat_steps == 0:
            first_occurrence = np.full(
                self.num_surface_nodes,
                nearby_points.shape[0],
                dtype=np.int32,
            )
            np.minimum.at(
                first_occurrence,
                surface_ids,
                np.arange(nearby_points.shape[0], dtype=np.int32),
            )
            tie_order = first_occurrence[winner_ids]
        else:
            tie_order = winner_indices
        winner_order = np.lexsort((
            winner_ids,
            tie_order,
            nearby_points[winner_indices, 0],
        ))
        winner_indices = winner_indices[winner_order]
        winner_ids = winner_ids[winner_order]
        rows = nearby_points[winner_indices]
        visible = [
            (
                float(rows[index, 0]),
                float(rows[index, 1]),
                float(rows[index, 2]),
                float(rows[index, 3]),
                int(self.surface_id_to_key[winner_ids[index]][0]),
                int(self.surface_id_to_key[winner_ids[index]][1]),
            )
            for index in range(winner_indices.size)
        ]
        return visible, winner_ids

    def find_local_min_seeds(self, visible_points):
        distance_by_id = np.full(
            self.num_surface_nodes + 1, np.inf, dtype=np.float64
        )
        point_by_id = [None] * self.num_surface_nodes
        occupied_ids = []
        for point in visible_points:
            surface_id = self.surface_key_to_id[(point[4], point[5])]
            distance_by_id[surface_id] = point[0]
            point_by_id[surface_id] = point
            occupied_ids.append(surface_id)
        occupied_ids = np.asarray(occupied_ids, dtype=np.int32)
        seed_mask = np.ones(occupied_ids.size, dtype=np.bool_)
        ray_counts = self.surface_direction_ray_count[occupied_ids]
        for ray_count in np.unique(ray_counts):
            candidate_indices = np.flatnonzero(ray_counts == ray_count)
            candidate_ids = occupied_ids[candidate_indices]
            ray_distances = distance_by_id[
                self.surface_direction_ray_matrix_id[
                    candidate_ids, :ray_count
                ]
            ]
            ray_occupied = np.isfinite(ray_distances)
            ray_has_hit = np.any(ray_occupied, axis=2)
            first_offsets = np.argmax(ray_occupied, axis=2)
            first_distances = np.take_along_axis(
                ray_distances, first_offsets[:, :, None], axis=2
            )[:, :, 0]
            first_distances[~ray_has_hit] = np.inf
            seed_mask[candidate_indices] = np.all(
                distance_by_id[candidate_ids, None]
                <= first_distances + self.config.local_min_epsilon,
                axis=1,
            )
        seeds = [
            point_by_id[int(surface_id)]
            for surface_id in occupied_ids[seed_mask]
        ]
        seeds.sort(key=lambda point: point[0])
        return seeds

    def iter_surface_first_hits(self, grid, start_key, max_steps):
        surface_id = self.surface_key_to_id[start_key]
        for direction, ray_ids in self.surface_direction_rays_id[surface_id]:
            for steps, neighbor_id in enumerate(
                ray_ids[:max_steps], start=1
            ):
                key = self.surface_id_to_key[int(neighbor_id)]
                if key in grid:
                    yield direction, steps, key, grid[key]
                    break

    def iter_unblocked_seed_neighbors(self, grid, key, seed_keys):
        emitted = set()
        for _branch, _steps, neighbor, _point in self.iter_surface_first_hits(
            grid, key, self.config.max_empty_steps
        ):
            if neighbor in seed_keys and neighbor not in emitted:
                emitted.add(neighbor)
                yield neighbor

    def cluster_unblocked_seeds(self, grid, seed_keys):
        graph = {key: set() for key in seed_keys}
        for key in seed_keys:
            for neighbor in self.iter_unblocked_seed_neighbors(grid, key, seed_keys):
                graph[key].add(neighbor)
                graph[neighbor].add(key)
        assignments = {}
        remaining = set(seed_keys)
        cluster_id = 0
        while remaining:
            start = min(remaining, key=lambda key: (key[1], key[0]))
            remaining.remove(start)
            stack = [start]
            assignments[start] = cluster_id
            while stack:
                key = stack.pop()
                for neighbor in graph[key] & remaining:
                    remaining.remove(neighbor)
                    assignments[neighbor] = cluster_id
                    stack.append(neighbor)
            cluster_id += 1
        return assignments

    def occupied_first_hit_edges(self, grid):
        occupied_ids = np.asarray(
            [self.surface_key_to_id[key] for key in grid],
            dtype=np.int32,
        )
        occupied_mask = np.zeros(
            self.num_surface_nodes + 1, dtype=np.bool_
        )
        occupied_mask[occupied_ids] = True
        ray_counts = self.surface_direction_ray_count[occupied_ids]
        source_blocks = []
        target_blocks = []
        for ray_count in np.unique(ray_counts):
            candidate_ids = occupied_ids[ray_counts == ray_count]
            ray_ids = self.surface_direction_ray_matrix_id[
                candidate_ids, :ray_count
            ]
            ray_occupied = occupied_mask[ray_ids]
            ray_has_hit = np.any(ray_occupied, axis=2)
            first_offsets = np.argmax(ray_occupied, axis=2)
            first_ids = np.take_along_axis(
                ray_ids, first_offsets[:, :, None], axis=2
            )[:, :, 0]
            source_ids = np.broadcast_to(
                candidate_ids[:, None], first_ids.shape
            )
            source_blocks.append(source_ids[ray_has_hit])
            target_blocks.append(first_ids[ray_has_hit])
        if not source_blocks:
            return occupied_ids, np.empty((0, 2), dtype=np.int32)
        sources = np.concatenate(source_blocks)
        targets = np.concatenate(target_blocks)
        edge_codes = (
            np.minimum(sources, targets) * self.num_surface_nodes
            + np.maximum(sources, targets)
        )
        edge_codes = np.unique(edge_codes)
        edges = np.column_stack((
            edge_codes // self.num_surface_nodes,
            edge_codes % self.num_surface_nodes,
        )).astype(np.int32, copy=False)
        return occupied_ids, edges

    def cluster_seed_band_basins(self, grid, seed_keys):
        if not seed_keys:
            return {}, {}, {}, {}
        occupied_ids, edges = self.occupied_first_hit_edges(grid)
        distance_by_id = np.full(
            self.num_surface_nodes, np.inf, dtype=np.float64
        )
        for key, point in grid.items():
            distance_by_id[self.surface_key_to_id[key]] = point[0]
        threshold = self.config.basin_persistence_threshold
        neighbors = [[] for _ in range(self.num_surface_nodes)]
        for surface_a, surface_b in edges:
            surface_a = int(surface_a)
            surface_b = int(surface_b)
            neighbors[surface_a].append(surface_b)
            neighbors[surface_b].append(surface_a)

        seed_ids = sorted(
            (self.surface_key_to_id[key] for key in seed_keys),
            key=lambda surface_id: (
                distance_by_id[surface_id],
                self.surface_id_to_key[surface_id][1],
                self.surface_id_to_key[surface_id][0],
            ),
        )
        tolerance = threshold + np.finfo(np.float64).eps
        surface_to_anchors = {}
        for anchor_index, seed_id in enumerate(seed_ids):
            anchor_distance = distance_by_id[seed_id]
            region = {seed_id}
            stack = [seed_id]
            while stack:
                surface_id = stack.pop()
                for neighbor_id in neighbors[surface_id]:
                    if neighbor_id in region:
                        continue
                    if (
                        abs(
                            distance_by_id[neighbor_id]
                            - anchor_distance
                        )
                        <= tolerance
                    ):
                        region.add(neighbor_id)
                        stack.append(neighbor_id)
            for surface_id in region:
                surface_to_anchors.setdefault(surface_id, []).append(
                    anchor_index
                )

        parent = np.arange(len(seed_ids), dtype=np.int32)

        def find(anchor_index):
            while parent[anchor_index] != anchor_index:
                parent[anchor_index] = parent[parent[anchor_index]]
                anchor_index = int(parent[anchor_index])
            return anchor_index

        def union(anchor_a, anchor_b):
            root_a = find(anchor_a)
            root_b = find(anchor_b)
            if root_a == root_b:
                return
            if root_a > root_b:
                root_a, root_b = root_b, root_a
            parent[root_b] = root_a

        for anchor_indices in surface_to_anchors.values():
            first = anchor_indices[0]
            for other in anchor_indices[1:]:
                union(first, other)

        roots = [find(index) for index in range(len(seed_ids))]
        unique_roots = sorted(
            set(roots),
            key=lambda root: (
                distance_by_id[seed_ids[root]],
                self.surface_id_to_key[seed_ids[root]][1],
                self.surface_id_to_key[seed_ids[root]][0],
            ),
        )
        root_to_basin = {
            root: basin_id for basin_id, root in enumerate(unique_roots)
        }
        anchor_basins = np.asarray(
            [root_to_basin[root] for root in roots], dtype=np.int32
        )
        basin_anchor_ids = {
            basin_id: min(
                (
                    seed_ids[index]
                    for index, candidate_basin in enumerate(anchor_basins)
                    if candidate_basin == basin_id
                ),
                key=lambda surface_id: (
                    distance_by_id[surface_id],
                    self.surface_id_to_key[surface_id][1],
                    self.surface_id_to_key[surface_id][0],
                ),
            )
            for basin_id in root_to_basin.values()
        }

        surface_basin = np.full(
            self.num_surface_nodes, -1, dtype=np.int32
        )
        for surface_id, anchor_indices in surface_to_anchors.items():
            candidate_basins = {
                int(anchor_basins[index]) for index in anchor_indices
            }
            surface_basin[surface_id] = min(
                candidate_basins,
                key=lambda basin_id: (
                    abs(
                        distance_by_id[surface_id]
                        - distance_by_id[basin_anchor_ids[basin_id]]
                    ),
                    basin_id,
                ),
            )

        assignments = {}
        seed_survivors = {}
        seed_persistence = {}
        for anchor_index, seed_id in enumerate(seed_ids):
            key = self.surface_id_to_key[seed_id]
            basin_id = int(anchor_basins[anchor_index])
            anchor_id = basin_anchor_ids[basin_id]
            anchor_key = self.surface_id_to_key[anchor_id]
            assignments[key] = basin_id
            seed_survivors[key] = anchor_key
            seed_persistence[key] = (
                math.inf
                if seed_id == anchor_id
                else float(
                    abs(
                        distance_by_id[seed_id]
                        - distance_by_id[anchor_id]
                    )
                )
            )
        surface_assignments = {
            self.surface_id_to_key[int(surface_id)]: int(
                surface_basin[int(surface_id)]
            )
            for surface_id in occupied_ids
            if surface_basin[int(surface_id)] >= 0
        }
        return (
            assignments,
            seed_persistence,
            seed_survivors,
            surface_assignments,
        )

    def process(
        self,
        nearby_points,
        pose: LinkPose,
        link_index,
        buffer: LinkAtlasBuffer,
        selection_strategy="nearest",
    ):
        timings = {}
        started = time.perf_counter()
        visible_points, occupied_ids = self.z_buffer(nearby_points, pose, buffer)
        timings["z_buffer"] = (time.perf_counter() - started) * 1000.0
        if not visible_points:
            selected_points, selected_keys = [], set()
            assignments, raw_seed_count, region_count = {}, 0, 0
            seed_persistence, seed_survivors = {}, {}
            surface_assignments = {}
        elif selection_strategy == "nearest":
            nearest = min(visible_points, key=lambda point: point[0])
            selected_points = [nearest]
            selected_keys = {(nearest[4], nearest[5])}
            assignments, raw_seed_count, region_count = {}, 1, 1
            seed_persistence, seed_survivors = {}, {}
            surface_assignments = {}
        else:
            started = time.perf_counter()
            selected_points = self.find_local_min_seeds(visible_points)
            timings["local_min"] = (time.perf_counter() - started) * 1000.0
            selected_keys = {(point[4], point[5]) for point in selected_points}
            grid = {(point[4], point[5]): point for point in visible_points}
            started = time.perf_counter()
            (
                assignments,
                seed_persistence,
                seed_survivors,
                surface_assignments,
            ) = self.cluster_seed_band_basins(grid, selected_keys)
            timings["basin"] = (time.perf_counter() - started) * 1000.0
            raw_seed_count = len(selected_points)
            region_count = len(set(assignments.values()))
        started = time.perf_counter()
        obstacle_points = np.asarray(
            [point[1:4] for point in visible_points], dtype=np.float64
        )
        closest_points = self.closest_surface_points(obstacle_points, pose)
        surface_points = {
            (point[4], point[5]): tuple(surface_point)
            for point, surface_point in zip(visible_points, closest_points)
        }
        timings["surface_points"] = (
            time.perf_counter() - started
        ) * 1000.0
        return LinkAtlasResult(
            link_index=link_index,
            raw_points=np.asarray(nearby_points, dtype=np.float32),
            visible_points=visible_points,
            selected_points=selected_points,
            selected_keys=selected_keys,
            cluster_assignments=assignments,
            surface_points=surface_points,
            raw_seed_count=raw_seed_count,
            region_count=region_count,
            occupied_surface_ids=np.sort(np.asarray(occupied_ids, dtype=np.int32)),
            timings_ms=timings,
            seed_persistence=seed_persistence,
            seed_survivors=seed_survivors,
            surface_basin_assignments=surface_assignments,
        )

    def surface_key_body_point(self, key):
        azimuth, row = key
        half = self.capsule.half_segment
        radius = self.capsule.radius
        if row == self.south_pole_row:
            return np.asarray((0.0, 0.0, -half - radius))
        if row == self.north_pole_row:
            return np.asarray((0.0, 0.0, half + radius))
        angle = (
            (azimuth + 0.5) / self.config.azimuth_sectors * 2.0 * math.pi
            - math.pi
        )
        if row < self.config.cap_rows:
            cap_angle = (row + 0.5) / self.config.cap_rows * (math.pi / 2.0)
            radial = radius * math.sin(cap_angle)
            z = -half - radius * math.cos(cap_angle)
        elif row >= self.config.cap_rows + self.config.cylinder_rows:
            band = self.north_pole_row - row
            cap_angle = (band + 0.5) / self.config.cap_rows * (math.pi / 2.0)
            radial = radius * math.sin(cap_angle)
            z = half + radius * math.cos(cap_angle)
        else:
            band = row - self.config.cap_rows
            radial = radius
            z = -half + (band + 0.5) / self.config.cylinder_rows * 2.0 * half
        return np.asarray((radial * math.cos(angle), radial * math.sin(angle), z))

    def iter_basin_edges(self, grid, selected_keys, assignments):
        emitted = set()
        for key in selected_keys:
            for neighbor in self.iter_unblocked_seed_neighbors(grid, key, selected_keys):
                if assignments.get(key) != assignments.get(neighbor):
                    continue
                edge = tuple(sorted((key, neighbor)))
                if edge in emitted:
                    continue
                emitted.add(edge)
                yield key, neighbor, assignments[key]
