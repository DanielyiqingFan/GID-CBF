import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .capsule_atlas import (
    CapsuleSurfaceAtlas,
    LinkAtlasBuffer,
    LinkAtlasResult,
)
from .robot_model import LinkPose


@dataclass(frozen=True)
class SurfaceFieldConfig:
    neighbor_count: int = 12
    planarity_ratio: float = 0.08
    minimum_tangent_ratio: float = 0.02
    support_scale: float = 1.25
    connectivity_scale: float = 1.75


class CapsuleSurfaceFieldAtlas(CapsuleSurfaceAtlas):
    """Dense capsule-surface distance field reconstructed from local points."""

    def __init__(self, *args, field_config=SurfaceFieldConfig(), **kwargs):
        super().__init__(*args, **kwargs)
        if field_config.neighbor_count < 3:
            raise ValueError("neighbor_count must be at least 3")
        if field_config.support_scale <= 0.0:
            raise ValueError("support_scale must be positive")
        if field_config.connectivity_scale <= 1.0:
            raise ValueError("connectivity_scale must exceed one")
        self.field_config = field_config
        self.surface_body_nodes = np.vstack([
            self.surface_key_body_point(key) for key in self.surface_keys
        ])
        mesh_edges = []
        for key, neighbors in self.surface_adjacency.items():
            surface_id = self.surface_key_to_id[key]
            for neighbor in neighbors:
                neighbor_id = self.surface_key_to_id[neighbor]
                if surface_id < neighbor_id:
                    mesh_edges.append((surface_id, neighbor_id))
        self.surface_mesh_edges = np.asarray(mesh_edges, dtype=np.int32)
        edge_rows = np.concatenate((
            self.surface_mesh_edges[:, 0], self.surface_mesh_edges[:, 1]
        ))
        edge_columns = np.concatenate((
            self.surface_mesh_edges[:, 1], self.surface_mesh_edges[:, 0]
        ))
        self.surface_mesh_adjacency = csr_matrix(
            (
                np.ones(edge_rows.size, dtype=np.int8),
                (edge_rows, edge_columns),
            ),
            shape=(self.num_surface_nodes, self.num_surface_nodes),
        )

    def occupied_first_hit_edges(self, grid):
        """Use direct capsule-mesh edges for the dense field topology."""
        occupied_ids = np.fromiter(
            (self.surface_key_to_id[key] for key in grid),
            dtype=np.int32,
            count=len(grid),
        )
        if occupied_ids.size == 0:
            return occupied_ids, np.empty((0, 2), dtype=np.int32)
        occupied = np.zeros(self.num_surface_nodes, dtype=np.bool_)
        occupied[occupied_ids] = True
        edge_mask = np.all(occupied[self.surface_mesh_edges], axis=1)
        return occupied_ids, self.surface_mesh_edges[edge_mask]

    def cluster_seed_band_basins(self, grid, seed_keys):
        """Vectorized plateau propagation over the dense capsule mesh."""
        if not seed_keys:
            return {}, {}, {}, {}
        distance_by_id = np.full(
            self.num_surface_nodes, np.inf, dtype=np.float64
        )
        for key, point in grid.items():
            distance_by_id[self.surface_key_to_id[key]] = point[0]
        seed_ids = np.asarray(sorted(
            (self.surface_key_to_id[key] for key in seed_keys),
            key=lambda surface_id: (
                distance_by_id[surface_id],
                self.surface_id_to_key[surface_id][1],
                self.surface_id_to_key[surface_id][0],
            ),
        ), dtype=np.int32)
        seed_distances = distance_by_id[seed_ids]
        tolerance = (
            self.config.basin_persistence_threshold
            + np.finfo(np.float64).eps
        )
        eligible = (
            np.abs(distance_by_id[None, :] - seed_distances[:, None])
            <= tolerance
        )
        frontier = np.zeros(
            (seed_ids.size, self.num_surface_nodes), dtype=np.int8
        )
        frontier[np.arange(seed_ids.size), seed_ids] = 1
        visited = frontier.astype(np.bool_)
        while np.any(frontier):
            reached = (
                self.surface_mesh_adjacency @ frontier.T
            ).T.astype(bool, copy=False)
            frontier = (reached & eligible & ~visited).astype(np.int8)
            visited |= frontier.astype(bool)

        seed_overlap = (visited.astype(np.int16) @ visited.T) > 0
        _count, raw_labels = connected_components(
            csr_matrix(seed_overlap), directed=False, return_labels=True
        )
        raw_groups = {}
        for seed_index, raw_label in enumerate(raw_labels):
            raw_groups.setdefault(int(raw_label), []).append(seed_index)
        ordered_groups = sorted(
            raw_groups.values(),
            key=lambda indices: (
                min(seed_distances[index] for index in indices),
                min(
                    self.surface_id_to_key[seed_ids[index]][1]
                    for index in indices
                ),
                min(
                    self.surface_id_to_key[seed_ids[index]][0]
                    for index in indices
                ),
            ),
        )
        seed_to_basin = np.empty(seed_ids.size, dtype=np.int32)
        basin_anchor_ids = {}
        basin_masks = []
        for basin_id, indices in enumerate(ordered_groups):
            seed_to_basin[indices] = basin_id
            anchor_index = min(
                indices,
                key=lambda index: (
                    seed_distances[index],
                    self.surface_id_to_key[seed_ids[index]][1],
                    self.surface_id_to_key[seed_ids[index]][0],
                ),
            )
            basin_anchor_ids[basin_id] = int(seed_ids[anchor_index])
            basin_masks.append(np.any(visited[indices], axis=0))

        assignments = {}
        seed_persistence = {}
        seed_survivors = {}
        for seed_index, surface_id in enumerate(seed_ids):
            basin_id = int(seed_to_basin[seed_index])
            key = self.surface_id_to_key[int(surface_id)]
            anchor_id = basin_anchor_ids[basin_id]
            assignments[key] = basin_id
            seed_survivors[key] = self.surface_id_to_key[anchor_id]
            seed_persistence[key] = (
                np.inf
                if surface_id == anchor_id
                else float(abs(
                    distance_by_id[surface_id] - distance_by_id[anchor_id]
                ))
            )
        surface_assignments = {}
        for basin_id, mask in enumerate(basin_masks):
            for surface_id in np.flatnonzero(mask):
                surface_assignments[
                    self.surface_id_to_key[int(surface_id)]
                ] = basin_id
        return (
            assignments,
            seed_persistence,
            seed_survivors,
            surface_assignments,
        )

    def evaluate_surface_field(self, nearby_points, pose: LinkPose):
        nearby_points = np.asarray(nearby_points, dtype=np.float64)
        if nearby_points.shape[0] == 0:
            empty = np.empty((0, 3), dtype=np.float64)
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
                empty,
                empty,
                empty,
            )

        # A broad-phase spatial query may return the same scene point more
        # than once.  Duplicates carry no surface information and would make
        # the nearest-neighbor spacing spuriously zero.
        candidates = np.unique(nearby_points[:, 1:4], axis=0)
        nodes = self.body_points_to_world(self.surface_body_nodes, pose)
        tree = cKDTree(candidates)
        if candidates.shape[0] > 1:
            # The closest neighbor can follow only one sampling direction
            # (for example the dense angular rows of the U wall).  The
            # fourth neighbor captures the local two-dimensional sampling
            # scale, so vertical neighbors of that same wall stay connected.
            spacing_rank = min(4, candidates.shape[0])
            point_spacing = float(np.median(
                tree.query(candidates, k=spacing_rank)[0][:, -1]
            ))
        else:
            point_spacing = np.inf
        neighbor_count = min(
            self.field_config.neighbor_count, candidates.shape[0]
        )
        nearest_distances, nearest_indices = tree.query(
            nodes, k=neighbor_count
        )
        if neighbor_count == 1:
            nearest_distances = nearest_distances[:, None]
            nearest_indices = nearest_indices[:, None]
        neighborhoods = candidates[nearest_indices]

        # kNN is only a fast candidate lookup.  A U-shaped opening can put
        # two disconnected wall lips in one kNN set, so retain only the
        # connected component containing the actual nearest point.
        pairwise_offsets = (
            neighborhoods[:, :, None, :] - neighborhoods[:, None, :, :]
        )
        pairwise_distance_squared = np.sum(
            pairwise_offsets * pairwise_offsets, axis=3
        )
        connectivity_radius = (
            point_spacing * self.field_config.connectivity_scale
        )
        connected = pairwise_distance_squared <= connectivity_radius ** 2
        reachable = np.zeros(
            (nodes.shape[0], neighbor_count), dtype=np.bool_
        )
        reachable[:, 0] = True
        for _ in range(neighbor_count - 1):
            expanded = np.any(
                connected & reachable[:, None, :], axis=2
            )
            if np.array_equal(expanded, reachable):
                break
            reachable = expanded
        component_count = np.count_nonzero(reachable, axis=1)
        component_weights = reachable[:, :, None]
        centroids = np.sum(
            neighborhoods * component_weights, axis=1
        ) / np.maximum(component_count[:, None], 1)
        centered = neighborhoods - centroids[:, None, :]
        centered[~reachable] = 0.0
        covariance = np.einsum(
            "mki,mkj->mij", centered, centered
        ) / np.maximum(component_count[:, None, None], 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        normals = eigenvectors[:, :, 0]
        node_offsets = nodes - centroids
        signed_distances = np.einsum("mi,mi->m", node_offsets, normals)
        flip = signed_distances < 0.0
        normals[flip] *= -1.0
        signed_distances = np.abs(signed_distances)

        neighbor_normal_offsets = np.einsum(
            "mki,mi->mk", centered, normals
        )
        neighbor_tangent = (
            centered
            - neighbor_normal_offsets[:, :, None] * normals[:, None, :]
        )
        tangent_squared = np.sum(
            neighbor_tangent * neighbor_tangent, axis=2
        )
        support_radii = (
            np.sqrt(np.max(tangent_squared * reachable, axis=1))
            * self.field_config.support_scale
        )
        plane_projections = (
            nodes - signed_distances[:, None] * normals
        )
        projection_tangent = plane_projections - centroids
        projection_tangent -= (
            np.einsum("mi,mi->m", projection_tangent, normals)[:, None]
            * normals
        )
        tangent_lengths = np.sqrt(np.sum(
            projection_tangent * projection_tangent, axis=1
        ))
        outside_lengths = np.maximum(
            tangent_lengths - support_radii, 0.0
        )
        plane_distances = np.hypot(
            signed_distances, outside_lengths
        )
        tangent_scale = np.minimum(
            1.0,
            support_radii / np.maximum(tangent_lengths, 1e-12),
        )
        plane_obstacles = (
            centroids + projection_tangent * tangent_scale[:, None]
        )

        planarity = eigenvalues[:, 0] / np.maximum(
            eigenvalues[:, 1], 1e-12
        )
        tangent_ratio = eigenvalues[:, 1] / np.maximum(
            eigenvalues[:, 2], 1e-12
        )
        use_plane = (
            (component_count >= 3)
            & (planarity <= self.field_config.planarity_ratio)
            & (
                tangent_ratio
                >= self.field_config.minimum_tangent_ratio
            )
            & (tangent_lengths <= support_radii)
        )
        # Empty / unsupported atlas cells stay infinite.  In particular, do
        # not let a point-distance fallback bridge an opening between two
        # disconnected local surfaces.
        distances = np.full(nodes.shape[0], np.inf, dtype=np.float64)
        obstacles = np.zeros_like(nodes)
        distances[use_plane] = plane_distances[use_plane]
        obstacles[use_plane] = plane_obstacles[use_plane]

        valid = (
            np.isfinite(distances)
            & (distances <= self.capsule.query_range)
            & (distances > 1e-9)
        )
        surface_ids = np.flatnonzero(valid).astype(np.int32)
        return (
            surface_ids,
            distances[valid],
            obstacles[valid],
            normals[valid],
            nodes[valid],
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
        (
            occupied_ids,
            distances,
            obstacle_points,
            gradients,
            surface_nodes,
        ) = self.evaluate_surface_field(nearby_points, pose)
        timings["z_buffer"] = (
            time.perf_counter() - started
        ) * 1000.0

        visible_points = []
        gradient_by_key = {}
        node_by_key = {}
        obstacle_by_key = {}
        for index, surface_id in enumerate(occupied_ids):
            key = self.surface_id_to_key[int(surface_id)]
            obstacle = obstacle_points[index]
            visible_points.append((
                float(distances[index]),
                float(obstacle[0]),
                float(obstacle[1]),
                float(obstacle[2]),
                int(key[0]),
                int(key[1]),
            ))
            gradient_by_key[key] = gradients[index]
            node_by_key[key] = surface_nodes[index]
            obstacle_by_key[key] = obstacle

        surface_assignments = {}
        seed_persistence = {}
        seed_survivors = {}
        if not visible_points:
            selected_points = []
            selected_keys = set()
            assignments = {}
            raw_seed_count = 0
            region_count = 0
        elif selection_strategy == "nearest":
            nearest = min(visible_points, key=lambda point: point[0])
            selected_points = [nearest]
            selected_keys = {(nearest[4], nearest[5])}
            assignments = {}
            raw_seed_count = 1
            region_count = 1
        elif selection_strategy == "all_cells":
            # Full-field baseline: each finite atlas cell becomes its own
            # CBF constraint.  Empty (+inf) cells never enter visible_points.
            selected_points = visible_points
            selected_keys = {
                (point[4], point[5]) for point in visible_points
            }
            assignments = {}
            raw_seed_count = len(selected_points)
            region_count = len(selected_points)
        else:
            started = time.perf_counter()
            selected_points = self.find_local_min_seeds(visible_points)
            timings["local_min"] = (
                time.perf_counter() - started
            ) * 1000.0
            selected_keys = {
                (point[4], point[5]) for point in selected_points
            }
            grid = {
                (point[4], point[5]): point
                for point in visible_points
            }
            started = time.perf_counter()
            (
                assignments,
                seed_persistence,
                seed_survivors,
                surface_assignments,
            ) = self.cluster_seed_band_basins(grid, selected_keys)
            timings["basin"] = (
                time.perf_counter() - started
            ) * 1000.0
            raw_seed_count = len(selected_points)
            region_count = len(set(assignments.values()))

        result = LinkAtlasResult(
            link_index=link_index,
            raw_points=np.asarray(nearby_points, dtype=np.float32),
            visible_points=visible_points,
            selected_points=selected_points,
            selected_keys=selected_keys,
            cluster_assignments=assignments,
            surface_points={
                key: tuple(node) for key, node in node_by_key.items()
            },
            raw_seed_count=raw_seed_count,
            region_count=region_count,
            occupied_surface_ids=occupied_ids,
            timings_ms=timings,
            seed_persistence=seed_persistence,
            seed_survivors=seed_survivors,
            surface_basin_assignments=surface_assignments,
        )
        result.surface_gradients = gradient_by_key
        result.surface_nodes = node_by_key
        result.surface_obstacles = obstacle_by_key
        return result
