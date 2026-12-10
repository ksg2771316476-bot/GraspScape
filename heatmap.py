"""Interpolate full-surface difficulty while preserving measured sites and sharp creases."""

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from geometry import BVH

PALETTE = np.array(
    [[32, 169, 139], [126, 201, 126], [239, 205, 96], [241, 145, 75], [210, 77, 72]]
)
NO_GRASP = tuple(PALETTE[-1])
UNSAMPLED = (198, 205, 210)


def _groups(labels):
    """Group face or site indices in a single sort, including isolated facets."""
    order = np.argsort(labels, kind="stable")
    return {
        labels[part[0]]: part
        for part in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)
        if len(part)
    }


def _colors(values):
    measured = np.isfinite(values)
    score = np.clip(np.where(measured, values, 0.0), 0.0, 1.0) * (len(PALETTE) - 1)
    i = np.minimum(score.astype(int), len(PALETTE) - 2)
    rgb = PALETTE[i] + (score - i)[:, None] * (PALETTE[i + 1] - PALETTE[i])
    # glTF vertex colors are linear. The palette and its on-screen legend are sRGB.
    rgb[~measured] = NO_GRASP
    srgb = rgb / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return np.rint(255 * linear).astype(np.uint8)


class Heatmap:
    def __init__(self, result):
        surface = result.surface
        mesh = surface.mesh
        self.scale = max(mesh.extents)
        scores = np.array(
            [result.score(i) for i in range(len(surface.points))], dtype=float
        )
        adj = mesh.face_adjacency
        joins = mesh.face_adjacency_angles < np.deg2rad(25)
        regions = trimesh.graph.connected_component_labels(
            adj[joins], node_count=len(mesh.faces)
        )
        sites_by_region = _groups(regions[surface.sample_faces])
        positions, normals = surface.points, surface.normals
        site_features = np.column_stack((positions / self.scale, normals * 0.6))
        self.pick_groups = {}
        chart_vertices, chart_faces, colors, components = [], [], [], []
        vertex_offset = 0
        for region, face_ids in _groups(regions).items():
            sites = sites_by_region[region]
            # Measured centroids become actual rendering vertices so the sampled
            # value survives interpolation, including small isolated success islands.
            original = mesh.faces[face_ids]
            v_ids, local = np.unique(original, return_inverse=True)
            vertices = mesh.vertices[v_ids]
            faces = local.reshape(-1, 3)
            local_faces = np.searchsorted(face_ids, surface.sample_faces[sites])
            fan = faces[local_faces]
            centers = np.arange(len(sites)) + len(vertices)
            vertices = np.vstack([vertices, positions[sites]])
            faces = np.vstack(
                [np.delete(faces, local_faces, axis=0)]
                + [
                    np.column_stack((fan[:, i], fan[:, (i + 1) % 3], centers))
                    for i in range(3)
                ]
            )
            # Give even a quick, low-sample analysis enough display vertices.
            while len(faces) < len(face_ids) * min(8192 / len(mesh.faces), 16):
                vertices, faces = trimesh.remesh.subdivide(vertices, faces)
            # Each chart has separate normals and vertices at its edges.
            patch = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            vn = np.asarray(patch.vertex_normals).copy()
            vn[centers] = normals[sites]
            query = np.column_stack((vertices / self.scale, vn * 0.6))
            tree = cKDTree(site_features[sites])
            k = min(9, len(sites))
            dist, index = tree.query(query, k=np.arange(1, k + 1))
            ids = sites[index]
            aligned = np.einsum("ij,ikj->ik", vn, normals[ids]) > np.cos(np.deg2rad(50))
            taper = np.maximum(0.0, 1.0 - dist / np.maximum(dist[:, -1:] * 1.05, 1e-12))
            weights = aligned * taper**2 / np.maximum(dist, 1e-10) ** 2
            weights[weights.sum(axis=1) == 0, 0] = 1.0
            # Use the nearest contributing site for the feasibility class.
            # Interpolate numeric tolerance only among feasible neighbors.
            nearby = scores[ids]
            feasible = np.isfinite(nearby)
            nearest = np.argmax(weights > 0, axis=1)
            scored = feasible[np.arange(len(ids)), nearest]
            weights *= feasible
            values = np.full(len(ids), np.nan)
            numerator = (weights * np.nan_to_num(nearby)).sum(axis=1)
            np.divide(numerator, weights.sum(axis=1), out=values, where=scored)
            values[centers] = scores[sites]
            self.pick_groups[region] = (sites, tree)
            chart_vertices.append(vertices)
            chart_faces.append(faces + vertex_offset)
            vertex_offset += len(vertices)
            colors.append(_colors(values))
            components.append(np.full(len(faces), region, np.int32))
        self.mesh = trimesh.Trimesh(
            vertices=np.concatenate(chart_vertices),
            faces=np.concatenate(chart_faces),
            vertex_colors=np.concatenate(colors),
            process=False,
        )
        self.mesh.visual.material = trimesh.visual.material.PBRMaterial(
            metallicFactor=0.0, roughnessFactor=1.0
        )
        self.tree = BVH(np.asarray(self.mesh.triangles))
        self.regions = np.concatenate(components)

    def pick(self, origin, direction):
        """Return the nearest measured site on the same surface chart."""
        t, face = self.tree.ray(origin, direction)
        if face < 0:
            return None
        sites, tree = self.pick_groups[self.regions[face]]
        normal = self.mesh.face_normals[face]
        feature = np.r_[(origin + t * direction) / self.scale, normal * 0.6]
        _, local = tree.query(feature)
        return int(sites[local])
