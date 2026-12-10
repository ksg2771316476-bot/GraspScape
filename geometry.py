"""Geometry in metres, Z up. Surface points refer to the stationary finger."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from itertools import pairwise
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from grippers import GAP, PARTS, STANDARD, gripper_model

SKIN = 0.00015  # Depth allowed at the soft pad face in the initial pose.
CLEARANCE = 0.00015


class BVH:
    """Median-split AABB hierarchy shared by ray and box queries."""

    def __init__(self, triangles, ids=None, leaf_size=8):
        self.triangles = triangles
        if ids is None:
            ids = np.arange(len(triangles))
        pts = triangles[ids]
        self.low = pts.min(axis=(0, 1))
        self.high = pts.max(axis=(0, 1))
        self.left = self.right = None
        self.ids = ids
        if len(ids) > leaf_size:
            axis = (self.high - self.low).argmax()
            order = ids[np.argsort(pts[:, :, axis].mean(axis=1))]
            mid = len(order) // 2
            self.left = BVH(triangles, order[:mid], leaf_size)
            self.right = BVH(triangles, order[mid:], leaf_size)
            self.ids = None

    def ray(self, o, d):
        """Return nearest strictly positive Möller–Trumbore hit (distance, face)."""
        near, idx = np.inf, -1
        parallel = abs(d) < 1e-12
        inverse = np.divide(1.0, d, out=np.zeros(3), where=~parallel)
        nodes = [self]
        while nodes:
            n = nodes.pop()
            if np.any(parallel & ((o < n.low - 1e-10) | (o > n.high + 1e-10))):
                continue
            a, b = (n.low - o) * inverse, (n.high - o) * inverse
            t0 = np.max(np.minimum(a, b), where=~parallel, initial=-np.inf)
            t1 = np.min(np.maximum(a, b), where=~parallel, initial=np.inf)
            if t1 + 1e-10 < max(0.0, t0) or t0 > near:
                continue
            if n.ids is None:
                nodes.extend((n.left, n.right))
                continue
            tri = self.triangles[n.ids]
            e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            p = np.cross(d, e2)
            det = (e1 * p).sum(axis=1)
            inv = np.divide(1.0, det, out=np.zeros_like(det), where=abs(det) > 1e-14)
            s = o - tri[:, 0]
            u = (s * p).sum(axis=1) * inv
            q = np.cross(s, e1)
            v = (q @ d) * inv
            t = (e2 * q).sum(axis=1) * inv
            ok = (
                (abs(det) > 1e-14)
                & (u >= -1e-9)
                & (v >= -1e-9)
                & (u + v <= 1 + 1e-9)
                & (t > 1e-8)
            )
            ts = np.where(ok, t, np.inf)
            i = ts.argmin()
            if ts[i] < near:
                near, idx = float(ts[i]), int(n.ids[i])
        return near, idx

    def overlap_ids(self, low, high):
        nodes, groups = [self], []
        while nodes:
            n = nodes.pop()
            if (n.high < low).any() or (n.low > high).any():
                continue
            if n.ids is None:
                nodes.extend((n.left, n.right))
            else:
                groups.append(n.ids)
        return np.concatenate(groups) if groups else np.empty(0, dtype=int)


def triangles_touch_box(tri, half):
    # Separating axes of an AABB and a triangle, applied in box coordinates.
    keep = ((tri.min(axis=1) <= half) & (tri.max(axis=1) >= -half)).all(axis=1)
    tri = tri[keep]
    if not len(tri):
        return False
    edges = tri[:, [1, 2, 0]] - tri
    normals = np.cross(edges[:, 0], edges[:, 1])[:, None, :]
    axes = np.cross(edges[:, :, None, :], np.eye(3)[None, None, :, :]).reshape(-1, 9, 3)
    axes = np.concatenate((normals, axes), axis=1)
    proj = np.einsum("nvc,nac->nva", tri, axes)
    radii = np.abs(axes) @ half
    separated = (proj.min(axis=1) > radii + 1e-14) | (proj.max(axis=1) < -radii - 1e-14)
    return bool(np.any(~np.any(separated, axis=1)))


class ObjectModel:
    def __init__(self, name, mesh, convex_parts=None):
        self.name = name
        self.box = np.isclose(mesh.volume, np.prod(mesh.extents), rtol=1e-8, atol=0.0)
        self.mesh = mesh.copy()
        bounds = self.mesh.bounds
        offset = [-bounds[:, 0].mean(), -bounds[:, 1].mean(), -bounds[0, 2]]
        self.mesh.apply_translation(offset)
        self.parts = (
            [self.mesh]
            if convex_parts is None
            else [part.copy().apply_translation(offset) for part in convex_parts]
        )
        self.planes = [
            (p.face_normals, (p.face_normals * p.triangles[:, 0]).sum(axis=1))
            for p in self.parts
        ]
        self.com = self.mesh.center_mass.copy()
        self.tri = np.asarray(self.mesh.triangles)
        self.tree = BVH(self.tri, leaf_size=32)
        self.normals = np.asarray(self.mesh.face_normals)

    def box_hits(self, center, rotation, half):
        extent = abs(rotation) @ half
        ids = self.tree.overlap_ids(center - extent, center + extent)
        if len(ids) and triangles_touch_box((self.tri[ids] - center) @ rotation, half):
            return True
        # A box fully inside a convex solid need not cross its surface.
        if (center > self.tree.low).all() and (center < self.tree.high).all():
            return any(
                (normal @ center <= bound + 1e-12).all()
                for normal, bound in self.planes
            )
        return False


def loft(name, outline, levels, cuts=()):
    """Build an exterior shell and matching convex slabs from horizontal rings in mm.

    Each level specifies height, radial scale, and the x offset of its centre.
    Cut indices mark inward corners of the profile; the slabs meet without overlap.
    """
    rings = [
        np.column_stack((outline * radius + [offset, 0], np.full(len(outline), z)))
        * 0.001
        for z, radius, offset in levels
    ]
    n = len(outline)
    ids = np.arange(n)
    nxt = np.roll(ids, -1)
    faces = []
    for row in range(len(rings) - 1):
        low = row * n
        high = low + n
        faces.extend(
            [
                np.column_stack((low + ids, low + nxt, high + nxt)),
                np.column_stack((low + ids, high + nxt, high + ids)),
            ]
        )
    ends = np.arange(1, n - 1)
    cap = np.column_stack((np.zeros(len(ends), dtype=int), ends, ends + 1))
    faces.extend([cap[:, ::-1], cap + (len(rings) - 1) * n])
    mesh = trimesh.Trimesh(
        vertices=np.vstack(rings), faces=np.vstack(faces), process=True
    )
    splits = [0, *cuts, len(rings) - 1]
    parts = (
        [
            trimesh.convex.convex_hull(np.vstack(rings[start : end + 1]))
            for start, end in pairwise(splits)
            if levels[end][0] > levels[start][0]
        ]
        if cuts
        else None
    )
    return ObjectModel(name, mesh, parts)


def demos():
    box = trimesh.creation.box(extents=[0.052, 0.036, 0.045])
    bottom = [
        [x * 0.032, y * 0.023, 0] for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    top = [
        [x * 0.019 + 0.006, y * 0.023, 0.051]
        for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    taper = trimesh.convex.convex_hull(np.array(bottom + top))
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    # A spool with two wide flanges and a real, recessed waist.
    spool = loft(
        "Thread spool",
        circle,
        [
            (0, 25, 0),
            (1.5, 27, 0),
            (8, 27, 0),
            (9.5, 25, 0),
            (9.5, 15, 0),
            (36, 15, 0),
            (36, 25, 0),
            (37.5, 27, 0),
            (44, 27, 0),
            (45.5, 25, 0),
        ],
        cuts=(3, 4, 5, 6),
    )
    # A chamfered bottle body, sloping shoulders and a narrower offset neck.
    outline = np.array(
        [
            [1, 0.52],
            [0.74, 0.75],
            [-0.74, 0.75],
            [-1, 0.52],
            [-1, -0.52],
            [-0.74, -0.75],
            [0.74, -0.75],
            [1, -0.52],
        ]
    )
    bottle = loft(
        "Shouldered bottle",
        outline,
        [(0, 22, 0), (2, 25, 0), (32, 25, 0), (43, 10, 3), (57, 10, 3), (58, 9, 3)],
        cuts=(3,),
    )
    # Asymmetric, elliptical stone with a flat base and changing surface normals.
    stone = loft(
        "River stone",
        circle * [1.0, 0.70],
        [
            (0, 15, -2),
            (3, 24, -1.5),
            (8, 29, -1),
            (14, 31, 0),
            (20, 31, 1),
            (26, 29, 2),
            (31, 25, 2.7),
            (35, 17, 3.2),
            (37, 8, 3.5),
        ],
    )
    objects = [
        ObjectModel("Block", box),
        ObjectModel("Tapered block", taper),
        bottle,
        spool,
        stone,
    ]
    return {obj.name: obj for obj in objects}


def import_object(name, content, unit):
    ext = Path(name).suffix.lower()
    if ext not in {".stl", ".obj"} or len(content) > 10_000_000:
        raise ValueError("Choose an STL or OBJ under 10 MB.")
    mesh = trimesh.load_mesh(
        BytesIO(content),
        file_type=ext[1:],
        process=True,
        skip_materials=True,
        allow_remote=False,
    )
    mesh.remove_unreferenced_vertices()
    if not 4 <= len(mesh.faces) <= 20000 or not np.isfinite(mesh.vertices).all():
        raise ValueError("Use a finite mesh with 4–20,000 triangles.")
    mesh.apply_scale({"mm": 0.001, "cm": 0.01, "m": 1.0}[unit])
    if mesh.extents.min() < 0.001 or mesh.extents.max() > 0.30:
        raise ValueError("Check the unit. Supported dimensions are 1–300 mm.")
    mesh.fix_normals()
    if not mesh.is_volume or mesh.body_count != 1 or not mesh.is_convex:
        raise ValueError("Import a single closed convex solid with consistent faces.")
    return ObjectModel(Path(name).name, mesh)


class Surface:
    """Farthest-point samples in joint position and normal coordinates."""

    def __init__(self, obj, count):
        mesh = obj.mesh.copy()
        count = max(count, len(mesh.faces))
        while len(mesh.faces) < count * 8:
            mesh = mesh.subdivide()
        self.mesh = mesh
        centers, normals = mesh.triangles_center, mesh.face_normals
        scale = max(obj.mesh.extents)
        features = np.column_stack((centers / scale, normals * 0.6))
        # Uniform subdivision keeps descendants of each original triangle contiguous.
        # Seed its central descendant, including tiny facets, recesses and the underside.
        descendants = len(centers) // len(obj.mesh.faces)
        groups = centers.reshape(len(obj.mesh.faces), descendants, 3)
        local = np.linalg.norm(
            groups - obj.mesh.triangles_center[:, None, :], axis=2
        ).argmin(axis=1)
        ids = (np.arange(len(groups)) * descendants + local).tolist()
        tree = cKDTree(features)
        dist = cKDTree(features[ids]).query(features)[0] ** 2
        for _ in range(len(ids), count):
            new = int(dist.argmax())
            radius = np.sqrt(dist[new])
            ids.append(new)
            near = tree.query_ball_point(features[new], np.nextafter(radius, np.inf))
            dist[near] = np.minimum(
                dist[near], np.sum((features[near] - features[new]) ** 2, axis=1)
            )
        self.points, self.normals = centers[ids], normals[ids]
        self.sample_faces = np.asarray(ids)


@lru_cache(maxsize=8192)
def orientation(yaw, elevation, roll, twist):
    rotation = Rotation.from_euler("ZYX", [yaw, -elevation, roll], degrees=True)
    if twist:
        rotation = rotation * Rotation.from_euler("z", twist, degrees=True)
    return rotation.as_matrix()


@dataclass
class Pose:
    point: np.ndarray
    yaw: float
    elevation: float = 0.0
    roll: float = 0.0
    twist: float = 0.0
    pad_offset: tuple = (0.0, 0.0)
    gripper: str = STANDARD

    @property
    def rotation(self):
        return orientation(self.yaw, self.elevation, self.roll, self.twist)

    @property
    def origin(self):
        origin = self.point - self.rotation[:, 0] * CLEARANCE
        if any(self.pad_offset):
            origin = origin + self.rotation[:, 1:] @ self.pad_offset
        return origin


def initial_check(obj, pose):
    gripper = gripper_model(pose.gripper)
    gap = gripper.gap
    rot, origin = pose.rotation, pose.origin
    if any(pose.pad_offset):
        # Both contacts can be anywhere across the pad faces. A closed
        # trajectory is decided by the solver, including the usable opening.
        contacts = None
    else:
        d = rot[:, 0]
        # Cast from beyond both pads to measure the entry and exit in the actual gap.
        # The commanded pose is never snapped back to those hits.
        reach = max(obj.mesh.extents) * 2 + gap
        start = pose.point - reach * d
        enter, idx = obj.tree.ray(start, d)
        if idx < 0:
            return "Ray misses object", None
        entry = start + enter * d
        opposite = pose.point + reach * d
        back, idx = obj.tree.ray(opposite, -d)
        if idx < 0:
            return "No opposite contact", None
        far = opposite - back * d
        length = (far - entry) @ d
        if length <= 1e-8:
            return "No opposite contact", None
        span = float((far - origin) @ d)
        if span > gap + SKIN or length > gap:
            return "Opening too narrow", None
        if span < 0 or (entry - origin) @ d > gap:
            return "Outside jaw opening", None
        contacts = np.array([entry, far])
    for name, (offset, size) in gripper.parts.items():
        local, half = np.array(offset), np.array(size)
        if name.startswith("pad"):
            sign = 1 if name == "pad_r" else -1
            half[0] -= SKIN / 2
            local[0] += sign * SKIN / 2
        center = origin + rot @ local
        if center[2] - abs(rot[2]) @ half < -1e-7:
            return "Finger hits table", contacts
        if obj.box_hits(center, rot, half):
            return "Open gripper hits object", contacts
    return None, contacts
