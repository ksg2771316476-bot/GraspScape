"""Meter-scale, locally textured interior sets. Fixed furniture is batched by material."""

from collections import defaultdict
from functools import lru_cache

import numpy as np
from PIL import Image
import trimesh

from room_objects import ASSETS

FLOOR = -0.717
MATERIALS = {
    "plaster": ("#e8e1ce", 0.95),
    "ivory": ("#e9debf", 0.74),
    "chalk": ("#f2ead8", 0.7),
    "putty": ("#b5a796", 0.8),
    "walnut": ("#684530", 0.65),
    "edge": ("#ac865b", 0.58),
    "pine": ("#224d45", 0.62),
    "sage": ("#688775", 0.71),
    "linen": ("#ede0c8", 0.96),
    "blanket": ("#32666b", 0.98),
    "rust": ("#b66846", 0.94),
    "thread": ("#b0b1a0", 0.89),
    "charcoal": ("#263436", 0.40),
    "glass": ("#223738", 0.20),
    "steel": ("#a6a6a0", 0.28),
    "brass": ("#b2975a", 0.33),
    "leaf": ("#54774f", 0.76),
    "leaf2": ("#819264", 0.77),
    "terra": ("#b96947", 0.65),
    "clay": ("#d0a47c", 0.71),
    "tile": ("#e3dfc9", 0.3),
    "tile2": ("#d7dac7", 0.3),
    "tile3": ("#d4d1be", 0.31),
    "grout": ("#b9b6a4", 0.92),
    "ink": ("#39484a", 0.6),
    "indigo": ("#506874", 0.85),
    "berry": ("#aa5f4a", 0.8),
    "oak": ("#ffffff", 0.66),
    "parquet": ("#ffffff", 0.72),
    "limestone": ("#ffffff", 0.52),
    "quilt": ("#ffffff", 0.95),
    "gingham": ("#ffffff", 0.95),
    "window": ("#ffffff", 1.0),
    "print": ("#ffffff", 0.97),
}
TILES = {"oak": 0.75, "parquet": 1.45, "limestone": 1.3, "gingham": 0.25, "quilt": 0.44}
PHOTOS = {"window", "print"}


@lru_cache(None)
def material(key):
    color, rough = MATERIALS[key]
    srgb = np.array(list(bytes.fromhex(color[1:]))) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    factor = list(np.rint(linear * 255).astype(int)) + [255]
    image = Image.open(ASSETS / (key + ".jpg")).copy() if key in TILES or key in PHOTOS else None
    if image is not None:
        image.format = "JPEG"
    return trimesh.visual.material.PBRMaterial(
        name=key,
        baseColorFactor=factor,
        baseColorTexture=image,
        metallicFactor=0.42 if key in ("brass", "steel") else 0.0,
        roughnessFactor=rough,
        doubleSided=key in PHOTOS,
    )


def rounded_box(size, r):
    w, d, h = size
    r = min(r, w * 0.45, d * 0.45, h * 0.45)
    if r <= 0.0005:
        return trimesh.creation.box(extents=size)
    verts = []
    faces = []
    for z, extra in ((-h / 2, r * 0.55), (-h / 2 + r * 0.55, 0), (h / 2 - r * 0.55, 0), (h / 2, r * 0.55)):
        for cx, cy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            for t in np.deg2rad(np.linspace(start, start + 90, 5)):
                verts.append(
                    [
                        cx * (w / 2 - r) + (r - extra) * np.cos(t),
                        cy * (d / 2 - r) + (r - extra) * np.sin(t),
                        z,
                    ]
                )
    n = len(verts) // 4
    for row in range(3):
        for i in range(n):
            j = (i + 1) % n
            a = row * n
            faces.extend(((a + i, a + j, a + n + j), (a + i, a + n + j, a + n + i)))
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (3 * n, 3 * n + i, 3 * n + i + 1)))
    return trimesh.Trimesh(verts, faces, process=False)


class SetBuilder:
    def __init__(self):
        self.groups = defaultdict(list)

    def add(self, mesh, key, at=(0, 0, 0), rotate=None, uv=None, smooth=False):
        if rotate is not None:
            mesh.apply_transform(trimesh.transformations.euler_matrix(*np.deg2rad(rotate)))
        mesh.apply_translation(at)
        tri = mesh.triangles
        normals = (
            mesh.vertex_normals[mesh.faces] if smooth else np.repeat(mesh.face_normals[:, None, :], 3, axis=1)
        )
        if uv is None and key in TILES:
            uv = np.empty((*tri.shape[:2], 2))
            axes = np.abs(mesh.face_normals).argmax(axis=1)
            for axis, proj in enumerate(((1, 2), (0, 2), (0, 1))):
                ids = axes == axis
                uv[ids] = tri[ids][:, :, list(proj)] / TILES[key]
        self.groups[key].append(
            (tri.reshape(-1, 3), normals.reshape(-1, 3), None if uv is None else uv.reshape(-1, 2))
        )

    def box(self, at, size, key, r=0, rotate=None):
        self.add(rounded_box(size, r), key, at, rotate)

    def post(self, a, b, r, key):
        self.add(trimesh.creation.cylinder(radius=r, segment=[a, b], sections=16), key, smooth=True)

    def lathe(self, at, profile, key, rotate=None):
        # profile entries are radius and height from the object's base
        mesh = trimesh.creation.revolve(np.array(profile), sections=48)
        self.add(mesh, key, at, rotate, smooth=True)

    def panel(self, at, w, h, key):
        mesh = trimesh.Trimesh(
            [[-w / 2, 0, -h / 2], [w / 2, 0, -h / 2], [w / 2, 0, h / 2], [-w / 2, 0, h / 2]],
            [[0, 1, 2], [0, 2, 3]],
            process=False,
        )
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])[mesh.faces]
        self.add(mesh, key, at, uv=uv)

    def cushion(self, at, size, key, angle=0, folds=0):
        mesh = trimesh.creation.uv_sphere(count=[25, 40])
        v = mesh.vertices.copy()
        v = np.sign(v) * np.abs(v) ** 0.36
        if folds:
            v[:, 2] += (
                (
                    np.sin(14 * v[:, 0] + 1.8 * np.sin(2 * v[:, 1])) * 0.029
                    + 0.015 * np.cos(24 * v[:, 1] - v[:, 0])
                )
                * np.maximum(v[:, 2], 0)
                * folds
            )
        mesh.vertices = v * np.array(size) / 2
        self.add(mesh, key, at, (0, 0, angle), smooth=True)

    def plant(self, x, y, z, r):
        self.lathe(
            (x, y, z), [(0, 0), (r * 0.68, 0), (r, r * 1.5), (r * 0.92, r * 1.56), (0, r * 1.53)], "terra"
        )
        base = np.array([x, y, z + r * 1.5])
        for i in range(17):
            a = i * 2.399
            reach = r * (0.55 + (i % 4) * 0.29)
            end = base + [np.cos(a) * reach, np.sin(a) * reach, r * (1.2 + (i % 5) * 0.38)]
            self.post(base, end, r * 0.023, "leaf")
            direction = np.array([np.cos(a) * 0.78, np.sin(a) * 0.78, 0.38 + (i % 3) * 0.19])
            center = end + direction * r * 0.46
            m = trimesh.creation.uv_sphere(count=[10, 12])
            m.vertices *= [r * 0.29, r * 0.085, r * 0.88]
            m.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], direction))
            self.add(m, ("leaf", "leaf2")[i % 2], center, smooth=True)

    def export(self):
        scene = trimesh.Scene()
        for key, items in self.groups.items():
            v = np.concatenate([item[0] for item in items])
            mesh = trimesh.Trimesh(
                v,
                np.arange(len(v)).reshape(-1, 3),
                process=False,
                vertex_normals=np.concatenate([item[1] for item in items]),
            )
            uv = np.concatenate([item[2] for item in items]) if items[0][2] is not None else None
            mesh.visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material(key))
            scene.add_geometry(mesh, geom_name=key)
        return scene.export(file_type="glb")


def furniture_bounds(room, w, d):
    back = d / 2 + 0.77
    if room == "Bedroom":
        return [
            ("Bed", (-w / 2 - 1.12, back - 1.85, FLOOR), (-w / 2 - 0.07, back - 0.06, 0.29)),
            ("Chest of drawers", (w / 2 + 0.12, back - 0.56, FLOOR), (w / 2 + 0.90, back, 0.42)),
        ]
    if room == "Kitchen":
        return [
            ("Kitchen cabinets", (-1.63, back - 0.57, FLOOR), (1.62, back, 0.22)),
            ("Refrigerator", (-1.63, back - 0.65, FLOOR), (-1.02, back, 1.1)),
        ]
    return []


def window(b, x, y, z, w, h):
    b.box((x, y, z), (w + 0.08, 0.054, h + 0.08), "oak", 0.008)
    b.panel((x, y - 0.032, z), w, h, "window")
    for col in (-0.5, 0, 0.5):
        b.box((x + w * col, y - 0.047, z), (0.021, 0.035, h + 0.015), "ivory", 0.003)
    for row in (-0.5, 0.5):
        b.box((x, y - 0.047, z + h * row), (w + 0.02, 0.035, 0.023), "ivory", 0.003)
    b.box((x, y - 0.062, z - h / 2 - 0.024), (w + 0.13, 0.135, 0.032), "oak", 0.006)


def frame(b, x, y, z, w, h):
    b.box((x, y, z), (w + 0.035, 0.027, h + 0.034), "walnut", 0.004)
    b.box((x, y - 0.015, z), (w + 0.014, 0.008, h + 0.014), "ivory")
    b.panel((x, y - 0.021, z), w, h, "print")


def handle(b, x, y, z, width):
    for side in (-1, 1):
        b.post((x + side * width / 2, y, z), (x + side * width / 2, y - 0.024, z), 0.005, "brass")
    b.post((x - width / 2 - 0.008, y - 0.024, z), (x + width / 2 + 0.008, y - 0.024, z), 0.006, "brass")


def books(b, x, y, z, n, width):
    for i, key in enumerate(("indigo", "rust", "ivory", "pine", "clay")[:n]):
        angle = (-4, 2, 0, -5, 3)[i]
        b.box((x, y, z + i * 0.023 + 0.01), (width, 0.113, 0.019), "linen", 0.003, (0, 0, angle))
        b.box((x, y, z + i * 0.023 + 0.021), (width + 0.005, 0.119, 0.005), key, 0.001, (0, 0, angle))
        b.box((x, y - 0.056, z + i * 0.023 + 0.010), (width, 0.006, 0.018), key, 0.002, (0, 0, angle))


def bedroom(b, w, d, back):
    x = -w / 2 - 0.60
    y = back - 0.99
    b.box((x, back - 0.096, -0.19), (1.07, 0.12, 0.98), "oak", 0.035)
    for i in range(10):
        b.box((x - 0.455 + i * 0.101, back - 0.169, -0.12), (0.098, 0.045, 0.73), "clay", 0.022)
    b.box((x, y, -0.55), (1.02, 1.76, 0.22), "walnut", 0.043)
    for xx in (-0.41, 0.41):
        for yy in (-0.73, 0.73):
            b.box((x + xx, y + yy, -0.669), (0.076, 0.085, 0.096), "walnut", 0.014)
    b.cushion((x, y, -0.365), (1.045, 1.76, 0.242), "linen")
    b.cushion((x - 0.245, back - 0.39, -0.183), (0.49, 0.34, 0.165), "chalk", -6, 1)
    b.cushion((x + 0.245, back - 0.38, -0.18), (0.48, 0.34, 0.17), "ivory", 5, 1)
    b.cushion((x, y - 0.14, -0.218), (1.06, 1.33, 0.15), "quilt", 0, 1)
    b.cushion((x, y + 0.38, -0.158), (1.05, 0.18, 0.088), "sage", 0, 1)
    b.cushion((x, y - 0.49, -0.15), (1.065, 0.32, 0.073), "gingham", 0, 1)
    frame(b, x, back - 0.025, 0.65, 0.40, 0.50)
    window(b, 0.08, back - 0.025, 0.53, 0.91, 0.62)
    b.post((-0.51, back - 0.10, 0.92), (0.67, back - 0.10, 0.92), 0.011, "brass")
    for side in (-1, 1):
        vx = []
        faces = []
        for j in range(19):
            for i in range(39):
                u = i / 38
                t = j / 18
                vx.append(
                    [
                        0.08 + side * (0.408 + u * 0.143 + t * 0.025),
                        back - 0.12 + 0.028 * np.cos(8 * np.pi * u) + 0.008 * t,
                        0.895 - 0.76 * t + 0.008 * np.cos(8 * np.pi * u) * t,
                    ]
                )
        for j in range(18):
            for i in range(38):
                k = j * 39 + i
                faces.extend(((k, k + 39, k + 1), (k + 1, k + 39, k + 40)))
        m = trimesh.Trimesh(vx, faces, process=False)
        backside = m.copy()
        backside.invert()
        m = trimesh.util.concatenate([m, backside])
        b.add(m, "linen", smooth=True)
    dx = w / 2 + 0.51
    b.box((dx, back - 0.28, -0.455), (0.76, 0.49, 0.45), "oak", 0.014)
    for side in (-1, 1):
        b.box((dx + side * 0.369, back - 0.28, -0.093), (0.023, 0.49, 0.276), "oak", 0.003)
    b.box((dx, back - 0.047, -0.093), (0.73, 0.025, 0.276), "walnut", 0.003)
    for i in range(2):
        z = -0.552 + i * 0.22
        b.box((dx, back - 0.531, z), (0.718, 0.027, 0.208), "oak", 0.009)
        handle(b, dx, back - 0.547, z, 0.128)
    b.box((dx, back - 0.28, 0.051), (0.79, 0.53, 0.033), "oak", 0.009)
    lx = dx - 0.20
    ly = back - 0.26
    b.lathe(
        (lx, ly, 0.068),
        [(0, 0), (0.072, 0), (0.075, 0.012), (0.035, 0.035), (0.014, 0.12), (0, 0.126)],
        "brass",
    )

    books(b, dx + 0.16, back - 0.29, 0.070, 3, 0.189)
    b.plant(dx + 0.16, back - 0.30, 0.138, 0.037)
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.post(
                (sx * (w / 2 - 0.048), sy * (d / 2 - 0.046), FLOOR),
                (sx * (w / 2 - 0.068), sy * (d / 2 - 0.061), -0.072),
                0.021,
                "walnut",
            )
    b.box((0, 0, -0.083), (w - 0.06, d - 0.055, 0.138), "walnut", 0.012)
    for side in (-1, 1):
        xx = side * (w - 0.07) / 4
        b.box((xx, -d / 2 + 0.018, -0.077), ((w - 0.08) / 2, 0.018, 0.097), "oak", 0.005)
        handle(b, xx, -d / 2 + 0.006, -0.077, 0.075)


def kitchen(b, w, d, back):
    front = back - 0.552
    b.box((0.28, back - 0.28, -0.36), (2.59, 0.51, 0.63), "pine", 0.009)
    sink_x, sink_y = 0.90, back - 0.278
    xlo, xhi = sink_x - 0.1875, sink_x + 0.1875
    ylo, yhi = sink_y - 0.130, sink_y + 0.130
    xmin, xmax, ymin, ymax = -1.04, 1.60, back - 0.575, back - 0.025
    for x0, x1, y0, y1 in (
        (xmin, xlo, ymin, ymax),
        (xhi, xmax, ymin, ymax),
        (xlo, xhi, ymin, ylo),
        (xlo, xhi, yhi, ymax),
    ):
        b.box(((x0 + x1) / 2, (y0 + y1) / 2, 0.075), (x1 - x0, y1 - y0, 0.038), "limestone")

    b.box((0.28, back - 0.26, -0.678), (2.53, 0.46, 0.075), "charcoal", 0.008)
    for x in (-0.80, -0.39, 0.55, 0.96, 1.37):
        b.box((x, front, -0.30), (0.384, 0.035, 0.675), "pine", 0.009)
        b.box((x, front - 0.022, -0.30), (0.316, 0.012, 0.55), "sage", 0.008)
        handle(b, x, front - 0.029, -0.050, 0.11)
    b.box((0.084, front - 0.004, -0.305), (0.505, 0.052, 0.701), "steel", 0.009)
    b.box((0.084, front - 0.034, -0.36), (0.437, 0.019, 0.412), "glass", 0.015)
    b.box((0.084, front - 0.047, -0.362), (0.365, 0.009, 0.29), "charcoal", 0.014)
    handle(b, 0.084, front - 0.051, -0.102, 0.35)
    for i in range(4):
        b.post(
            (-0.089 + i * 0.113, front - 0.034, -0.005),
            (-0.089 + i * 0.113, front - 0.062, -0.005),
            0.021,
            "charcoal",
        )
    b.box((0.082, back - 0.27, 0.100), (0.51, 0.409, 0.014), "glass", 0.005)
    for xx in (-0.040, 0.205):
        for yy in (back - 0.17, back - 0.37):
            b.lathe((xx, yy, 0.108), [(0.045, 0), (0.063, 0), (0.063, 0.006), (0.045, 0.006)], "steel")
    b.lathe(
        (-0.038, back - 0.19, 0.115),
        [(0, 0), (0.067, 0), (0.084, 0.073), (0.085, 0.086), (0.080, 0.089), (0.076, 0.078)],
        "terra",
    )
    b.post((-0.111, back - 0.19, 0.169), (-0.213, back - 0.19, 0.169), 0.011, "walnut")
    x = 0.90
    y = back - 0.278
    for sign in (-1, 1):
        b.box((x, y + sign * 0.136, 0.096), (0.401, 0.014, 0.007), "steel", 0.002)
        b.box((x + sign * 0.193, y, 0.096), (0.014, 0.264, 0.007), "steel", 0.002)
    upper = np.array([[-0.188, -0.13], [0.188, -0.13], [0.188, 0.13], [-0.188, 0.13]])
    verts = np.vstack((np.c_[upper, np.full(4, 0.094)], np.c_[upper * 0.77, np.full(4, -0.014)]))
    faces = (
        [(i, (i + 1) % 4, 4 + i) for i in range(4)]
        + [((i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)]
        + [(4, 5, 6), (4, 6, 7)]
    )
    basin = trimesh.Trimesh(verts, faces, process=False)
    b.add(basin, "steel", (x, y, 0))
    b.lathe((x, y, -0.012), [(0, 0), (0.020, 0), (0.020, 0.002), (0, 0.002)], "charcoal")
    for pos in (-0.009, 0, 0.009):
        b.post((x + pos, y - 0.014, -0.009), (x + pos, y + 0.014, -0.009), 0.0017, "steel")

    path = [(x, back - 0.072, 0.11), (x, back - 0.072, 0.27)]
    for t in np.linspace(0, np.pi, 18):
        path.append((x, back - 0.142 + 0.07 * np.cos(t), 0.27 + 0.07 * np.sin(t)))
    path.append((x, back - 0.212, 0.245))
    for a, c in zip(path, path[1:]):
        if np.linalg.norm(np.subtract(a, c)) > 0.0001:
            b.post(a, c, 0.009, "brass")
    b.box((0.28, back - 0.026, 0.36), (2.63, 0.025, 0.54), "grout")
    for j in range(6):
        for i in range(13):
            xx = -1.01 + i * 0.218 + (j % 2) * 0.109
            if xx > 1.56:
                continue
            b.box(
                (xx, back - 0.043, 0.136 + j * 0.084),
                (0.214, 0.014, 0.080),
                ("tile", "tile", "tile2", "tile3")[(17 * i + 7 * j) % 4],
                0.003,
            )

    b.box((0.083, back - 0.105, 0.807), (0.25, 0.19, 0.25), "steel", 0.01)
    b.box((0.083, back - 0.36, 0.648), (0.57, 0.009, 0.025), "charcoal", 0.003)
    fx = -1.319
    b.box((fx, back - 0.31, -0.405), (0.59, 0.60, 0.62), "sage", 0.035)
    for side in (-1, 1):
        b.box((fx + side * 0.276, back - 0.31, 0.409), (0.038, 0.59, 1.034), "sage", 0.008)
    b.box((fx, back - 0.030, 0.409), (0.55, 0.05, 1.034), "ivory", 0.005)
    b.box((fx, back - 0.31, 0.902), (0.59, 0.60, 0.051), "sage", 0.010)
    for z in (0.065, 0.32, 0.56):
        b.box((fx, back - 0.31, z), (0.53, 0.50, 0.019), "ivory", 0.003)
    for dx, z, key in (
        (-0.12, 0.076, "rust"),
        (0.015, 0.076, "clay"),
        (0.09, 0.331, "sage"),
        (-0.08, 0.57, "ivory"),
    ):
        b.lathe(
            (fx + dx, back - 0.37, z), [(0, 0), (0.041, 0), (0.041, 0.10), (0.031, 0.118), (0, 0.118)], key
        )
    b.box((fx, back - 0.622, -0.383), (0.57, 0.054, 0.556), "ivory", 0.022)
    b.post((fx + 0.20, back - 0.673, -0.503), (fx + 0.20, back - 0.673, -0.263), 0.011, "brass")
    window(b, 0.87, back - 0.028, 0.68, 0.77, 0.49)
    for z in (0.48, 0.75):
        b.box((-0.57, back - 0.115, z), (0.75, 0.183, 0.026), "oak", 0.006)
        for xx in (-0.83, -0.31):
            b.box((xx, back - 0.06, z - 0.05), (0.018, 0.071, 0.105), "brass", 0.003)
    for i in range(7):
        b.lathe(
            (-0.68, back - 0.122, 0.497 + i * 0.012),
            [(0, 0), (0.053, 0), (0.092, 0.009), (0.092, 0.013), (0.083, 0.012)],
            "ivory",
        )
    for xx, rr, hh, key in (
        (-0.75, 0.040, 0.092, "clay"),
        (-0.61, 0.042, 0.071, "chalk"),
        (-0.48, 0.035, 0.086, "rust"),
    ):
        b.lathe(
            (xx, back - 0.115, 0.766),
            [(0, 0), (rr, 0), (rr, hh), (rr * 0.9, hh + 0.005), (0, hh + 0.005)],
            key,
        )
    b.plant(-0.39, back - 0.14, 0.495, 0.039)
    b.box((0, 0, -0.38), (w - 0.09, d - 0.09, 0.655), "pine", 0.017)
    b.box((0, 0, -0.677), (w - 0.14, d - 0.12, 0.08), "charcoal", 0.008)
    for i in range(3):
        x = (i - 1) * (w - 0.13) / 3
        b.box((x, -d / 2 + 0.035, -0.351), ((w - 0.15) / 3, 0.021, 0.562), "sage", 0.005)
        handle(b, x, -d / 2 + 0.021, -0.129, 0.079)
    for side in (-1, 1):
        for y in np.arange(-d / 2 + 0.067, d / 2 - 0.047, 0.023):
            b.post((side * (w / 2 - 0.039), y, -0.64), (side * (w / 2 - 0.039), y, -0.042), 0.009, "oak")


def moving_furniture(room, w, back):
    b = SetBuilder()
    if room == "Bedroom":
        x = w / 2 + 0.51
        origin = (x, back - 0.531, -0.112)
        b.box((0, 0, 0), (0.718, 0.027, 0.208), "oak", 0.009)
        handle(b, 0, -0.016, 0, 0.128)
        b.box((0, 0.155, -0.088), (0.67, 0.32, 0.014), "walnut", 0.003)
        for side in (-1, 1):
            b.box((side * 0.331, 0.15, -0.035), (0.014, 0.32, 0.102), "edge", 0.003)
        b.box((0, 0.308, -0.032), (0.67, 0.013, 0.11), "edge", 0.003)
        b.cushion((-0.115, 0.12, -0.051), (0.27, 0.17, 0.046), "sage", 3)
        b.cushion((0.13, 0.14, -0.048), (0.18, 0.17, 0.053), "gingham", -5)
    else:
        origin = (-1.319 - 0.285, back - 0.622, 0.40)
        b.box((0.285, 0, 0), (0.57, 0.054, 0.97), "ivory", 0.022)
        b.post((0.485, -0.051, -0.12), (0.485, -0.051, 0.12), 0.011, "brass")
        for z in (-0.32, 0.067):
            b.box((0.285, 0.058, z), (0.49, 0.090, 0.017), "chalk", 0.004)
            b.box((0.285, 0.102, z + 0.027), (0.49, 0.014, 0.063), "ivory", 0.003)
    return b.export(), np.array(origin)


def room_floor(room, w, d, width, back):
    # Bake indirect contact shading into the stationary floor. Moving props
    # still receive their own illumination and shadows in the viewer.
    depth = 3.4
    n = 1152
    key = "parquet" if room == "Bedroom" else "limestone"
    x = ((np.arange(n) + 0.5) / n - 0.5) * width
    y = back - (np.arange(n) + 0.5) / n * depth
    xx, yy = np.meshgrid(x, y)
    tile = np.asarray(Image.open(ASSETS / (key + ".jpg")).convert("RGB"))
    rows = (((-yy / TILES[key]) % 1) * tile.shape[0]).astype(int)
    cols = (((xx / TILES[key]) % 1) * tile.shape[1]).astype(int)
    color = tile[rows, cols]
    if room == "Kitchen":
        # The runner shares the floor picking surface, including its woven edges.
        rx, ry = 0.63, 0.165
        u = (xx + rx) / (2 * rx)
        v = 0.5 - (yy + d / 2 + 0.25) / (2 * ry)
        mask = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        rug = np.asarray(Image.open(ASSETS / "runner.jpg"))
        color[mask] = rug[(v[mask] * rug.shape[0]).astype(int), (u[mask] * rug.shape[1]).astype(int)]
    light = np.ones(xx.shape, dtype=np.float32)

    def contact(cx, cy, half_x, half_y, spread, strength):
        dx = np.maximum(abs(xx - cx) - half_x, 0.0)
        dy = np.maximum(abs(yy - cy) - half_y, 0.0)
        light[:] *= 1 - strength * np.exp(-(dx * dx + dy * dy) / (2 * spread**2))

    if room == "Bedroom":
        contact(-w / 2 - 0.60, back - 0.99, 0.51, 0.85, 0.095, 0.40)
        contact(w / 2 + 0.51, back - 0.28, 0.35, 0.23, 0.08, 0.40)
        contact(0, 0.035, w * 0.45, d * 0.45, 0.13, 0.15)
        for sx in (-1, 1):
            for sy in (-1, 1):
                contact(sx * (w / 2 - 0.048), sy * (d / 2 - 0.046), 0.017, 0.017, 0.035, 0.48)
    else:
        contact(0, 0.02, w * 0.46, d * 0.42, 0.094, 0.56)
        contact(0.28, back - 0.27, 1.27, 0.24, 0.09, 0.39)
        contact(-1.319, back - 0.31, 0.28, 0.29, 0.075, 0.44)
    contact(0, back + 0.015, width, 0.005, 0.11, 0.15)
    contact(-width / 2 - 0.015, back - depth / 2, 0.005, depth / 2, 0.1, 0.14)
    image = Image.fromarray(np.uint8(color * light[:, :, None]))
    image.format = "JPEG"
    floor = trimesh.Trimesh(
        [
            [-width / 2, back - depth, FLOOR],
            [width / 2, back - depth, FLOOR],
            [width / 2, back, FLOOR],
            [-width / 2, back, FLOOR],
        ],
        [[0, 1, 2], [0, 2, 3]],
        process=False,
    )
    floor.visual = trimesh.visual.texture.TextureVisuals(
        uv=[[0, 0], [1, 0], [1, 1], [0, 1]],
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=image, metallicFactor=0.0, roughnessFactor=0.75
        ),
    )
    return floor.export(file_type="glb")


@lru_cache(maxsize=8)
def room_models(room, w, d):
    b = SetBuilder()
    back = d / 2 + 0.77
    width = max(3.48, w + 2.5)
    left = -width / 2
    b.box((0, back + 0.045, 0.49), (width + 0.10, 0.09, 2.45), "plaster" if room == "Bedroom" else "ivory")
    b.box((left - 0.045, back - 1.50, 0.49), (0.09, 3.0, 2.45), "putty" if room == "Bedroom" else "plaster")
    b.box((-left + 0.045, back - 0.78, 0.49), (0.09, 1.56, 2.45), "plaster")
    b.box((0, back - 0.009, FLOOR + 0.038), (width, 0.025, 0.077), "chalk", 0.004)
    b.box((0, back - 1.50, 1.745), (width + 0.12, 3.02, 0.08), "plaster")
    b.box((0, back - 0.015, 1.66), (width, 0.055, 0.056), "chalk", 0.004)
    b.box((left + 0.008, back - 1.50, FLOOR + 0.038), (0.025, 3.0, 0.077), "chalk", 0.004)
    if room == "Bedroom":
        bedroom(b, w, d, back)
    else:
        kitchen(b, w, d, back)
    fixtures = b.export()
    top = SetBuilder()
    thick = 0.033 if room == "Bedroom" else 0.041
    top.box((0, 0, -thick / 2), (w, d, thick), "oak" if room == "Bedroom" else "limestone", 0.009)
    floor = room_floor(room, w, d, width + 0.01, back)
    lamp = SetBuilder()
    if room == "Bedroom":
        lamp.lathe(
            (w / 2 + 0.31, back - 0.26, 0.187),
            [(0.119, 0), (0.125, 0.008), (0.075, 0.177), (0.070, 0.184)],
            "linen",
        )
        light = (w / 2 + 0.31, back - 0.26, 0.183)
    else:
        lamp.box((0.083, back - 0.17, 0.65), (0.64, 0.35, 0.087), "steel", 0.015)
        lamp.box((0.083, back - 0.19, 0.604), (0.32, 0.09, 0.007), "ivory", 0.002)
        light = (0.083, back - 0.205, 0.59)
    moving, pivot = moving_furniture(room, w, back)
    return fixtures, top.export(), floor, lamp.export(), light, moving, pivot


@lru_cache(maxsize=4)
def workshop_finish(w, d):
    b = SetBuilder()
    back = d / 2 + 0.17
    wx = -0.30 * w
    b.panel((wx, back - 0.042, 0.235), 0.51, 0.34, "window")
    x = wx - 0.56
    y = back - 0.053
    b.box((x, y, 0.24), (0.51, 0.024, 0.40), "oak", 0.008)
    for i in range(16):
        for j in range(10):
            b.box((x - 0.224 + i * 0.030, y - 0.014, 0.09 + j * 0.033), (0.005, 0.003, 0.005), "walnut")
    for i in range(3):
        xx = x - 0.157 + i * 0.083
        b.post((xx, y - 0.031, 0.13), (xx + 0.011, y - 0.031, 0.326 - i * 0.019), 0.009, "steel")
        for sign in (-1, 1):
            b.post(
                (xx + 0.01, y - 0.031, 0.317 - i * 0.019),
                (xx + 0.012 + sign * 0.019, y - 0.031, 0.341 - i * 0.019),
                0.007,
                "steel",
            )
    b.box((x + 0.115, y - 0.031, 0.21), (0.019, 0.016, 0.153), "charcoal", 0.003)
    b.box((x + 0.161, y - 0.031, 0.144), (0.107, 0.016, 0.021), "brass", 0.003)
    for z in (-0.17, -0.32):
        b.box((0, d / 2 - 0.045, z), (w - 0.09, 0.075, 0.068), "oak", 0.006)
    x = wx + 0.92
    b.box((x, back - 0.07, 0.16), (0.54, 0.14, 0.023), "oak", 0.005)
    for i, key in enumerate(("sage", "rust", "ivory", "indigo")):
        b.box(
            (x - 0.19 + i * 0.05, back - 0.07, 0.255 + i * 0.006),
            (0.043, 0.094, 0.168 + i * 0.012),
            key,
            0.004,
        )
    b.plant(x + 0.14, back - 0.073, 0.174, 0.045)
    f = SetBuilder()
    f.box((0, -0.20, FLOOR - 0.010), (max(3.0, w * 3.2), 2.2 + d, 0.020), "parquet")
    return b.export(), f.export()
