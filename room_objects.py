"""Closed analysis meshes and matching material skins for the domestic rooms."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from geometry import ObjectModel, loft

ASSETS = Path(__file__).with_name("assets") / "rooms"
ROOMS = ("Workshop", "Bedroom", "Kitchen")
COLORS = {
    "Travel clock": (168, 95, 74),
    "Perfume flask": (185, 123, 96),
    "Pocket notebook": (53, 77, 89),
    "Cedar candle": (224, 207, 175),
    "Hand balm": (180, 132, 100),
    "Pepper mill": (123, 77, 47),
    "Tea tin": (60, 98, 77),
    "Olive oil bottle": (92, 105, 53),
    "Espresso cup": (228, 216, 185),
    "Lemon": (222, 176, 53),
}


def outline(rx, ry, bevel):
    return np.array(
        [
            (rx, ry - bevel),
            (rx - bevel, ry),
            (-rx + bevel, ry),
            (-rx, ry - bevel),
            (-rx, -ry + bevel),
            (-rx + bevel, -ry),
            (rx - bevel, -ry),
            (rx, -ry + bevel),
        ]
    )


def vessel(name, profile, cuts=(), sides=16):
    a = np.arange(sides) * 2 * np.pi / sides
    return loft(name, np.column_stack((np.cos(a), np.sin(a))), [(z, r, 0) for z, r in profile], cuts)


def skin(obj, texture, projection):
    # Per-triangle UVs keep the printed wrap continuous across its back seam.
    tri = obj.mesh.triangles
    low, high = obj.mesh.bounds
    unit = (tri - low) / (high - low)
    if projection == "wrap":
        u = (np.arctan2(tri[:, :, 1], tri[:, :, 0]) / (2 * np.pi) + 0.5) % 1
        seam = np.ptp(u, axis=1) > 0.5
        u[seam] = np.where(u[seam] < 0.5, u[seam] + 1, u[seam])
        uv = np.stack((u, unit[:, :, 2]), axis=-1)
    else:
        uv = unit[:, :, [0, 2] if projection == "face" else [0, 1]].copy()
        front = obj.normals[:, 1] < -0.9 if projection == "face" else obj.normals[:, 2] > 0.91
        uv[~front] = [0.012, 0.03]
    m = trimesh.Trimesh(
        vertices=tri.reshape(-1, 3), faces=np.arange(tri.size // 3).reshape(-1, 3), process=False
    )
    label = Image.open(ASSETS / (texture + ".jpg")).copy()
    label.format = "JPEG"
    m.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv.reshape(-1, 2),
        material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=label,
            metallicFactor=0.06,
            roughnessFactor=0.62,
        ),
    )
    obj.visual_mesh = m
    return obj


def cup():
    # Hollow porcelain wall, solid foot and a loop handle. Convex wall/handle
    # segments leave both openings accessible to ray and collision queries.
    n = 16
    a = np.arange(n) * 2 * np.pi / n
    xy = np.column_stack((np.cos(a), np.sin(a)))
    rings = [
        np.column_stack((xy * r, np.full(n, z)))
        for r, z in ((0.021, 0.0), (0.029, 0.052), (0.025, 0.052), (0.017, 0.005))
    ]
    vertices = np.vstack(rings)
    faces = []
    parts = []
    for i in range(n):
        j = (i + 1) % n
        for k, l in ((0, 1), (1, 2), (2, 3)):
            a0, b0, c0, d0 = k * n + i, k * n + j, l * n + j, l * n + i
            faces.extend(((a0, b0, c0), (a0, c0, d0)))
        parts.append(
            trimesh.convex.convex_hull(
                vertices[[i, j, n + i, n + j, 2 * n + i, 2 * n + j, 3 * n + i, 3 * n + j]]
            )
        )
    for i in range(1, n - 1):
        faces.extend(((0, i + 1, i), (3 * n, 3 * n + i, 3 * n + i + 1)))
    shell = trimesh.Trimesh(vertices, faces, process=True)
    # Tapered floor joins the inside faces of the convex wall sectors.
    parts.append(trimesh.convex.convex_hull(np.vstack((rings[0], rings[3]))))
    path = [
        [0.026, 0, 0.040],
        [0.037, 0, 0.043],
        [0.044, 0, 0.037],
        [0.044, 0, 0.025],
        [0.036, 0, 0.017],
        [0.024, 0, 0.017],
    ]
    handles = [
        trimesh.creation.cylinder(radius=0.0034, segment=[a, b], sections=10) for a, b in zip(path, path[1:])
    ]
    return ObjectModel("Espresso cup", trimesh.util.concatenate([shell, *handles]), [*parts, *handles])


@lru_cache(maxsize=2)
def household_objects(room):
    if room == "Bedroom":
        clock = loft("Travel clock", outline(33, 13, 4), [(0, 0.90, 0), (3, 1, 0), (55, 1, 0), (58, 0.91, 0)])
        flask = loft(
            "Perfume flask",
            outline(22, 13, 5),
            [(0, 0.86, 0), (3, 1, 0), (38, 1, 0), (43, 0.42, 0), (46, 0.42, 0), (47, 0.51, 0), (59, 0.51, 0)],
            (3, 4),
        )
        notebook = loft(
            "Pocket notebook", outline(31, 42, 2), [(0, 0.98, 0), (0.8, 1, 0), (10, 1, 0), (11, 0.98, 0)]
        )
        items = [
            skin(clock, "clock", "face"),
            skin(flask, "perfume", "wrap"),
            skin(notebook, "notebook", "top"),
            skin(vessel("Cedar candle", [(0, 20), (2, 23), (39, 23), (40, 22)]), "candle", "wrap"),
            skin(vessel("Hand balm", [(0, 15), (2, 17), (17, 17), (19, 15)]), "balm", "wrap"),
        ]
    elif room == "Kitchen":
        mill = vessel(
            "Pepper mill",
            [(0, 17), (3, 20), (8, 20), (12, 16), (29, 10), (43, 12), (55, 20), (66, 20), (73, 13), (75, 7)],
            (4, 5),
        )
        tin = skin(
            vessel("Tea tin", [(0, 23), (2, 24), (49, 24), (51, 24.6), (54, 24.6), (55, 23)], (2,)),
            "tea",
            "wrap",
        )
        oil = skin(
            loft(
                "Olive oil bottle",
                outline(17, 14, 4),
                [
                    (0, 0.9, 0),
                    (2, 1, 0),
                    (47, 1, 0),
                    (60, 0.46, 0),
                    (76, 0.46, 0),
                    (77, 0.50, 0),
                    (86, 0.50, 0),
                ],
                (3, 4),
            ),
            "oil",
            "wrap",
        )
        lemon = vessel(
            "Lemon",
            [(0, 7), (3, 15), (11, 24), (22, 29), (34, 26), (43, 18), (47, 8), (50, 4)],
            cuts=(6,),
            sides=16,
        )
        items = [mill, tin, oil, cup(), lemon]
    else:
        raise ValueError(room)
    return {o.name: o for o in items}
