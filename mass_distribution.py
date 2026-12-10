"""Redistribute a rigid object's mass towards a layer at either end of its mesh."""

from functools import lru_cache

import mujoco as mj
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


def axis_offset(displacement):
    return (displacement @ displacement) * np.eye(3) - np.outer(displacement, displacement)


@lru_cache(maxsize=64)
def end_layer(obj, end):
    """Unit-mass inertia and center of the outermost 12% of the solid."""
    limit = min(end * obj.mesh.bounds[:, 2]) + .12 * obj.mesh.extents[2]
    regions = []
    for part in obj.parts:
        height = end * part.vertices[:, 2] - limit
        if not (height < 0).any():
            continue
        if (height <= 0).all():
            regions.append(part.mass_properties)
            continue
        edges = part.edges_unique
        low, high = height[edges].T
        crossing = (low < 0) & (high > 0) | (low > 0) & (high < 0)
        a, b = part.vertices[edges[crossing]].transpose(1, 0, 2)
        t = low[crossing] / (low[crossing] - high[crossing])
        vertices = np.vstack((part.vertices[height <= 0], a + t[:, None] * (b - a)))
        regions.append(trimesh.convex.convex_hull(vertices).mass_properties)
    mass = sum(region.mass for region in regions)
    center = sum(region.mass * region.center_mass for region in regions) / mass
    inertia = sum(
        region.inertia + region.mass * axis_offset(region.center_mass - center)
        for region in regions
    ) / mass
    return center, inertia


def shift_bounds(obj):
    original = getattr(obj, "original_model", obj)
    low = end_layer(original, 1)[0][2] - original.com[2]
    high = end_layer(original, -1)[0][2] - original.com[2]
    # Keep a distributed mass component at every setting.
    return min(0., low * .9), max(0., high * .9)


def apply_mass_shift(model, data, body, obj, shift):
    original = getattr(obj, "original_model", obj)
    rotation = getattr(obj, "scene_rotation", Rotation.identity()).as_matrix()
    anchor, layer_inertia = end_layer(original, 1 if shift < 0 else -1)
    layer_center = rotation @ (anchor - original.com)
    bulk_center = model.body_ipos[body].copy()
    distance = rotation[:, 2] @ (layer_center - bulk_center)
    weight = np.clip(shift / distance, 0., .9) if abs(distance) > 1e-9 else 0.

    total = model.body_mass[body]
    center = (1 - weight) * bulk_center + weight * layer_center
    bulk_axes = Rotation.from_quat(model.body_iquat[body], scalar_first=True).as_matrix()
    bulk = (bulk_axes * model.body_inertia[body]) @ bulk_axes.T
    bottom = total * rotation @ layer_inertia @ rotation.T
    inertia = (
        (1 - weight) * (bulk + total * axis_offset(bulk_center - center))
        + weight * (bottom + total * axis_offset(layer_center - center))
    )
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    model.body_ipos[body] = center
    model.body_inertia[body] = moments
    model.body_iquat[body] = Rotation.from_matrix(axes).as_quat(scalar_first=True)
    mj.mj_setConst(model, data)
