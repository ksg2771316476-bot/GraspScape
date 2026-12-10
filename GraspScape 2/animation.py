"""Collision-safe presentation of the solver's rigid-body poses."""

import numpy as np
from scipy.spatial.transform import Rotation

from grippers import gripper_model

# At most half of the 4 mm soft pad may compress; its backing stays rigid.
MAX_COMPRESSION = 0.002


def jaw_displacement(name, closure):
    # Reference trials record one slide; symmetric replay records both.
    left, right = closure if isinstance(closure, tuple) else (0.0, closure)
    if name.endswith("_l"):
        return left
    if name.endswith("_r"):
        return -right
    return 0.0


def pad_compression(
    obj, pose, pos, object_rotation, lift=0.0, closure=0.0, sweep=None, *,
    offset=None, max_compression=MAX_COMPRESSION, obstacles=(), measure=True,
):
    """Return the two required pad compressions, or None for an obstructed pose.

    Sweep is a translation along one local axis. The enlarged box is then the
    exact swept volume from the open pose to the starting offset.
    """
    rot = pose.rotation
    origin = pose.origin + np.array([0.0, 0.0, lift])
    if offset is not None:
        origin += rot @ offset
    travel = np.zeros(3) if sweep is None else sweep
    relative_rotation = object_rotation.T @ rot

    def hits(depth, normal_sign, half, world, ref):
        # Retract the contact face towards the backing; leave the back face fixed.
        shift = normal_sign * 0.5 * depth
        h = half - np.array([0.5 * depth, 0.0, 0.0])
        return world[2] + rot[2, 0] * shift - abs(rot[2]) @ h < -1e-7 or obj.box_hits(
            ref + relative_rotation[:, 0] * shift, relative_rotation, h
        )

    compression = {}
    for name, (center, size) in gripper_model(pose.gripper).parts.items():
        local = np.array(center) + travel * 0.5
        half = np.array(size) + np.abs(travel) * 0.5
        local[0] += jaw_displacement(name, closure)
        world = origin + rot @ local
        ref = obj.com + object_rotation.T @ (world - pos)
        normal_sign = 1 if name.endswith("_r") else -1

        if any(neighbor.box_hits(world - translation, rot, half)
               for neighbor, translation in obstacles):
            return None
        if not hits(0.0, normal_sign, half, world, ref):
            continue
        if not name.startswith("pad") or max_compression == 0.0 or hits(
            max_compression, normal_sign, half, world, ref
        ):
            return None
        if not measure:
            continue
        low, high = 0.0, max_compression
        for _ in range(7):
            mid = (low + high) / 2
            if hits(mid, normal_sign, half, world, ref):
                low = mid
            else:
                high = mid
        compression[name] = high
    return compression


def approach(obj, pose, *, obstacles=(), measure=True):
    """Choose a clear straight entry along the fingers or either lateral direction."""
    for length in (0.032, 0.016):
        for direction in ((0, 0, 1), (0, 1, 0), (0, -1, 0)):
            travel = np.array(direction) * length
            pads = pad_compression(obj, pose, obj.com, np.eye(3), sweep=travel,
                                   obstacles=obstacles, measure=measure)
            if pads is not None:
                return travel, pads
    return np.zeros(3), {}



def safe_open_stop(obj, pose, *, obstacles=()):
    """Stop an open gripper on a clear straight path toward a rejected pose."""
    rest_rotation = np.eye(3)
    if pad_compression(
        obj, pose, obj.com, rest_rotation, max_compression=0.0, obstacles=obstacles,
    ) is not None:
        return np.zeros(3)

    # Withdraw along the gripper axis closest to world up. Each part's
    # sweep along this local axis is exactly one expanded rectangular box.
    world_z = pose.rotation[2]
    axis = int(np.argmax(abs(world_z)))
    direction = np.eye(3)[axis] * np.sign(world_z[axis])
    lowest = min(
        pose.origin[2] + world_z @ center - abs(world_z) @ half
        for center, half in gripper_model(pose.gripper).parts.values()
    )
    above = max(0.0, obj.tree.high[2], *(
        other.tree.high[2] + offset[2] for other, offset in obstacles
    ))
    start = (above - lowest + 0.002) / abs(world_z[axis])
    blocked, clear = 0.0, start
    for _ in range(14):
        travel = (blocked + clear) / 2
        safe = pad_compression(
            obj, pose, obj.com, rest_rotation,
            sweep=(start - travel) * direction,
            offset=travel * direction,
            max_compression=0.0,
            obstacles=obstacles,
        )
        if safe is None:
            blocked = travel
        else:
            clear = travel
    return min(start, clear + 0.0003) * direction


def checked_frames(obj, pose, trial, obstacles, *, measure):
    for frame in trial.frames:
        _, pos, quat, up, close = frame
        pads = pad_compression(
            obj, pose, pos, Rotation.from_quat(quat, scalar_first=True).as_matrix(),
            up, close, obstacles=obstacles, measure=measure,
        )
        yield frame, pads


def boxes_hit(obj, centers, rotations, half):
    """Run the existing narrow phase only for boxes whose bounds overlap."""
    extent = np.abs(rotations) @ half.T
    if rotations.ndim == 3:
        extent = extent.transpose(0, 2, 1)
    else:
        extent = extent.T
    tolerance = 1e-12
    candidates = (
        (centers + extent >= obj.tree.low - tolerance)
        & (centers - extent <= obj.tree.high + tolerance)
    ).all(axis=2)
    for frame, part in np.argwhere(candidates):
        basis = rotations[frame] if rotations.ndim == 3 else rotations
        if obj.box_hits(centers[frame, part], basis, half[part]):
            return True
    return False


def motion_outcome(obj, pose, trial, *, obstacles=()):
    if not trial.frames:
        return trial.reason

    # Compress pads only against the target; neighbors see full-size boxes.
    parts = gripper_model(pose.gripper).parts
    _, positions, quats, lifts, slides = zip(*trial.frames, strict=True)
    part_centers = np.array([part[0] for part in parts.values()])
    half = np.array([part[1] for part in parts.values()])
    travel = np.array([[jaw_displacement(name, slide) for name in parts] for slide in slides])
    centers = np.broadcast_to(part_centers, (len(lifts), *part_centers.shape)).copy()
    centers[:, :, 0] += travel

    basis = pose.rotation
    origin = np.broadcast_to(pose.origin, (len(lifts), 3)).copy()
    origin[:, 2] += lifts
    if obstacles:
        world = centers @ basis.T + origin[:, None, :]
        for other, translation in obstacles:
            if boxes_hit(other, world - translation, basis, half):
                return "Motion blocked by solid geometry"

    for part, name in enumerate(parts):
        if name.startswith("pad"):
            depth = MAX_COMPRESSION / 2
            centers[:, part, 0] += depth if name.endswith("_r") else -depth
            half[part, 0] -= depth
    world = centers @ basis.T + origin[:, None, :]
    table_gaps = world[:, :, 2] - abs(basis[2]) @ half.T
    if np.any(table_gaps < -1e-7 - 1e-12):
        return "Motion blocked by solid geometry"
    if np.any(table_gaps <= -1e-7 + 1e-12):
        # Preserve the scalar computation at the support-plane tolerance.
        if any(pads is None for _, pads in checked_frames(obj, pose, trial, obstacles, measure=False)):
            return "Motion blocked by solid geometry"
        return trial.reason

    object_rotations = Rotation.from_quat(quats, scalar_first=True).as_matrix()
    local = obj.com + (world - np.asarray(positions)[:, None, :]) @ object_rotations
    relative = object_rotations.transpose(0, 2, 1) @ basis
    return "Motion blocked by solid geometry" if boxes_hit(obj, local, relative, half) else trial.reason


def playable_frames(obj, pose, trial, *, show_lift=True, obstacles=()):
    safe = []
    lift_started = False
    for frame, pads in checked_frames(obj, pose, trial, obstacles, measure=True):
        phase = frame[0]
        if pads is None:
            return safe, "Motion blocked by solid geometry"
        if show_lift or not lift_started:
            # The solver records each frame before stepping its controls.
            # The first lift frame is the settled pose at the end of closure.
            if phase == "Lifting" and not show_lift:
                frame = ("Closed", *frame[1:])
                lift_started = True
            safe.append((*frame, pads))
    return safe, trial.reason
