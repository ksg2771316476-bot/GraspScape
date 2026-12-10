"""Transport a verified grasp and solve opening, free fall and rest on a horizontal support."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from animation import jaw_displacement, pad_compression
from geometry import ObjectModel
from grippers import gripper_model
from replay import ReplayPose, ReplaySimulator


@dataclass
class HeldObject:
    gripper: ReplayPose
    center: np.ndarray
    rotation: Rotation
    slides: tuple
    pads: dict

    def turned(self, obj, turn):
        """Rotate jaws and object as one rigid grasp around the object's mass center."""
        rotation = turn * self.rotation
        axes = turn.as_matrix() @ self.gripper.rotation
        offset = turn.apply(self.gripper.origin - self.center)
        lowest = rotation.apply(obj.mesh.vertices - obj.com)[:, 2].min()
        for name, (local, half) in gripper_model(self.gripper.gripper).parts.items():
            center = np.array(local, dtype=float)
            center[0] += jaw_displacement(name, self.slides)
            lowest = min(lowest, offset[2] + axes[2] @ center - abs(axes[2]) @ half)
        center = self.center.copy()
        center[2] = max(center[2], .005 - lowest)
        return HeldObject(ReplayPose(center + offset, axes, self.gripper.gripper), center, rotation, self.slides, self.pads)


def destination_clear(point, radius, surface, size, objects, locations, active):
    x, y, _ = point
    w, d = size
    if surface == "table":
        if abs(x) + radius > w/2 or abs(y) + radius > d/2:
            return "Choose a spot farther from the table edge."
    elif (y + radius > -d/2 - .075 or abs(x) + radius > max(3., w*3.2)/2
          or y - radius < -.20 - (2.2 + d)/2):
        return "Choose open floor in front of the workbench."
    for name, obj in objects.items():
        if name == active or abs(locations[name][2] - point[2]) > .01:
            continue
        offset = abs(locations[name][:2] - point[:2]) - obj.mesh.extents[:2]/2
        if np.linalg.norm(np.maximum(offset, 0)) < radius + .10:
            return "Leave more room between this spot and the other workpieces."
    return None


def suggested_spots(obj, surface, center, size, objects, locations):
    """Spread up to three selectable landing spots across the visible support."""
    radius = np.linalg.norm(obj.mesh.vertices - obj.com, axis=1).max()
    span = np.asarray(size) * .42 if surface == "table" else np.array([.23, .14])
    candidates = []
    for x in np.linspace(-span[0], span[0], 13):
        for y in np.linspace(-span[1], span[1], 9):
            point = center + [x, y, 0.]
            if destination_clear(point, radius, surface, size, objects, locations, obj.name) is None:
                candidates.append(point)
    spots = []
    for xy in ((0, 0), (-.8, .4), (.8, -.4)):
        if not candidates:
            break
        target = center + np.r_[span * xy, 0.]
        closest = min(candidates, key=lambda p: np.linalg.norm(p - target))
        spots.append(closest)
        candidates = [p for p in candidates if np.linalg.norm(p - closest) > max(.08, 2 * radius)]
    return spots


def release_start(obj, held, tilt, *, directly_below=False):
    turn = Rotation.from_rotvec(held.gripper.rotation[:, 0] * np.deg2rad(tilt))
    rotation = turn * held.rotation
    relative = turn.apply(held.gripper.origin - held.center)
    jaw_axes = turn.as_matrix() @ held.gripper.rotation
    lowest = rotation.apply(obj.mesh.vertices - obj.com)[:, 2].min()
    tool = gripper_model(held.gripper.gripper)
    for name, (center, half) in tool.parts.items():
        # Bound the full opening sweep, including either jaw at its closed limit.
        for shift in (0., jaw_displacement(name, (tool.gap / 2, tool.gap / 2))):
            v = np.array(center) + [shift, 0, 0]
            lowest = min(lowest, relative[2] + jaw_axes[2] @ v - abs(jaw_axes[2]) @ half)
    if directly_below:
        center = held.center.copy()
        center[2] = min(center[2], .008 - lowest)
    else:
        center = np.array([0., 0., .035 - lowest])
    return center, rotation, ReplayPose(center + relative, jaw_axes, held.gripper.gripper)


def release_and_settle(obj, settings, held, tilt, neighbors, *, start=None):
    center, rotation, grip = release_start(obj, held, tilt) if start is None else start
    sim = ReplaySimulator(obj, settings, neighbors)
    m, data = sim.model, sim.data
    joint = m.body("object").jntadr[0]
    q = m.jnt_qposadr[joint]
    v = m.jnt_dofadr[joint]
    data.qpos[q:q+3] = center
    data.qpos[q+3:q+7] = rotation.as_quat(scalar_first=True)
    data.joint("close_left").qpos[0], data.joint("close").qpos[0] = held.slides
    data.mocap_pos[0] = grip.origin
    data.mocap_quat[0] = Rotation.from_matrix(grip.rotation).as_quat(scalar_first=True)
    m.jnt_axis[m.joint("lift").id] = grip.rotation[2]
    mj.mj_forward(m, data)
    return grip, _settle_frames(sim, v)


def failed_release_frames(obj, settings, held, neighbors):
    # Start at the last collision-free replay frame. Keep the object free
    # while opening the jaws and moving the gripper away.
    start = (held.center, held.rotation, held.gripper)
    grip, landing = release_and_settle(obj, settings, held, 0., neighbors, start=start)
    frames = []
    for pos, quat, lift, slides in landing:
        pads = pad_compression(
            obj, grip, pos, Rotation.from_quat(quat, scalar_first=True).as_matrix(),
            lift, slides, obstacles=neighbors,
        )
        if pads is None:
            raise ValueError("No collision-free way to open and withdraw from the last pose.")
        frames.append(("Releasing", pos, quat, lift, slides, pads))
    return grip, frames


def free_drop(obj, settings, height, neighbors, rotation):
    """Release a manually positioned free body; the physical jaws are parked off scene."""
    sim = ReplaySimulator(obj, settings, neighbors)
    m, data = sim.model, sim.data
    joint = m.body("object").jntadr[0]
    q = m.jnt_qposadr[joint]
    lowest = rotation.apply(obj.mesh.vertices)[:, 2].min()
    data.qpos[q:q + 3] = rotation.apply(obj.com) + [0., 0., height - lowest]
    data.qpos[q+3:q+7] = rotation.as_quat(scalar_first=True)
    data.mocap_pos[0] = [4., 4., 4.]
    mj.mj_forward(m, data)
    return _settle_frames(sim, m.jnt_dofadr[joint])


def _settle_frames(sim, v):
    m, data = sim.model, sim.data
    frames = []
    quiet = 0
    for i in range(500):
        data.ctrl[1] = 0  # Both jaws open under force control.
        data.ctrl[0] = .06 * np.clip((i-7)/24, 0, 1)
        mj.mj_step(m, data, nstep=5)
        mj.mj_forward(m, data)
        near, blocked = sim.neighbors()
        if blocked:
            raise ValueError("Release path is obstructed. Try another tilt or landing spot.")
        pos, quat = data.xpos[sim.body].copy(), data.xquat[sim.body].copy()
        if i % 2 == 0:
            frames.append((pos, quat, float(data.qpos[sim.lift]), sim.recorded_closure()))
        resting = (sim.table in near and not (near & sim.pads)
                   and np.linalg.norm(data.qvel[v:v+3]) < .001
                   and np.linalg.norm(data.qvel[v+3:v+6]) < .025)
        quiet = quiet + 1 if resting else 0
        if quiet >= 22:  # 220 ms continuously supported and nearly stationary.
            frames.append((pos, quat, float(data.qpos[sim.lift]), sim.recorded_closure()))
            return frames
    raise ValueError("Object did not settle. Try another orientation or spot.")


def landed_model(obj, center, quat, destination):
    rotation = Rotation.from_quat(quat, scalar_first=True)
    transform = np.eye(4)
    transform[:3,:3] = rotation.as_matrix()
    transform[:3,3] = center - rotation.apply(obj.com)
    mesh = obj.mesh.copy().apply_transform(transform)
    parts = [p.copy().apply_transform(transform) for p in obj.parts]
    location = destination.copy()
    location[:2] += mesh.bounds[:, :2].mean(axis=0)
    settled = ObjectModel(obj.name, mesh, parts)
    # Each placement bakes a new rotation into the mesh. Keep the scene's
    # original model and orientation so reset also works after repeated drops.
    settled.original_model = getattr(obj, "original_model", obj)
    settled.scene_rotation = rotation * getattr(obj, "scene_rotation", Rotation.identity())
    if hasattr(obj, "visual_mesh"):
        shift = [-(location[0]-destination[0]), -(location[1]-destination[1]), -mesh.bounds[0,2]]
        settled.visual_mesh = obj.visual_mesh.copy().apply_transform(transform).apply_translation(shift)
    return settled, location
