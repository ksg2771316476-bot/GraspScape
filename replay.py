"""Replay a tested grasp with a centered, mechanically coupled parallel gripper."""

import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, replace
from itertools import chain, product

import numpy as np
from scipy.spatial.transform import Rotation

from animation import approach, motion_outcome, pad_compression, playable_frames
from geometry import initial_check
from grippers import STANDARD, gripper_model
from physics import NORMAL_LIFT_TRAVEL, PARTIAL_HOLD, Simulator, Trial, hold_credit, numbers, settled_between_pads
from analysis import ERRORS, LEVELS, AngleResult, candidate_poses, pad_edge_poses, perturb


CLOSURE_COLLISION = "Collision during closure"
MIN_SUPPORT_GAP = .001
MIN_EXTENDED_LIFT_TRAVEL = .100
PAD_CONTACT_WINDOW = .032


@dataclass
class Obstruction:
    part: str
    obstacle: str
    point: np.ndarray


@dataclass
class RecordedTrial(Trial):
    obstruction: Obstruction | None = None
    clearance: float | None = None
    support_gap: float | None = None
    extended_lift: bool = False
    motion_result: tuple | None = None


@dataclass
class ReplayPose:
    origin: np.ndarray
    rotation: np.ndarray
    gripper: str = STANDARD


@dataclass
class VerifiedAngle(AngleResult):
    gripper: ReplayPose

    def execution_pose(self, anchor):
        if anchor is self.pose:
            return self.gripper
        # Preserve the calibrated placement relative to the selected surface
        # point. Apply error offsets without re-centering to erase them.
        local = self.pose.rotation.T @ (self.gripper.origin - self.pose.point)
        return ReplayPose(anchor.point + anchor.rotation @ local, anchor.rotation, self.gripper.gripper)


def footprint_span(tri, half):
    # The clipped triangle's extremes occur at a vertex, an edge/side
    # intersection, or a corner of the pad footprint inside the triangle.
    uv = tri[:, :, 1:]
    near = ((uv.min(axis=1) <= half) & (uv.max(axis=1) >= -half)).all(axis=1)
    tri = tri[near]
    if not len(tri):
        return None
    uv = tri[:, :, 1:]
    positions = [tri[:, :, 0][(abs(uv) <= half).all(axis=2)]]
    next_vertex = np.roll(tri, -1, axis=1)
    delta = next_vertex - tri
    for axis in (1, 2):
        other = 3 - axis
        for bound in (-half[axis - 1], half[axis - 1]):
            edge = (tri[:, :, axis] < bound) != (next_vertex[:, :, axis] < bound)
            a, d = tri[edge], delta[edge]
            t = (bound - a[:, axis]) / d[:, axis]
            inside = abs(a[:, other] + t * d[:, other]) <= half[other - 1] + 1e-12
            positions.append((a[:, 0] + t * d[:, 0])[inside])

    a, b, c = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1]
    valid = abs(det) > 1e-16
    a, b, c, det = a[valid], b[valid], c[valid], det[valid]
    for y, z in product((-half[0], half[0]), (-half[1], half[1])):
        dy, dz = y - a[:, 1], z - a[:, 2]
        u = (dy * c[:, 2] - dz * c[:, 1]) / det
        v = (dz * b[:, 1] - dy * b[:, 2]) / det
        inside = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
        positions.append((a[:, 0] + u * b[:, 0] + v * c[:, 0])[inside])
    x = np.concatenate(positions)
    return (x.min(), x.max()) if len(x) else None


def pad_span(obj, pose):
    local = (obj.tri - pose.origin) @ pose.rotation
    return footprint_span(local, np.asarray(gripper_model(pose.gripper).parts["pad_l"][1][1:]))


def open_centered_pose(obj, pose):
    rotation = pose.rotation
    origin = pose.origin
    span = pad_span(obj, pose)
    if span is None:
        return None, "No object between pads"
    lo, hi = span
    gap = gripper_model(pose.gripper).gap
    if hi - lo > gap + 1e-12:
        return None, "Opening too narrow"
    centered = ReplayPose(origin + rotation[:, 0] * ((lo + hi - gap) / 2), rotation, pose.gripper)
    if pad_compression(obj, centered, obj.com, np.eye(3)) is None:
        return None, "Centered open gripper is obstructed"
    return centered, None


def centered_pose(obj, pose):
    # The reference placement may overlap, yet the centered gripper can fit.
    reference_reason, contacts = initial_check(obj, pose)
    centered, reason = open_centered_pose(obj, pose)
    if reason == "No object between pads" and reference_reason is not None:
        reason = reference_reason
    return centered, reason, contacts


class TracedSimulator(Simulator):
    """Read the contact that stopped a recorded trial for the replay UI."""

    obstacle_names = {}

    def obstruction(self):
        nearest = None
        minimum_distance = np.inf
        for contact in self.data.contact:
            if contact.efc_address < 0 or contact.dist > 0.0002 or contact.dist >= minimum_distance:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            for part, other in ((a, b), (b, a)):
                if other == self.table and part in self.gripper_geoms:
                    obstacle = "Support surface"
                elif other in self.solids and part in self.hardware:
                    obstacle = "Target object"
                elif other in self.obstacle_names and (part in self.gripper_geoms or part in self.solids):
                    obstacle = self.obstacle_names[other]
                else:
                    continue
                name = self.model.geom(part).name if part in self.gripper_geoms else "target"
                nearest = Obstruction(name, obstacle, contact.pos.copy())
                minimum_distance = float(contact.dist)
                break
        return nearest

    def trial(self, pose, record=False):
        result = super().trial(pose, record)
        obstruction = None
        if record and result.reason.startswith("Collision during"):
            obstruction = self.obstruction()
        return RecordedTrial(**vars(result), obstruction=obstruction)


class ReplaySimulator(TracedSimulator):
    def __init__(self, obj, settings, obstacles=()):
        self.obstacles = obstacles
        self.hold_samples = None
        self.support_vertices = obj.mesh.vertices - obj.com
        # A corner can swing about the pads by up to the mesh's diagonal.
        self.lift_limit = max(MIN_EXTENDED_LIFT_TRAVEL, float(np.linalg.norm(obj.mesh.extents)) + .015)
        super().__init__(obj, settings)
        self.obstacle_names = {
            self.model.geom(f"obstacle_{i}_{j}").id: neighbor.name
            for i, (neighbor, _) in enumerate(obstacles)
            for j in range(len(neighbor.parts))
        }

    def configure_gripper(self, xml):
        # Other workpieces stay at their own stations during this target's replay.
        assets, world = xml.find("asset"), xml.find("worldbody")
        for i, (neighbor, offset) in enumerate(self.obstacles):
            for j, part in enumerate(neighbor.parts):
                name = f"obstacle_{i}_{j}"
                ET.SubElement(assets, "mesh", name=name, vertex=numbers(part.vertices.ravel()),
                              face=" ".join(map(str, part.faces.ravel())))
                ET.SubElement(world, "geom", name=name, type="mesh", mesh=name, pos=numbers(offset))
        carriage = xml.find(".//body[@name='carriage']")
        left = ET.SubElement(carriage, "body", name="moving_left")
        right_joint = carriage.find(".//joint[@name='close']")
        travel = numbers([0, self.gap / 2 - .0001])
        right_joint.set("range", travel)
        ET.SubElement(
            left,
            "joint",
            name="close_left",
            type="slide",
            axis="1 0 0",
            limited="true",
            range=travel,
            damping="1.2",
        )
        for geom in list(carriage.findall("geom")):
            if geom.get("name").endswith("_l"):
                carriage.remove(geom)
                left.append(geom)
        # A single actuator closes the total gap. A joint equality couples
        # the opposed slides, leaving the palm fixed on the grasp centerline.
        equality = ET.SubElement(xml, "equality")
        ET.SubElement(
            equality,
            "joint",
            joint1="close_left",
            joint2="close",
            polycoef="0 1 0 0 0",
            solref="0.004 1",
            solimp=".999 .9999 .001",
        )
        tendon = ET.SubElement(ET.SubElement(xml, "tendon"), "fixed", name="jaw_travel")
        for name in ("close_left", "close"):
            ET.SubElement(tendon, "joint", joint=name, coef="1")
        squeeze = xml.find(".//position[@name='squeeze']")
        del squeeze.attrib["joint"]
        squeeze.set("tendon", "jaw_travel")

    def grasp_trial(self, gripper):
        offset, _ = approach(self.obj, gripper, obstacles=self.obstacles, measure=False)
        if not np.any(offset):
            return RecordedTrial("No clear approach found")
        return self.trial(gripper, record=True)

    def outcome(self, pose, trial):
        cached = trial.motion_result
        if cached is not None and cached[0] is pose:
            return cached[1]
        outcome = motion_outcome(self.obj, pose, trial, obstacles=self.obstacles)
        trial.motion_result = pose, outcome
        return outcome

    def score_placement(self, anchor, gripper, nominal, mm, degrees):
        angle = VerifiedAngle(anchor, nominal, (), gripper)
        if hold_credit(nominal):
            trials = []
            for start in range(0, len(ERRORS), len(LEVELS)):
                retained = True
                for error in ERRORS[start:start + len(LEVELS)]:
                    pose = angle.execution_pose(perturb(anchor, error, mm, degrees))
                    reason = self.outcome(pose, self.grasp_trial(pose)) if retained else None
                    trials.append(reason)
                    retained = bool(hold_credit(reason))
            angle.trials = tuple(trials)
        return angle

    def verify_angle(self, anchor, gripper, mm, degrees):
        nominal = self.outcome(gripper, self.grasp_trial(gripper))
        if hold_credit(nominal):
            return self.score_placement(anchor, gripper, nominal, mm, degrees)
        return None

    def evaluate_site(self, point, normal, mm, degrees, reference):
        angles = []
        for anchor in chain(candidate_poses(point, normal, self.gripper),
                            pad_edge_poses(point, normal, self.gripper)):
            # Search pad offsets before publishing the map result.
            pose, trial, _ = self.trial_at(
                anchor, reference_blocked=lambda: reference.trial(anchor).reason == CLOSURE_COLLISION,
            )
            if pose is None:
                angles.append(AngleResult(anchor, trial.reason, ()))
            else:
                angles.append(self.score_placement(anchor, pose, self.outcome(pose, trial), mm, degrees))
        return angles

    def centered_trial(self, anchor):
        pose, reason = open_centered_pose(self.obj, anchor)
        if pose is None:
            reference_reason, contacts = initial_check(self.obj, anchor)
            if reason == "No object between pads" and reference_reason is not None:
                reason = reference_reason
            return None, RecordedTrial(reason, contacts)
        trial = self.grasp_trial(pose)
        return (pose if trial.frames else None), trial

    def trial_at(self, anchor, *, reference_blocked=False):
        pose, trial = self.centered_trial(anchor)
        baseline_credit = hold_credit(trial.reason)
        if baseline_credit:
            outcome = self.outcome(pose, trial)
            baseline_credit = hold_credit(outcome)
        if baseline_credit:
            return pose, trial, None
        if trial.reason != CLOSURE_COLLISION:
            # A neighbor can block the standard placement while a pad offset
            # leaves enough room for both moving fingers.
            if trial.reason != "Collision with neighboring object" and not (
                reference_blocked() if callable(reference_blocked) else reference_blocked
            ):
                return pose, trial, None

        # Keep the approach angle and selected surface point. Move the
        # fingertips across that point, within the usable contact rectangle.
        original = np.asarray(anchor.pad_offset)
        half = np.asarray(gripper_model(self.gripper).parts["pad_l"][1][1:])
        offsets = [(0.0, 0.0)]
        for fraction in (0.5, 0.95):
            offsets.extend(
                tuple(fraction * half * [side, height])
                for side, height in product((0, -1, 1), repeat=2)
                if side or height
            )
        best = pose, trial, None
        for offset in sorted(offsets, key=lambda value: np.linalg.norm(value - original)):
            if np.array_equal(offset, original):
                continue
            retry, attempt = self.centered_trial(replace(anchor, pad_offset=offset))
            if hold_credit(attempt.reason):
                outcome = self.outcome(retry, attempt)
                if outcome == "Held":
                    return retry, attempt, np.asarray(offset) - original
                if outcome == PARTIAL_HOLD and best[2] is None:
                    best = retry, attempt, np.asarray(offset) - original
        return best

    def recover_site(self, row, mm, degrees):
        """Find a playable symmetric grasp when the reference set held nothing."""
        deferred = []
        partial = None
        for i, reference in enumerate(row):
            anchor = reference.pose
            pose, _ = open_centered_pose(self.obj, anchor)
            reason = self.trial(pose).reason if pose is not None else None
            if reason == CLOSURE_COLLISION or reference.nominal == CLOSURE_COLLISION:
                deferred.append(i)
            if hold_credit(reason):
                if reason == PARTIAL_HOLD and partial is not None:
                    continue
                verified = self.verify_angle(anchor, pose, mm, degrees)
                if verified is not None:
                    if verified.nominal == "Held":
                        return i, verified
                    partial = i, verified
        if partial is not None:
            return partial

        for i in deferred:
            anchor = row[i].pose
            pose, trial, shift = self.trial_at(anchor, reference_blocked=True)
            if shift is None or not hold_credit(trial.reason):
                continue
            verified = self.verify_angle(anchor, pose, mm, degrees)
            if verified is not None:
                return i, verified
        return ()

    def grasp_contact(self, point, normal):
        """Check the clicked point directly without computing a surface map."""
        best = (None, RecordedTrial("No tested pose held"))
        for candidate in chain(candidate_poses(point, normal, self.gripper), pad_edge_poses(point, normal, self.gripper)):
            pose, trial = self.centered_trial(candidate)
            if pose is None:
                if best[0] is None:
                    best = (None, trial)
                continue
            if hold_credit(trial.reason):
                _, trial.reason = playable_frames(self.obj, pose, trial, obstacles=self.obstacles)
                if trial.reason == "Held":
                    return pose, trial
            rank = (hold_credit(trial.reason), len(trial.frames))
            previous_rank = (hold_credit(best[1].reason), len(best[1].frames))
            if best[0] is None or rank > previous_rank:
                best = (pose, trial)
        return best

    def bottom_clearance(self):
        # Every vertex, including a tilted corner, must clear the support.
        row = self.data.xmat[self.body, 6:]
        return float((self.support_vertices @ row).min() + self.data.xpos[self.body, 2])

    def clears_support(self, contacts):
        return self.table not in contacts and self.bottom_clearance() >= MIN_SUPPORT_GAP

    def lift_target(self, contacts):
        recent_contact = self.data.time - self.last_pad_contact <= PAD_CONTACT_WINDOW
        self.extending_lift = recent_contact and not self.clears_support(contacts)
        return self.lift_limit if self.extending_lift else NORMAL_LIFT_TRAVEL

    def neighbors(self):
        # Scan the active contact pairs once, including neighboring workpieces.
        rows = self.data.contact
        active = (rows.efc_address >= 0) & (rows.dist <= .0002)
        contacts, blocked = set(), False
        for a, b in rows.geom[active].tolist():
            if ((a == self.table and b in self.gripper_geoms)
                    or (b == self.table and a in self.gripper_geoms)):
                blocked = True
            if a in self.solids:
                contacts.add(b)
            elif b in self.solids:
                contacts.add(a)
            if ((a in self.obstacle_names and (b in self.solids or b in self.gripper_geoms))
                    or (b in self.obstacle_names and (a in self.solids or a in self.gripper_geoms))):
                blocked = self.hit_neighbor = True
        blocked = blocked or not contacts.isdisjoint(self.hardware)
        if self.hold_samples is not None and contacts & self.pads:
            self.last_pad_contact = float(self.data.time)
        if self.hold_samples is not None and self.data.ctrl[0] >= NORMAL_LIFT_TRAVEL:
            if not blocked and self.table not in contacts and self.pads.issubset(contacts):
                position = self.data.xpos[self.body].copy()
                relative = position - [0., 0., self.data.qpos[self.lift]]
                self.hold_samples.append((relative, self.data.xquat[self.body].copy(), self.bottom_clearance()))
            else:
                self.hold_samples.clear()
        return contacts, blocked

    def trial(self, pose, record=False):
        self.hit_neighbor = False
        self.extending_lift = False
        self.last_pad_contact = -np.inf
        self.hold_samples = deque(maxlen=4)
        try:
            result = super().trial(pose, record)
            if self.hit_neighbor:
                result.reason = "Collision with neighboring object"
            if result.reason in ("Held", PARTIAL_HOLD, "Did not clear table", "Slipped or rotated"):
                result.support_gap = self.bottom_clearance()
                self.confirm_suspension(result)
            result.extended_lift = self.extending_lift
            return result
        finally:
            self.hold_samples = None

    def confirm_suspension(self, trial):
        # Require sustained suspension across the final four observations.
        history = [(position, quat) for position, quat, _ in self.hold_samples]
        clearance = min((gap for _, _, gap in self.hold_samples), default=0.)
        settled = clearance >= MIN_SUPPORT_GAP and settled_between_pads(history)
        previous = trial.reason
        if settled:
            trial.clearance = clearance
            if previous == "Did not clear table":
                trial.reason = PARTIAL_HOLD
        elif hold_credit(previous):
            trial.reason = "Slipped or rotated"
        if trial.frames and trial.reason != previous:
            phase = trial.reason if hold_credit(trial.reason) else "Failed"
            trial.frames[-1] = (phase, *trial.frames[-1][1:])

    def check_open(self, pose):
        rest_rotation = np.eye(3)
        if pad_compression(
            self.obj, pose, self.obj.com, rest_rotation, obstacles=self.obstacles,
        ) is None:
            if self.obstacles and pad_compression(self.obj, pose, self.obj.com, rest_rotation) is not None:
                return "Collision with neighboring object", None
            return "Centered open gripper is obstructed", None
        return None, None

    def recorded_closure(self):
        return float(self.data.joint("close_left").qpos[0]), super().recorded_closure()
