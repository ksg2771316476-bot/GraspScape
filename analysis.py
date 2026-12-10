"""Deterministic pose sampling. Each trial begins from the same object pose."""

import math
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from geometry import Pose, Surface
from grippers import STANDARD, gripper_model
from physics import Simulator, hold_credit

DEFAULT_SAMPLES = 6144
SAMPLE_COUNTS = (48, 96, 192, 384, 768, 1536, 3072, DEFAULT_SAMPLES, 12288)

YAW_OFFSETS = (0.0, -4.0, 4.0, -16.0, 16.0, -36.0, 36.0)
# Coordinates are lateral shift, vertical shift, and yaw. Test signs separately.
DIRECTIONS = (
    ("Side −", -1, 0, 0),
    ("Side +", 1, 0, 0),
    ("Height −", 0, -1, 0),
    ("Height +", 0, 1, 0),
    ("Yaw −", 0, 0, -1),
    ("Yaw +", 0, 0, 1),
    ("Side − / yaw −", -1, 0, -1),
    ("Side − / yaw +", -1, 0, 1),
    ("Side + / yaw −", 1, 0, -1),
    ("Side + / yaw +", 1, 0, 1),
)

# Direction-major order is shared by replay, diagnostics and saved trial records.
LEVELS = (1 / 3, 2 / 3, 1.0)
ERRORS = tuple(
    (f"{label} · {step}/3", side * f, height * f, yaw * f)
    for label, side, height, yaw in DIRECTIONS
    for step, f in enumerate(LEVELS, start=1)
)


def perturb(pose, error, mm, degrees):
    _, side, height, yaw = error
    delta = (side * pose.rotation[:, 1] + height * pose.rotation[:, 2]) * (mm * 0.001)
    return Pose(
        pose.point + delta,
        pose.yaw,
        pose.elevation,
        pose.roll,
        yaw * degrees,
        pose.pad_offset,
        pose.gripper,
    )


@dataclass
class AngleResult:
    pose: Pose
    nominal: str
    trials: tuple

    @cached_property
    def steps_held(self):
        """Number of consecutive full or partial holds in each direction."""
        n = len(LEVELS)
        return tuple(
            next((i for i, reason in enumerate(self.trials[start:start + n])
                  if not hold_credit(reason)), n)
            for start in range(0, len(self.trials), n)
        )

    @property
    def margins(self):
        return tuple(steps / len(LEVELS) for steps in self.steps_held)

    @cached_property
    def direction_credits(self):
        n = len(LEVELS)
        return tuple(sum(map(hold_credit, self.trials[start:start + steps])) / n
                     for start, steps in zip(range(0, len(self.trials), n), self.steps_held))

    @cached_property
    def mean_tolerance(self):
        # Each family contributes one quarter to the tie-breaker.
        credits = self.direction_credits
        return (2 * sum(credits[:6]) + sum(credits[6:])) / 16

    @cached_property
    def tolerance(self):
        return min(self.direction_credits, default=0.0)

    @property
    def retention(self):
        nominal = hold_credit(self.nominal)
        # Count the nominal test once alongside each direction's error tests.
        # A pose which slips even at nominal can earn at most half credit.
        return min(nominal, (nominal + len(LEVELS) * self.tolerance) / (1 + len(LEVELS)))

    @property
    def rank(self):
        return (self.retention, hold_credit(self.nominal), self.mean_tolerance)


@dataclass
class MapResult:
    surface: Surface
    angles: list
    settings: object
    mm: float
    degrees: float

    def best(self, site):
        feasible = [a for a in self.angles[site] if hold_credit(a.nominal)]
        return max(feasible, key=lambda a: a.rank, default=None)

    def score(self, site):
        best = self.best(site)
        return 1.0 - best.retention if best else None


def candidate_poses(point, normal, gripper=STANDARD):
    inward = -normal
    lateral = np.linalg.norm(inward[:2])
    az = math.degrees(math.atan2(inward[1], inward[0])) if lateral > 1e-7 else 0.0
    pitch = math.degrees(math.atan2(inward[2], lateral))
    if lateral < 1e-7:
        sign = np.sign(pitch)
        frames = [
            (yaw, sign * angle, 0.0)
            for yaw in (0.0, 90.0, 180.0, 270.0)
            for angle in (90.0, 60.0, 30.0)
        ]
    else:
        frames = [(az + off, 0.0, 0.0) for off in YAW_OFFSETS]
        frames.extend((az, pitch, roll) for roll in (0.0, -80.0, 80.0))
        frames.extend(
            (az, float(np.clip(pitch + tilt, -90.0, 90.0)), roll)
            for tilt in (-25.0, 25.0)
            for roll in (0.0, 60.0)
        )
    for yaw, elev, roll in dict.fromkeys((y % 360.0, e, r) for y, e, r in frames):
        yield Pose(point, yaw, elev, roll, gripper=gripper)


def pad_edge_poses(point, normal, gripper=STANDARD):
    """Pivot the fixed pad about the selected surface site, keeping it on the face."""
    inward = -normal
    horizontal = np.linalg.norm(inward[:2])
    az = math.degrees(math.atan2(inward[1], inward[0])) if horizontal > 1e-7 else 0.0
    pitch = math.degrees(math.atan2(inward[2], horizontal))
    if horizontal < 1e-7:
        frames = ((yaw, np.sign(pitch) * 25, 0) for yaw in (0, 90, 180, 270))
    else:
        frames = (
            (az + yaw, np.clip(pitch + tilt, -90, 90), roll)
            for yaw, tilt, roll in (
                (-18, 0, 0),
                (18, 0, 0),
                (0, -18, 0),
                (0, 18, 0),
                (-32, 12, -45),
                (32, 12, 45),
                (-32, -12, 45),
                (32, -12, -45),
            )
        )
    half = np.asarray(gripper_model(gripper).parts["pad_l"][1][1:])
    if horizontal >= 1e-7:
        # On a flat face the closing axis can stay normal while the pad
        # moves sideways or up/down, e.g. to clear the lip of a spool.
        for side, height in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yield Pose(
                point, az % 360, pitch, pad_offset=(side * half[0], height * half[1]), gripper=gripper
            )
    for yaw, elev, roll in frames:
        pose = Pose(point, float(yaw % 360), float(elev), float(roll), gripper=gripper)
        slope = normal @ pose.rotation[:, 1:]
        # Shift the pad towards the exterior of the local tangent plane.
        # The target stays within its physical 8 x 10 mm contact rectangle.
        pose.pad_offset = tuple(np.where(abs(slope) > 1e-7, np.sign(slope) * half, 0.0))
        if any(pose.pad_offset):
            yield pose


def measure_tolerance(sim, pose, mm, degrees):
    trials = []
    for start in range(0, len(ERRORS), len(LEVELS)):
        passed = True
        for error in ERRORS[start:start + len(LEVELS)]:
            reason = sim.trial(perturb(pose, error, mm, degrees)).reason if passed else None
            trials.append(reason)
            passed = bool(hold_credit(reason))
    return tuple(trials)


def evaluate_pose(sim, pose, mm, degrees):
    reason = sim.trial(pose).reason
    trials = measure_tolerance(sim, pose, mm, degrees) if hold_credit(reason) else ()
    return AngleResult(pose, reason, trials)


def recover_grasp(sim, point, normal, mm, degrees):
    extra = []
    for pose in pad_edge_poses(point, normal, sim.gripper):
        result = evaluate_pose(sim, pose, mm, degrees)
        extra.append(result)
        if result.nominal == "Held" and result.tolerance == 1.0:
            break
    return extra


def _angles_at(sim, point, normal, mm, degrees):
    angles = [
        evaluate_pose(sim, pose, mm, degrees) for pose in candidate_poses(point, normal, sim.gripper)
    ]
    if not any(a.nominal == "Held" for a in angles):
        angles.extend(recover_grasp(sim, point, normal, mm, degrees))
    return angles


def _init_worker(obj, settings):
    global _worker_sim
    _worker_sim = Simulator(obj, settings)


def _batch(args):
    points, normals, mm, degrees = args
    return [_angles_at(_worker_sim, p, n, mm, degrees) for p, n in zip(points, normals)]


def analyze(
    obj, settings, count=96, mm=2.0, degrees=4.0, on_progress=None, *, workers=None
):
    surface = Surface(obj, count)
    n = len(surface.points)
    workers = min(6, os.cpu_count() or 1) if workers is None else workers
    results = []
    if n < 384 or workers <= 1:
        sim = Simulator(obj, settings)
        for p, normal in zip(surface.points, surface.normals):
            results.append(_angles_at(sim, p, normal, mm, degrees))
            if on_progress:
                on_progress(len(results), n)
    else:
        batches = (
            (surface.points[i : i + 24], surface.normals[i : i + 24], mm, degrees)
            for i in range(0, n, 24)
        )
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(obj, settings),
        )
        try:
            for batch in pool.map(_batch, batches):
                results.extend(batch)
                if on_progress:
                    on_progress(len(results), n)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return MapResult(surface, results, settings, mm, degrees)


if __name__ == "__main__":
    from time import perf_counter

    from geometry import demos
    from physics import Settings

    for name, obj in demos().items():
        start = perf_counter()
        out = analyze(obj, Settings())
        print(
            name,
            Counter(out.score(i) for i in range(len(out.angles))),
            round(perf_counter() - start, 2),
            flush=True,
        )
