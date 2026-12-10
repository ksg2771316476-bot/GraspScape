"""Compact, reproducible maps for the built-in examples at their default settings."""

import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import scipy
import trimesh

from analysis import DEFAULT_SAMPLES, AngleResult, MapResult
from geometry import Pose, Surface, demos
from physics import Settings
from replay import ReplayPose, VerifiedAngle

ROOT = Path(__file__).resolve().parent
CENTERED_VERSION = 2


def _signature(obj, count=DEFAULT_SAMPLES):
    key = hashlib.sha256()
    for m in [obj.mesh, *obj.parts]:
        key.update(m.vertices.tobytes())
        key.update(m.faces.tobytes())
    for name in ("geometry.py", "physics.py", "analysis.py"):
        key.update((ROOT / name).read_bytes())
    key.update(
        str(
            (
                count,
                Settings(),
                mujoco.__version__,
                np.__version__,
                scipy.__version__,
                trimesh.__version__,
            )
        ).encode()
    )
    return key.hexdigest()


def _path(obj):
    return ROOT / "demo_maps" / (obj.name.lower().replace(" ", "_") + ".json.gz")


def density_path(path, count):
    name = path.name.removesuffix(".json.gz")
    return path.with_name(f"{name}.{count}.json.gz")


def read_preset(obj, count=DEFAULT_SAMPLES):
    path = _path(obj)
    variant = density_path(path, count)
    if variant.is_file():
        path = variant
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if data["signature"] != _signature(obj, count):
        return None
    surface = Surface(obj, count)
    if not np.array_equal(data["sites"], surface.sample_faces):
        return None
    def decode(point, record):
        frame, nominal, trials, *origin = record
        anchor = Pose(point, *frame[:3], pad_offset=tuple(frame[3:]))
        if origin:
            gripper = ReplayPose(np.asarray(origin[0]), anchor.rotation)
            return VerifiedAngle(anchor, nominal, tuple(trials), gripper)
        return AngleResult(anchor, nominal, tuple(trials))

    centered = data.get("centered_version", 0)
    if centered not in (0, 1, CENTERED_VERSION):
        return None
    angles = [
        [decode(point, row) for row in site]
        for point, site in zip(surface.points, data["angles"], strict=True)
    ]
    result = MapResult(surface, angles, Settings(), 2.0, 4.0)
    result.centered_checked = centered == CENTERED_VERSION
    result.centered_recovered = sum(any(isinstance(a, VerifiedAngle) for a in row) for row in angles)
    return result


def save_preset(obj, result, *, variant=False):
    path = _path(obj)
    if variant:
        path = density_path(path, len(result.angles))
    path.parent.mkdir(exist_ok=True)

    def encode(angle):
        pose = angle.pose
        record = [(pose.yaw, pose.elevation, pose.roll, *pose.pad_offset), angle.nominal, angle.trials]
        if isinstance(angle, VerifiedAngle):
            record.append(angle.gripper.origin.tolist())
        return record

    data = {
        "signature": _signature(obj, len(result.angles)),
        "sites": result.surface.sample_faces.tolist(),
        "angles": [[encode(a) for a in site] for site in result.angles],
    }
    if getattr(result, "centered_checked", False):
        data["centered_version"] = CENTERED_VERSION
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(
                gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
            )
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    from time import perf_counter

    from parallel_analysis import analyze_parallel, complete_surface_map
    from supplies import PREVIEW_SITES, cabinet_supplies

    supplies = cabinet_supplies()
    for name, obj in (demos() | supplies).items():
        count = PREVIEW_SITES if name in supplies else DEFAULT_SAMPLES
        baseline = read_preset(obj, count)
        if baseline is not None and baseline.centered_checked:
            continue
        start = perf_counter()
        print("Simulating", name, flush=True)
        if baseline is None:
            baseline = analyze_parallel(obj, Settings(), count, defer_details=True)
        result = complete_surface_map(obj, baseline)
        save_preset(obj, result)
        held = sum(result.best(i) is not None for i in range(len(result.angles)))
        print(
            name,
            held,
            "/",
            len(result.angles),
            round(perf_counter() - start, 1),
            "s",
            flush=True,
        )


VERIFIED_MAPS = ROOT / ".runtime" / "verified-maps"


def verified_map_path(obj, settings, count, mm, degrees, scene):
    from parallel_analysis import verified_cache_key

    key = hashlib.sha256()
    for name in ("analysis.py", "animation.py", "geometry.py", "physics.py", "replay.py", "grippers.py", "parallel_analysis.py"):
        key.update((ROOT / name).read_bytes())
    for urdf in sorted((ROOT / "assets" / "grippers").glob("*.urdf")):
        key.update(urdf.read_bytes())
    cache_key = verified_cache_key(obj, settings, mm, degrees, scene)
    key.update(repr((cache_key, count, mujoco.__version__, np.__version__, scipy.__version__, trimesh.__version__)).encode())
    return VERIFIED_MAPS / (key.hexdigest() + ".json.gz")


def read_verified_map(path, obj, settings, count, mm, degrees, scene):
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            data = json.load(file)
        surface = Surface(obj, count)
        if not np.array_equal(data["sites"], surface.sample_faces):
            return None
        angles = []
        for point, row in zip(surface.points, data["angles"], strict=True):
            decoded = []
            for frame, nominal, trials, origin in row:
                anchor = Pose(point, *frame[:3], pad_offset=tuple(frame[3:]), gripper=settings.gripper)
                if origin is None:
                    decoded.append(AngleResult(anchor, nominal, tuple(trials)))
                else:
                    gripper = ReplayPose(np.asarray(origin), anchor.rotation, settings.gripper)
                    decoded.append(VerifiedAngle(anchor, nominal, tuple(trials), gripper))
            angles.append(decoded)
        result = MapResult(surface, angles, settings, mm, degrees)
        result.verified_scene = scene
        result.reused_sites = len(angles)
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return None


def save_verified_map(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"sites": result.surface.sample_faces.tolist(), "angles": []}
    for row in result.angles:
        data["angles"].append([
            ([a.pose.yaw, a.pose.elevation, a.pose.roll, *a.pose.pad_offset], a.nominal, a.trials,
             a.gripper.origin.tolist() if isinstance(a, VerifiedAngle) else None)
            for a in row
        ])
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
