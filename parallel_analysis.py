"""Shared CPU workers for reference trials and verified symmetric-gripper heatmaps."""

import copy
import hashlib
import math
import multiprocessing
import os
import pickle
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache

import numpy as np

from analysis import (ERRORS, LEVELS, AngleResult, MapResult, _angles_at,
                      candidate_poses, measure_tolerance, pad_edge_poses, perturb)
from geometry import Surface
from physics import PARTIAL_HOLD, Simulator, hold_credit
from replay import ReplaySimulator, VerifiedAngle


class AnalysisSimulator(Simulator):
    def neighbors(self):
        # Read contact columns once to avoid repeated Python-wrapper access.
        contact = self.data.contact
        active = (contact.efc_address >= 0) & (contact.dist <= .0002)
        neighbors = set()
        blocked = False
        for a, b in contact.geom[active].tolist():
            if ((a == self.table and b in self.gripper_geoms) or
                    (b == self.table and a in self.gripper_geoms)):
                blocked = True
            if a in self.solids:
                neighbors.add(b)
            elif b in self.solids:
                neighbors.add(a)
        return neighbors, blocked or not neighbors.isdisjoint(self.hardware)


def worker_budget():
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(16, available - max(1, available // 5)))


_pool = None
_pool_lock = threading.Lock()


def shared_pool(workers):
    global _pool
    with _pool_lock:
        if _pool is None:
            # Fork a dedicated clean interpreter, never the threaded viewer.
            method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
            _pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(method))
        return _pool


@lru_cache(maxsize=2)
def load_simulator(path):
    # Private, server-created snapshot. Each worker owns its mutable MuJoCo state.
    with open(path, "rb") as stream:
        obj, settings = pickle.load(stream)
    return AnalysisSimulator(obj, settings)


def screen_candidates(path, poses):
    sim = load_simulator(path)
    return [sim.check_open(pose)[0] for pose in poses]


def nominal_candidates(path, points, normals):
    sim = load_simulator(path)
    rows = []
    for point, normal in zip(points, normals, strict=True):
        axes = [(pose, sim.trial(pose).reason) for pose in candidate_poses(point, normal, sim.gripper)]
        if not any(reason == "Held" for _, reason in axes):
            axes.extend((pose, sim.trial(pose).reason) for pose in pad_edge_poses(point, normal, sim.gripper))
        rows.append(axes)
    return rows


def complete_nominal_row(sim, candidates, mm, degrees):
    angles = []
    best = None
    for angle in candidates:
        candidate = competitive_angle(sim, angle.pose, angle.nominal, best, mm, degrees)
        angles.append(candidate)
        if candidate.trials and (best is None or candidate.rank > best.rank):
            best = candidate
        if any(candidate.pose.pad_offset) and candidate.rank == (1., 1., 1.):
            break
    return angles


def verify_gpu_sites(path, jobs, mm, degrees):
    sim = load_simulator(path)
    verified = []
    for row, winner, rivals in jobs:
        if winner is not None:
            # A larger perturbation can pass even if an intermediate one
            # slips. Verify the selected angle's entire scored sequence.
            trials = measure_tolerance(sim, winner.pose, mm, degrees)
            confirmed = AngleResult(winner.pose, winner.nominal, trials)
            if (confirmed.rank == winner.rank
                    and not any(rival_can_win(sim, rival, confirmed, earlier, mm, degrees)
                                for rival, earlier in rivals)):
                verified.append(confirmed)
                continue
        verified.append(complete_nominal_row(sim, row, mm, degrees))
    return verified


DYNAMIC_ERRORS = {
    "No two-pad grasp", "Did not clear table", "Slipped or rotated", PARTIAL_HOLD,
    "Collision during closure", "Collision during lift", "Collision during hold",
}


def rival_can_win(sim, rival, winner, earlier, mm, degrees):
    n = len(LEVELS)
    directions = sorted(range(len(rival.direction_credits)), key=rival.direction_credits.__getitem__)
    # The lowest credited directions constrain this pose's ranking first.
    probes = [i for d in directions for i in range(d*n, (d+1)*n)
              if rival.trials[i] in DYNAMIC_ERRORS]
    for i in probes[:4]:
        credit = hold_credit(sim.trial(perturb(rival.pose, ERRORS[i], mm, degrees)).reason)
        if credit > hold_credit(rival.trials[i]):
            # Use the full reference sequence to preserve exact tie ordering.
            exact = AngleResult(rival.pose, rival.nominal, measure_tolerance(sim, rival.pose, mm, degrees))
            return exact.rank > winner.rank or (earlier and exact.rank == winner.rank)
    return False


def competitive_angle(sim, pose, nominal, best, mm, degrees):
    credit = hold_credit(nominal)
    if not credit:
        return AngleResult(pose, nominal, ())
    if best is None:
        return AngleResult(pose, nominal, measure_tolerance(sim, pose, mm, degrees))

    best_score, best_nominal, best_mean = best.rank
    # Even perfect perturbations cannot improve a worse nominal cap.
    if (credit < best_score or (credit == best_score and credit < best_nominal)
            or (best_score, best_nominal, best_mean) == (1., 1., 1.)):
        return AngleResult(pose, nominal, ())

    n = len(LEVELS)
    direction_count = len(ERRORS) // n
    upper_credits = [float(n)] * direction_count
    trials = [None] * len(ERRORS)
    # Close angles tend to share their weak directions. Start there but store
    # results in the original order so the same trials can be replayed.
    order = sorted(range(direction_count), key=best.direction_credits.__getitem__)
    for direction in order:
        prefix = 0.
        start = direction * n
        for step in range(n):
            index = start + step
            reason = sim.trial(perturb(pose, ERRORS[index], mm, degrees)).reason
            trials[index] = reason
            trial_credit = hold_credit(reason)
            prefix += trial_credit
            upper_credits[direction] = prefix + (n - step - 1 if trial_credit else 0)
            score_bound = min(credit, (credit + min(upper_credits)) / (1 + n))
            if score_bound < best_score - 1e-12:
                return AngleResult(pose, nominal, ())
            if abs(score_bound - best_score) < 1e-12:
                mean_bound = (2 * sum(upper_credits[:6]) + sum(upper_credits[6:])) / (16 * n)
                if credit < best_nominal or (credit == best_nominal and mean_bound < best_mean - 1e-12):
                    return AngleResult(pose, nominal, ())
            if not trial_credit:
                break
    return AngleResult(pose, nominal, tuple(trials))


def fast_angles_at(sim, point, normal, mm, degrees):
    rows = []
    best = None
    for candidates in (candidate_poses, pad_edge_poses):
        for pose in candidates(point, normal, sim.gripper):
            nominal = sim.trial(pose).reason
            angle = competitive_angle(sim, pose, nominal, best, mm, degrees)
            rows.append(angle)
            if angle.trials and (best is None or angle.rank > best.rank):
                best = angle
            if candidates is pad_edge_poses and angle.rank == (1., 1., 1.):
                break
        if any(angle.nominal == "Held" for angle in rows):
            break
    return rows


def analyze_sites(path, points, normals, mm, degrees, defer_details):
    sim = load_simulator(path)
    evaluate = fast_angles_at if defer_details else _angles_at
    return [evaluate(sim, p, n, mm, degrees) for p, n in zip(points, normals, strict=True)]


def run_batches(pool, workers, count, submit, on_progress, *, cancelled=None):
    max_batch = 3 if cancelled is not None else 16
    batch_size = min(max_batch, max(1, math.ceil(count / (8 * workers))))
    inflight = workers if cancelled is not None else workers * 2
    batches = math.ceil(count / batch_size)
    remaining = iter(range(batches))
    pending = {}
    results = [None] * count
    completed = 0
    try:
        while completed < count:
            if cancelled is not None and cancelled():
                raise InterruptedError
            # Bound queued work to share workers and cancel disconnected clients.
            while len(pending) < inflight:
                batch = next(remaining, None)
                if batch is None:
                    break
                indices = slice(batch, count, batches)
                future = submit(indices)
                pending[future] = indices
            finished, _ = wait(pending, timeout=.15 if cancelled is not None else None,
                               return_when=FIRST_COMPLETED)
            if not finished:
                continue
            for future in finished:
                angles = future.result()
                results[pending.pop(future)] = angles
                completed += len(angles)
            if on_progress:
                on_progress(completed, count)
    finally:
        for future in pending:
            future.cancel()
        if pending:
            wait(pending)
    return results


_site_cache = OrderedDict()
_site_lock = threading.Lock()
MAX_CACHED_SITES = 24000


def geometry_fingerprint(obj):
    # Translation into the scene and visual textures never enter the simulation.
    # Rotated collision geometry, force, mass and error thresholds do.
    fingerprint = hashlib.sha256(bytes([int(obj.box)]))
    for mesh in (obj.mesh, *obj.parts):
        for array in (mesh.vertices, mesh.faces):
            fingerprint.update(len(array).to_bytes(8, "little"))
            fingerprint.update(array.tobytes())
    return fingerprint.digest()


def site_cache_key(obj, settings, mm, degrees, defer_details):
    fingerprint = geometry_fingerprint(obj)
    orientation = getattr(obj, "scene_rotation", None)
    if settings.mass_center_shift and orientation is not None:
        fingerprint = hashlib.sha256(fingerprint + orientation.as_matrix().tobytes()).digest()
    return fingerprint, settings, mm, degrees, defer_details


def surface_keys(surface):
    return [row.tobytes() for row in np.column_stack((surface.points, surface.normals))]


def remember_sites(key, sites, angles):
    if len(sites) > MAX_CACHED_SITES:
        return
    with _site_lock:
        known = _site_cache.setdefault(key, {})
        known.update(zip(sites, angles, strict=True))
        _site_cache.move_to_end(key)
        while len(_site_cache) > 1 and sum(map(len, _site_cache.values())) > MAX_CACHED_SITES:
            _site_cache.popitem(last=False)
        if len(known) > MAX_CACHED_SITES:
            _site_cache[key] = dict(zip(sites, angles, strict=True))


def lookup_sites(key, locations):
    with _site_lock:
        known = _site_cache.get(key)
        if known is None:
            return [None] * len(locations)
        _site_cache.move_to_end(key)
        return [known.get(site) for site in locations]


def centered_cache_key(obj, result):
    return ("two-jaw", site_cache_key(obj, result.settings, result.mm, result.degrees, True))


def seed_analysis_cache(obj, result):
    key = site_cache_key(obj, result.settings, result.mm, result.degrees, True)
    reference, centered = [], []
    for site, row in zip(surface_keys(result.surface), result.angles, strict=True):
        chosen = next(((i, a) for i, a in enumerate(row) if isinstance(a, VerifiedAngle)), None)
        if chosen is not None:
            centered.append((site, chosen))
        else:
            reference.append((site, row))
            if getattr(result, "centered_checked", False) and not any(hold_credit(a.nominal) for a in row):
                centered.append((site, ()))
    if reference:
        remember_sites(key, *zip(*reference))
    if centered:
        remember_sites(centered_cache_key(obj, result), *zip(*centered))


def collision_snapshot(obj, settings):
    model = copy.copy(obj)
    model.__dict__.pop("visual_mesh", None)
    original = model.__dict__.pop("original_model", None)
    if original is not None and settings.mass_center_shift:
        model.original_model = copy.copy(original)
        model.original_model.__dict__.pop("visual_mesh", None)
    return model


@lru_cache(maxsize=2)
def load_replay_simulator(path):
    with open(path, "rb") as stream:
        obj, settings = pickle.load(stream)
    return ReplaySimulator(obj, settings)


def recover_sites(path, rows, mm, degrees):
    sim = load_replay_simulator(path)
    return [sim.recover_site(row, mm, degrees) for row in rows]


def complete_surface_map(obj, result, on_progress=None):
    if getattr(result, "centered_checked", False):
        return result

    locations = surface_keys(result.surface)
    failed = [i for i, row in enumerate(result.angles) if not any(hold_credit(a.nominal) for a in row)]
    key = centered_cache_key(obj, result)
    checked = lookup_sites(key, [locations[i] for i in failed])
    missing = [j for j, value in enumerate(checked) if value is None]
    initial = len(locations) - len(missing)
    if on_progress:
        on_progress(initial, len(locations))
    if missing:
        candidates = [result.angles[failed[j]] for j in missing]
        workers = worker_budget()
        if workers == 1 or len(candidates) == 1:
            sim = ReplaySimulator(obj, result.settings)
            new = []
            for row in candidates:
                new.append(sim.recover_site(row, result.mm, result.degrees))
                if on_progress:
                    on_progress(initial + len(new), len(locations))
        else:
            with tempfile.TemporaryDirectory(prefix="grasp-two-jaw-") as directory:
                path = os.path.join(directory, "model.pickle")
                with open(path, "wb") as stream:
                    pickle.dump((collision_snapshot(obj, result.settings), result.settings),
                                stream, protocol=pickle.HIGHEST_PROTOCOL)
                pool = shared_pool(workers)

                def submit(indices):
                    return pool.submit(recover_sites, path, candidates[indices], result.mm, result.degrees)

                def progress(done, _):
                    if on_progress:
                        on_progress(initial + done, len(locations))

                new = run_batches(pool, workers, len(candidates), submit, progress)
        for j, value in zip(missing, new, strict=True):
            checked[j] = value
        remember_sites(key, [locations[i] for i in failed], checked)

    final = copy.copy(result)
    final.angles = result.angles.copy()
    final.centered_checked = True
    final.centered_recovered = 0
    for i, recovered in zip(failed, checked, strict=True):
        if recovered:
            j, angle = recovered
            row = final.angles[i] = result.angles[i].copy()
            row[j] = angle
            final.centered_recovered += 1
    return final


def analyze_parallel(obj, settings, count=96, mm=2.0, degrees=4.0, on_progress=None, *, defer_details=False):
    surface = Surface(obj, count)
    key = site_cache_key(obj, settings, mm, degrees, defer_details)
    keys = surface_keys(surface)
    results = lookup_sites(key, keys)
    missing = [i for i, value in enumerate(results) if value is None]
    reused = len(keys) - len(missing)

    if on_progress:
        on_progress(reused, len(keys))
    if missing:
        def progress(done, total):
            if on_progress:
                on_progress(reused + done, reused + total)

        angles = compute_new_sites(obj, settings, surface.points[missing],
                                   surface.normals[missing], mm, degrees, progress, defer_details)
        for index, value in zip(missing, angles, strict=True):
            results[index] = value
        remember_sites(key, keys, results)
    return MapResult(surface, results, settings, mm, degrees)


def compute_new_sites(obj, settings, points, normals, mm, degrees, on_progress, defer_details):
    global _pool
    workers = worker_budget()
    if workers == 1 or len(points) == 1:
        sim = AnalysisSimulator(obj, settings)
        angles = []
        evaluate = fast_angles_at if defer_details else _angles_at
        for p, n in zip(points, normals, strict=True):
            angles.append(evaluate(sim, p, n, mm, degrees))
            on_progress(len(angles), len(points))
        return angles

    # Transfer collision data once per request; omit textures and pose history.
    model = collision_snapshot(obj, settings)
    with tempfile.TemporaryDirectory(prefix="grasp-analysis-") as directory:
        path = os.path.join(directory, "model.pickle")
        with open(path, "wb") as stream:
            pickle.dump((model, settings), stream, protocol=pickle.HIGHEST_PROTOCOL)
        for attempt in range(2):
            pool = shared_pool(workers)
            try:
                def submit(indices):
                    return pool.submit(analyze_sites, path, points[indices],
                                       normals[indices], mm, degrees, defer_details)

                return run_batches(pool, workers, len(points), submit, on_progress)
            except BrokenProcessPool:
                with _pool_lock:
                    if _pool is pool:
                        _pool = None
                        pool.shutdown(wait=True, cancel_futures=True)
                if attempt:
                    raise


def verified_scene_key(obstacles):
    """Identify the collision context independently of the rendering assets."""
    return tuple(
        (geometry_fingerprint(obj), tuple(offset))
        for obj, offset in obstacles
    )


@lru_cache(maxsize=2)
def load_verified_simulators(path):
    with open(path, "rb") as stream:
        obj, settings, obstacles = pickle.load(stream)
    return ReplaySimulator(obj, settings, obstacles), AnalysisSimulator(obj, settings)


def validate_sites(path, points, normals, mm, degrees):
    sim, reference = load_verified_simulators(path)
    return [sim.evaluate_site(p, n, mm, degrees, reference)
            for p, n in zip(points, normals, strict=True)]


def verified_cache_key(obj, settings, mm, degrees, scene):
    return ("verified-map", site_cache_key(obj, settings, mm, degrees, False), scene)


def analyze_verified(obj, settings, count, mm, degrees, obstacles=(), on_progress=None, *, cancelled=None):
    """Evaluate every generated pose with the exact symmetric replay model."""
    if cancelled is not None and cancelled():
        raise InterruptedError
    surface = Surface(obj, count)
    scene = verified_scene_key(obstacles)
    key = verified_cache_key(obj, settings, mm, degrees, scene)
    locations = surface_keys(surface)
    angles = lookup_sites(key, locations)
    missing = np.flatnonzero([row is None for row in angles])
    reused = len(angles) - len(missing)
    if on_progress:
        on_progress(reused, len(angles))
    if len(missing):
        workers = worker_budget()
        if workers == 1 or len(missing) == 1:
            sim, reference = ReplaySimulator(obj, settings, obstacles), AnalysisSimulator(obj, settings)
            rows = []
            for i in missing:
                rows.append(sim.evaluate_site(surface.points[i], surface.normals[i], mm, degrees, reference))
                if on_progress:
                    on_progress(reused + len(rows), len(angles))
        else:
            with tempfile.TemporaryDirectory(prefix="grasp-verified-") as directory:
                path = os.path.join(directory, "model.pickle")
                snapshots = [(collision_snapshot(other, settings), offset) for other, offset in obstacles]
                with open(path, "wb") as stream:
                    pickle.dump((collision_snapshot(obj, settings), settings, snapshots), stream,
                                protocol=pickle.HIGHEST_PROTOCOL)
                pool = shared_pool(workers)

                def submit(batch):
                    indices = missing[batch]
                    return pool.submit(validate_sites, path, surface.points[indices], surface.normals[indices],
                                       mm, degrees)

                def progress(done, _):
                    if on_progress:
                        on_progress(reused + done, len(angles))

                rows = run_batches(pool, workers, len(missing), submit, progress, cancelled=cancelled)
        for i, row in zip(missing, rows, strict=True):
            angles[i] = row
        remember_sites(key, locations, angles)
    result = MapResult(surface, angles, settings, mm, degrees)
    result.verified_scene = scene
    result.reused_sites = reused
    return result
