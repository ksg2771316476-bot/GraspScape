import tempfile
import unittest
from itertools import chain
from pathlib import Path

import numpy as np

from analysis import ERRORS, MapResult, candidate_poses, pad_edge_poses, perturb
from animation import playable_frames
from geometry import Surface
from parallel_analysis import AnalysisSimulator, verified_scene_key
from physics import Settings, hold_credit
from presets import read_verified_map, save_verified_map
from replay import ReplaySimulator, VerifiedAngle
from room_objects import household_objects
from workbench import layout


class VerifiedAnalysisTests(unittest.TestCase):
    def test_every_candidate_is_final_before_replay(self):
        room = household_objects("Bedroom")
        obj = room["Perfume flask"]
        positions, _ = layout(room)
        obstacles = [(other, positions[name] - positions[obj.name])
                     for name, other in room.items() if other is not obj]
        settings = Settings()
        surface = Surface(obj, 192)
        i = 43
        point, normal = surface.points[i], surface.normals[i]
        candidates = list(chain(candidate_poses(point, normal), pad_edge_poses(point, normal)))
        sim = ReplaySimulator(obj, settings, obstacles)
        row = sim.evaluate_site(point, normal, 2.0, 4.0, AnalysisSimulator(obj, settings))
        self.assertEqual(len(row), len(candidates))
        self.assertIsInstance(row[0], VerifiedAngle)
        self.assertEqual(row[0].nominal, "Held")
        self.assertTrue(any(a.nominal != "Held" for a in row))

        replay = ReplaySimulator(obj, settings, obstacles)
        for a in row:
            if isinstance(a, VerifiedAngle):
                pose = a.execution_pose(a.pose)
                self.assertEqual(a.nominal, playable_frames(obj, pose, replay.grasp_trial(pose), obstacles=obstacles)[1])
            if hold_credit(a.nominal):
                self.assertEqual(len(a.trials), len(ERRORS))

        first = row[0]
        for error, expected in zip(ERRORS, first.trials):
            if expected is not None:
                pose = first.execution_pose(perturb(first.pose, error, 2.0, 4.0))
                self.assertEqual(expected, playable_frames(obj, pose, replay.grasp_trial(pose), obstacles=obstacles)[1])

        result = MapResult(surface, [[] for _ in surface.points], settings, 2., 4.)
        result.angles[i] = row
        scene = verified_scene_key(obstacles)
        moved = [(other, offset + np.array([.01, 0, 0])) for other, offset in obstacles]
        self.assertNotEqual(scene, verified_scene_key(moved))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "map.json.gz"
            save_verified_map(path, result)
            loaded = read_verified_map(path, obj, settings, 192, 2., 4., scene)
        self.assertEqual(loaded.score(i), result.score(i))
        np.testing.assert_array_equal(loaded.angles[i][0].gripper.origin, first.gripper.origin)
        self.assertEqual(loaded.angles[i][0].trials, first.trials)
