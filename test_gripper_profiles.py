import unittest

import numpy as np
import trimesh

from analysis import candidate_poses, perturb, ERRORS
from animation import playable_frames
from geometry import ObjectModel, Pose, Surface, demos, initial_check
from grippers import FRANKA, GRIPPERS, PIPER, ROBOTIQ, STANDARD, WSG, gripper_model
from parallel_analysis import site_cache_key
from physics import Settings
from replay import ReplaySimulator
from room_objects import household_objects


class GripperProfileTests(unittest.TestCase):
    def test_all_profiles_use_their_opening_and_can_lift_the_fixture(self):
        obj = demos()["Block"]
        for name, width in zip(GRIPPERS, (.080, .080, .085, .110, .070), strict=True):
            with self.subTest(gripper=name):
                tool = gripper_model(name)
                self.assertAlmostEqual(tool.gap, width)
                for part, inside in (("pad_l", 0.), ("pad_r", width)):
                    center, half = tool.parts[part]
                    self.assertAlmostEqual(center[0] + half[0] * (1 if part == "pad_l" else -1), inside)
                sim = ReplaySimulator(obj, Settings(gripper=name))
                for joint in ("close", "close_left"):
                    self.assertAlmostEqual(sim.model.joint(joint).range[1], width / 2 - .0001)
                pose, trial = sim.centered_trial(Pose(np.array([-.026, 0, .0225]), 0., gripper=name))
                self.assertEqual(playable_frames(obj, pose, trial)[1], "Held")
        self.assertNotEqual(gripper_model(FRANKA).parts["pad_l"], gripper_model(ROBOTIQ).parts["pad_l"])

    def test_notebook_width_is_evaluated_with_the_selected_gripper(self):
        obj = household_objects("Bedroom")["Pocket notebook"]
        s = Surface(obj, 384)
        short_edge = s.points[341], s.normals[341]
        original = next(candidate_poses(*short_edge, STANDARD))
        wide = next(candidate_poses(*short_edge, WSG))
        self.assertEqual(initial_check(obj, original)[0], "Opening too narrow")
        self.assertIsNone(initial_check(obj, wide)[0])
        sim = ReplaySimulator(obj, Settings(gripper=WSG))
        grip, trial = sim.centered_trial(wide)
        frames, outcome = playable_frames(obj, grip, trial)
        self.assertEqual(outcome, "Held")
        self.assertGreater(frames[-1][1][2] - obj.com[2], .032)
        self.assertEqual(perturb(wide, ERRORS[0], 2., 4.).gripper, WSG)
        self.assertNotEqual(
            site_cache_key(obj, Settings(), 2., 4., True),
            site_cache_key(obj, Settings(gripper=WSG), 2., 4., True),
        )

    def test_piper_rejects_a_width_that_fits_the_standard_gripper(self):
        obj = ObjectModel("75 mm test block", trimesh.creation.box(extents=(.075, .040, .045)))
        point = np.array([-.0375, 0., .0225])
        self.assertIsNone(initial_check(obj, Pose(point, 0.))[0])
        self.assertEqual(initial_check(obj, Pose(point, 0., gripper=PIPER))[0], "Opening too narrow")
