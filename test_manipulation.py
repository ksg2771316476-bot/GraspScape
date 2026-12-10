import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import demos
from manipulation import FreeDrag, can_carry, drag_position, landing_error, pointer_turn
from physics import Settings
from placement import free_drop, landed_model
from replay import ReplaySimulator
from workbench import FLOOR_Z, layout


class DragTests(unittest.TestCase):
    def setUp(self):
        self.objects = demos()
        self.locations, self.size = layout(self.objects)
        self.block = self.objects["Block"]

    def test_pointer_anchor_tracks_support_and_height(self):
        eye = np.array([0., -1.1, .65])
        anchor = np.array([.01, -.01, .03])
        for support, target in (("table", np.zeros(3)), ("floor", np.array([0., -.65, FLOOR_Z]))):
            for height in (.025, .075):
                surface, at = drag_position(eye, target, anchor, height, self.size)
                self.assertEqual(surface, support)
                self.assertAlmostEqual(at[2], target[2] + height)
                np.testing.assert_allclose(np.cross(at + anchor - eye, target - eye), 0., atol=1e-9)

    def test_clearance_depends_on_height_but_landing_stays_blocked(self):
        at = self.locations["Thread spool"].copy()
        bounds = self.block.mesh.bounds
        self.assertTrue(landing_error("Block", at, bounds, "table", self.size, self.objects, self.locations))
        self.assertFalse(can_carry("Block", at, bounds, self.size, self.objects, self.locations))
        at[2] = .2
        self.assertTrue(can_carry("Block", at, bounds, self.size, self.objects, self.locations))

    def test_pointer_turn_uses_the_screen_axes_and_preserves_the_mass_center(self):
        view = Rotation.from_euler("xyz", [41, 12, -73], degrees=True)
        aspect = 1.75
        for delta, axis in (([.02/aspect, 0.], [0, -1, 0]), ([0., .02], [1, 0, 0])):
            turn = pointer_turn(delta, aspect, view)
            np.testing.assert_allclose(turn.as_rotvec(), view.apply(axis)*np.pi*.05, atol=1e-10)
            source = np.array([.12, -.06, .10])
            drag = FreeDrag("Block", None, source, np.zeros(3), source, source, self.block.mesh.bounds)
            rotation, bounds, at = drag.turned_pose(self.block, turn)
            world_center = at - [0., 0., bounds[0, 2]] + rotation.apply(self.block.com)
            np.testing.assert_allclose(world_center, source + self.block.com, atol=1e-10)

    def test_switching_back_to_move_preserves_the_rotated_grab_position(self):
        eye = np.array([.09, -1.1, .65])
        front = -eye / np.linalg.norm(eye)
        anchor = np.array([-.018, -.012, .028])
        at = np.array([.10, -.04, .065])
        drag = FreeDrag("Block", None, np.zeros(3), anchor, np.array([.23,-.11,.09]),
                        at, self.block.mesh.bounds)
        drag.rotation, drag.bounds, drag.position = drag.turned_pose(
            self.block, Rotation.from_euler("xyz", [55., -21., 38.], degrees=True))
        drag.height = drag.position[2]
        drag.reanchor_pointer(eye, front)
        offset = drag.rotation.apply(anchor) - [0., 0., drag.bounds[0, 2]]
        _, resumed = drag_position(eye, drag.pointer + drag.pointer_offset, offset, drag.height, self.size)
        np.testing.assert_allclose(resumed, drag.position, atol=1e-10)

    def test_rotated_free_body_falls_and_uses_its_new_support_face(self):
        rotation = Rotation.from_euler("x", 90, degrees=True)
        frames = free_drop(self.block, Settings(), .12, [], rotation)
        obj, location = landed_model(self.block, *frames[-1][:2], np.array([.10, -.58, FLOOR_Z]))
        self.assertGreater(frames[0][0][2] - frames[-1][0][2], .105)
        np.testing.assert_allclose(obj.mesh.extents, self.block.mesh.extents[[0, 2, 1]], atol=.0002)
        expected = np.array([.10, -.58, FLOOR_Z])
        rotated = rotation.apply(self.block.mesh.vertices)
        expected[:2] += (rotated.min(axis=0) + rotated.max(axis=0))[:2] / 2
        np.testing.assert_allclose(location, expected, atol=.0002)

    def test_single_contact_grasp_uses_physics_without_a_heatmap(self):
        sim = ReplaySimulator(self.block, Settings())
        point, normal = np.array([0., -.018, .0225]), np.array([0., -1., 0.])
        pose, trial = sim.grasp_contact(point, normal)
        self.assertIsNotNone(pose)
        self.assertEqual(trial.reason, "Held")
        self.assertGreater(trial.frames[-1][1][2], self.block.com[2] + .032)
