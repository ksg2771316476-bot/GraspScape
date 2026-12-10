import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from animation import playable_frames
from geometry import Pose, demos
from physics import Settings
from placement import HeldObject, destination_clear, landed_model, release_and_settle, release_start, suggested_spots
from replay import ReplayPose, ReplaySimulator, centered_pose
from workbench import FLOOR_Z, layout


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.objects = demos()
        self.obj = self.objects["Block"]
        self.at, self.size = layout(self.objects)
        anchor = Pose(np.array([-.026, 0, .0225]), 0.)
        grip, _, _ = centered_pose(self.obj, anchor)
        trial = ReplaySimulator(self.obj, Settings()).trial(grip, record=True)
        frames, outcome = playable_frames(self.obj, grip, trial)
        self.assertEqual(outcome, "Held")
        _, pos, quat, up, slides, pads = frames[-1]
        self.held = HeldObject(ReplayPose(grip.origin + [0, 0, up], grip.rotation),
                               pos, Rotation.from_quat(quat, scalar_first=True), slides, pads)

    def test_real_release_preserves_settled_geometry_and_world_location(self):
        floor = np.array([.1, -.6, FLOOR_Z])
        for tilt, expected_dims in [(0, [.052, .036, .045]), (90, [.052, .045, .036])]:
            with self.subTest(tilt=tilt):
                _, frames = release_and_settle(self.obj, Settings(), self.held, tilt, [])
                center, quat, _, slides = frames[-1]
                self.assertLess(max(slides), .001)
                self.assertGreater(frames[0][0][2] - center[2], .025)
                obj, at = landed_model(self.obj, center, quat, floor)
                np.testing.assert_allclose(obj.mesh.extents, expected_dims, atol=.0002)
                np.testing.assert_allclose(obj.mesh.bounds[0, 2], 0, atol=1e-8)
                world_vertices = Rotation.from_quat(quat, scalar_first=True).apply(
                    self.obj.mesh.vertices - self.obj.com
                ) + center + floor
                np.testing.assert_allclose(obj.mesh.vertices + at, world_vertices, atol=.0001)
                np.testing.assert_allclose(obj.parts[0].bounds, obj.mesh.bounds)
                np.testing.assert_allclose(self.obj.mesh.extents, [.052, .036, .045])

    def test_put_down_below_current_grasp_preserves_horizontal_offset_and_opens_jaws(self):
        held = self.held
        shift = np.array([.012, -.015, .01])
        held = HeldObject(ReplayPose(held.gripper.origin + shift, held.gripper.rotation),
                          held.center + shift, held.rotation, held.slides, held.pads)
        start = release_start(self.obj, held, 0., directly_below=True)
        center, rotation, grip = start
        np.testing.assert_allclose(center[:2], held.center[:2])
        np.testing.assert_allclose(grip.origin - center, held.gripper.origin - held.center)
        np.testing.assert_allclose(rotation.as_matrix(), held.rotation.as_matrix())
        self.assertLess(center[2], held.center[2])
        _, frames = release_and_settle(self.obj, Settings(), held, 0., [], start=start)
        self.assertLess(max(frames[-1][3]), .001)
        np.testing.assert_allclose(frames[-1][0][:2], held.center[:2], atol=.001)

    def test_orientation_reference_survives_multiple_landings(self):
        first = Rotation.from_euler("xz", [70, 15], degrees=True)
        second = Rotation.from_euler("yx", [40, -25], degrees=True)
        obj = self.obj
        for rotation in (first, second):
            obj, _ = landed_model(obj, obj.com, rotation.as_quat(scalar_first=True), np.zeros(3))
        self.assertIs(obj.original_model, self.obj)
        centered = obj.mesh.vertices - obj.com
        np.testing.assert_allclose(obj.scene_rotation.inv().apply(centered),
                                   self.obj.mesh.vertices - self.obj.com, atol=1e-9)
        np.testing.assert_allclose(obj.scene_rotation.as_matrix(), (second * first).as_matrix())

    def test_free_spot_edge_neighbor_and_under_table(self):
        def check(xyz, surface):
            return destination_clear(np.array(xyz), .04, surface, self.size,
                                     self.objects, self.at, "Block")
        self.assertIsNone(check(self.at["Block"], "table"))
        self.assertTrue(check(self.at["Shouldered bottle"], "table"))
        self.assertTrue(check([self.size[0]/2, 0, 0], "table"))
        self.assertTrue(check([0, 0, FLOOR_Z], "floor"))
        self.assertIsNone(check([0, -.6, FLOOR_Z], "floor"))

    def test_arbitrary_turn_retains_the_jaw_contact_frame_through_release(self):
        old = self.held
        turn = Rotation.from_euler("xyz", [38., 62., -47.], degrees=True)
        held = old.turned(self.obj, turn)
        np.testing.assert_allclose(held.gripper.rotation.T @ (held.center-held.gripper.origin),
                                   old.gripper.rotation.T @ (old.center-old.gripper.origin), atol=1e-10)
        np.testing.assert_allclose(held.rotation.as_matrix(), (turn*old.rotation).as_matrix())
        grip, frames = release_and_settle(self.obj, Settings(), held, 0., [])
        np.testing.assert_allclose(grip.rotation, held.gripper.rotation)
        self.assertGreater(len(frames), 1)

    def test_landing_guides_follow_actual_support_clearance(self):
        radius = np.linalg.norm(self.obj.mesh.vertices - self.obj.com, axis=1).max()
        for surface, center in (("table", np.zeros(3)), ("floor", np.array([0., -.6, FLOOR_Z]))):
            points = suggested_spots(self.obj, surface, center, self.size, self.objects, self.at)
            self.assertTrue(1 <= len(points) <= 3)
            for i, point in enumerate(points):
                self.assertIsNone(destination_clear(point, radius, surface, self.size,
                                                    self.objects, self.at, self.obj.name))
                self.assertEqual(point[2], center[2])
                for other in points[:i]:
                    self.assertGreater(np.linalg.norm(other - point), 2 * radius)
