import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from analysis import ERRORS, AngleResult, MapResult, candidate_poses, perturb
from animation import approach, pad_compression, playable_frames, safe_open_stop
from app import NOMINAL, SCALE, Viewer
from geometry import PARTS, Pose, Surface, demos, initial_check
from grippers import WSG
from manipulation import GRASP, HEATMAP
from parallel_analysis import complete_surface_map
from physics import NORMAL_LIFT_TRAVEL, PARTIAL_HOLD, Settings, Simulator
from placement import HeldObject, failed_release_frames
from replay import CLOSURE_COLLISION, ReplayPose, ReplaySimulator, TracedSimulator, centered_pose, pad_span
from room_objects import household_objects
from workbench import layout


class AnimationTests(unittest.TestCase):
    def test_rejected_spool_waist_is_not_drawn(self):
        obj = demos()["Thread spool"]
        pose = Pose(np.array([-0.015, 0.0, 0.025]), 0.0)
        self.assertEqual(initial_check(obj, pose)[0], "Open gripper hits object")
        viewer = Mock(obj=obj, site=None, mode=HEATMAP)
        viewer.active_pose.return_value = pose
        viewer.error.value = NOMINAL
        viewer.show.value = True
        Viewer.preview(viewer)
        self.assertFalse(viewer.grip.visible)
        viewer.place_gripper.assert_not_called()
        self.assertIsNone(pad_compression(obj, pose, obj.com, np.eye(3)))
        self.assertFalse(Simulator(obj, Settings()).trial(pose, True).frames)

    def test_successful_replay_retains_entire_lift_with_clear_geometry(self):
        obj = demos()["Block"]
        pose = Pose(np.array([-0.026, 0, 0.0225]), 0.0)
        trial = Simulator(obj, Settings()).trial(pose, record=True)
        frames, reason = playable_frames(obj, pose, trial)
        self.assertEqual(reason, "Held")
        self.assertEqual(len(frames), len(trial.frames))
        self.assertEqual(frames[-1][0], "Held")
        self.assertGreater(frames[-1][1][2] - obj.com[2], 0.032)
        closing, full_reason = playable_frames(obj, pose, trial, show_lift=False)
        self.assertEqual(full_reason, reason)
        first_lift = next(i for i, f in enumerate(frames) if f[0] == "Lifting")
        self.assertEqual([f[0] for f in closing], ["Closing"] * first_lift + ["Closed"])
        for actual, expected in zip(closing[-1][1:5], frames[first_lift][1:5]):
            np.testing.assert_allclose(actual, expected)
        self.assertTrue(np.any(approach(obj, pose)[0]))
        for _, pos, q, up, close, pads in frames:
            rot = Rotation.from_quat(q, scalar_first=True).as_matrix()
            for name, (offset, size) in PARTS.items():
                local, half = np.array(offset), np.array(size)
                depth = pads.get(name, 0.0)
                self.assertLessEqual(depth, 0.002)
                if name.endswith("_r"):
                    local[0] -= close
                local[0] += (1 if name.endswith("_r") else -1) * depth / 2
                half[0] -= depth / 2
                world = pose.origin + [0, 0, up] + pose.rotation @ local
                self.assertFalse(
                    obj.box_hits(
                        obj.com + rot.T @ (world - pos), rot.T @ pose.rotation, half
                    )
                )

    def test_replay_closes_both_jaws_about_a_stationary_palm(self):
        obj = demos()["Block"]
        anchor = Pose(np.array([-0.026, 0, 0.0225]), 0.0)
        pose, reason, _ = centered_pose(obj, anchor)
        self.assertIsNone(reason)
        sim = ReplaySimulator(obj, Settings())
        trial = sim.trial(pose, record=True)
        frames, outcome = playable_frames(obj, pose, trial)
        self.assertEqual(outcome, "Held")
        viewer = Mock()
        viewer.parts = {name: Mock() for name in PARTS}
        for phase, pos, _, up, slides, pads in frames:
            Viewer.place_gripper(viewer, pose, up, slides, pads)
            left, right = slides
            self.assertAlmostEqual(left, right, delta=1e-5)
            palm = viewer.parts["bridge"].position[0] / SCALE
            self.assertAlmostEqual(palm, 0.040)
            for name, signed in (("arm_l", left), ("arm_r", -right)):
                self.assertAlmostEqual(
                    viewer.parts[name].position[0] / SCALE, PARTS[name][0][0] + signed
                )
            if phase == "Closing" and left < 0.012:
                np.testing.assert_allclose(pos[:2], obj.com[:2], atol=1e-7)
                # The free body settles slightly on the compliant tabletop.
                self.assertAlmostEqual(pos[2], obj.com[2], delta=0.00005)
        self.assertGreater(frames[-1][4][0], 0.013)
        self.assertGreater(frames[-1][4][1], 0.013)
        self.assertGreater(frames[-1][1][2] - obj.com[2], 0.032)
        self.assertAlmostEqual(pose.origin[0] + palm, 0.0)
        hidden, hidden_reason = playable_frames(obj, pose, trial, show_lift=False)
        self.assertEqual(hidden_reason, outcome)
        self.assertEqual(hidden[-1][0], "Closed")
        self.assertTrue(
            all(phase not in ("Lifting", "Holding") for phase, *_ in hidden)
        )

    def test_centered_retry_recovers_blocked_bottle_grasp_at_same_angle(self):
        obj = demos()["Shouldered bottle"]
        x = (0.025 + 0.0185 * 2) / 3
        y = (0.013 + 0.01875 * 2) / 3
        target = np.array([x, y, 0.012])
        anchor = Pose(target, 212.50353164478443)
        self.assertEqual(initial_check(obj, anchor)[0], "Open gripper hits object")
        pose, reason, _ = centered_pose(obj, anchor)
        self.assertIsNone(reason)
        np.testing.assert_allclose(pose.rotation, anchor.rotation)
        np.testing.assert_allclose((pose.origin - anchor.origin) @ pose.rotation[:, 1:], 0, atol=1e-10)
        self.assertTrue(np.any(approach(obj, pose)[0]))
        trial = ReplaySimulator(obj, Settings()).trial(pose, record=True)
        frames, outcome = playable_frames(obj, pose, trial)
        self.assertEqual(outcome, "Held")
        self.assertEqual(frames[-1][0], "Held")

    def test_closure_recovers_same_angle_with_contact_inside_pad(self):
        obj = demos()["Shouldered bottle"]
        surface = Surface(obj, 384)
        anchor = list(candidate_poses(surface.points[30], surface.normals[30]))[7]
        reference = TracedSimulator(obj, Settings()).trial(anchor, record=True)
        self.assertEqual(reference.reason, CLOSURE_COLLISION)
        self.assertEqual(reference.obstruction.part, "arm_r")
        self.assertEqual(reference.obstruction.obstacle, "Target object")
        self.assertTrue(np.isfinite(reference.obstruction.point).all())

        sim = ReplaySimulator(obj, Settings())
        _, blocked = sim.centered_trial(anchor)
        self.assertEqual(blocked.reason, CLOSURE_COLLISION)
        pose, trial, shift = sim.trial_at(anchor, reference_blocked=True)
        np.testing.assert_allclose(pose.rotation, anchor.rotation)
        self.assertTrue(np.any(shift))
        self.assertTrue((abs(shift + anchor.pad_offset) <= PARTS["pad_l"][1][1:]).all())
        self.assertEqual(playable_frames(obj, pose, trial)[1], "Held")
        self.assertIsNone(trial.obstruction)

    def test_perfume_flask_recovered_grasp_scores_its_measured_errors(self):
        obj = household_objects("Bedroom")["Perfume flask"]
        surface = Surface(obj, 192)
        site = 43
        anchor = next(candidate_poses(surface.points[site], surface.normals[site]))
        reference = AngleResult(anchor, initial_check(obj, anchor)[0], ())
        result = MapResult(surface, [[] for _ in surface.points], Settings(), 2., 4.)
        result.angles[site] = [reference]
        self.assertIsNone(result.score(site))

        sim = ReplaySimulator(obj, Settings())
        gripper, trial, _ = sim.trial_at(anchor)
        self.assertEqual(playable_frames(obj, gripper, trial)[1], "Held")
        verified = sim.verify_angle(anchor, gripper, result.mm, result.degrees)
        self.assertEqual(len(verified.trials), len(ERRORS))
        self.assertEqual(verified.execution_pose(anchor).origin.tolist(), gripper.origin.tolist())
        shifted_anchor = perturb(anchor, ERRORS[0], result.mm, result.degrees)
        np.testing.assert_allclose(
            verified.execution_pose(shifted_anchor).origin - gripper.origin,
            shifted_anchor.point - anchor.point,
        )
        result.angles[site] = [verified]
        self.assertEqual(result.score(site), .5)
        self.assertIn(None, verified.trials)

    def test_first_map_recovers_the_flask_site_without_changing_reference_rows(self):
        obj = household_objects("Bedroom")["Perfume flask"]
        surface = Surface(obj, 192)
        point, normal = surface.points[43], surface.normals[43]
        reference = [
            AngleResult(pose, initial_check(obj, pose)[0] or "No two-pad grasp", ())
            for pose in candidate_poses(point, normal)
        ]
        result = MapResult(Mock(points=np.array([point]), normals=np.array([normal])),
                           [reference], Settings(), 2., 4.)
        ready = complete_surface_map(obj, result)
        self.assertIsNone(result.score(0))
        self.assertTrue(ready.centered_checked)
        self.assertEqual(ready.centered_recovered, 1)
        self.assertEqual(ready.score(0), .5)
        self.assertEqual(ready.best(0).nominal, "Held")
        with patch.object(ReplaySimulator, "recover_site", side_effect=AssertionError("site already checked")):
            self.assertEqual(complete_surface_map(obj, result).score(0), .5)

    def test_notebook_distinguishes_opening_from_certified_low_lift(self):
        obj = household_objects("Bedroom")["Pocket notebook"]
        surface = Surface(obj, 384)
        edge = next(candidate_poses(surface.points[341], surface.normals[341]))
        span = pad_span(obj, edge)
        self.assertAlmostEqual(span[1] - span[0], .084)
        self.assertEqual(ReplaySimulator(obj, Settings()).centered_trial(edge)[1].reason, "Opening too narrow")

        side = list(candidate_poses(surface.points[334], surface.normals[334]))
        sim = ReplaySimulator(obj, Settings())
        low = next(p for p in side if p.yaw == 196)
        grip, result = sim.centered_trial(low)
        self.assertEqual(result.reason, "Held after slipping")
        self.assertGreaterEqual(result.clearance, .001)
        self.assertLess(result.frames[-1][1][2] - obj.com[2], .032)
        self.assertEqual(playable_frames(obj, grip, result)[1], "Held after slipping")

    def test_notebook_wsg_extends_lift_for_a_supported_corner(self):
        class FixedLift(ReplaySimulator):
            def lift_target(self, contacts):
                return NORMAL_LIFT_TRAVEL

        room = household_objects("Bedroom")
        obj = room["Pocket notebook"]
        locations, _ = layout(room)
        obstacles = [(other, locations[name] - locations[obj.name])
                     for name, other in room.items() if other is not obj]
        surface = Surface(obj, 384)
        side = list(candidate_poses(surface.points[334], surface.normals[334], WSG))
        anchor = next(p for p in side if p.yaw == 144.)
        settings = Settings(gripper=WSG)

        _, short = FixedLift(obj, settings, obstacles).centered_trial(anchor)
        self.assertEqual(short.reason, "Did not clear table")
        self.assertLess(short.support_gap, .001)

        sim = ReplaySimulator(obj, settings, obstacles)
        grip, raised = sim.centered_trial(anchor)
        frames, outcome = playable_frames(obj, grip, raised, obstacles=obstacles)
        self.assertTrue(raised.extended_lift)
        self.assertEqual(outcome, PARTIAL_HOLD)
        self.assertGreater(raised.clearance, .020)
        self.assertGreater(max(frame[3] for frame in frames), .095)
        self.assertTrue(any(frame[0] == "Lifting higher" for frame in frames))
        hidden, same_outcome = playable_frames(obj, grip, raised, show_lift=False, obstacles=obstacles)
        self.assertEqual(same_outcome, PARTIAL_HOLD)
        self.assertEqual(hidden[-1][0], "Closed")

        dropped = next(p for p in side if p.yaw == 196.)
        failed_grip, failed = sim.centered_trial(dropped)
        self.assertEqual(failed.reason, "Did not clear table")
        self.assertFalse(failed.extended_lift)
        self.assertIsNone(failed.clearance)
        failed_frames, failure = playable_frames(obj, failed_grip, failed, obstacles=obstacles)
        self.assertEqual(failure, failed.reason)
        _, pos, quat, up, slides, pads = failed_frames[-1]
        stop = ReplayPose(failed_grip.origin + [0, 0, up], failed_grip.rotation, WSG)
        held = HeldObject(stop, pos, Rotation.from_quat(quat, scalar_first=True), slides, pads)
        _, withdrawal = failed_release_frames(obj, settings, held, obstacles)
        _, pos, quat, lift, slides, pads = withdrawal[-1]
        lowest = (Rotation.from_quat(quat, scalar_first=True).apply(obj.mesh.vertices - obj.com)[:, 2] + pos[2]).min()
        self.assertAlmostEqual(lowest, 0., delta=.001)
        self.assertGreater(lift, .025)
        self.assertLess(max(map(abs, slides)), .001)
        self.assertFalse(pads)

    def test_hard_finger_interference_still_stops_when_offsets_cannot_hold(self):
        obj = demos()["Shouldered bottle"]
        surface = Surface(obj, 384)
        anchor = list(candidate_poses(surface.points[319], surface.normals[319]))[8]
        sim = ReplaySimulator(obj, Settings())
        pose, trial, shift = sim.trial_at(anchor, reference_blocked=True)
        self.assertEqual(playable_frames(obj, pose, trial)[1], CLOSURE_COLLISION)
        self.assertEqual(trial.obstruction.part, "arm_r")
        self.assertEqual(trial.obstruction.obstacle, "Target object")
        self.assertIsNone(shift)

    def test_blocked_gripper_stops_before_object_and_support(self):
        models = demos()
        cases = (
            (models["Thread spool"], Pose(np.array([-0.015, 0, 0.025]), 0.0)),
            (models["Block"], Pose(np.array([-0.026, 0, 0.003]), 0.0)),
        )
        for obj, pose in cases:
            with self.subTest(object=obj.name):
                self.assertIsNone(pad_compression(
                    obj, pose, obj.com, np.eye(3), max_compression=0.0,
                ))
                offset = safe_open_stop(obj, pose)
                self.assertGreater(np.linalg.norm(offset), 0)
                self.assertGreater((pose.rotation @ offset)[2], 0)
                self.assertEqual(pad_compression(
                    obj, pose, obj.com, np.eye(3), offset=offset, max_compression=0.0,
                ), {})
                self.assertIsNone(pad_compression(
                    obj, pose, obj.com, np.eye(3), offset=offset - 0.0004 * offset / np.linalg.norm(offset), max_compression=0.0,
                ))

    def test_site_card_distinguishes_no_grasp_from_no_error_tolerance(self):
        p = Pose(np.zeros(3), 0.)
        rows = [[AngleResult(p, "Finger hits table", ()),
                 AngleResult(p, "Opening too narrow", ())],
                [AngleResult(p, "Held", ("Slipped or rotated", None, None) * 10)]]
        surface = Mock(points=np.zeros((2, 3)))
        viewer = Mock(obj=demos()["Block"], stable_sites=[1],
                      result=MapResult(surface, rows, Settings(), 2., 4.))
        viewer.angle.value = "pose"
        for site, (title, verdict) in enumerate((
            ("No tested pose held", "Failed"),
            ("75% difficulty", "Stable hold"),
        )):
            viewer.site = site
            viewer.choices = {"pose": rows[site][0]}
            Viewer.inspect_angle(viewer)
            self.assertIn(title, viewer.detail.content)
            self.assertTrue(viewer.pose_diagnosis.visible)
            self.assertIn(verdict, viewer.pose_diagnosis.content)
            if site == 0:
                self.assertIn("Finger hits table", viewer.pose_diagnosis.content)
                self.assertIn("before it closes", viewer.pose_diagnosis.content)
            else:
                self.assertIn("75% difficulty for this pose", viewer.pose_diagnosis.content)
                self.assertIn("0% credit", viewer.breakdown.content)

        viewer.site = 0
        viewer.choices = {"pose": rows[0][0], "wide": rows[0][1]}
        viewer.angle.value = "wide"
        Viewer.inspect_angle(viewer)
        self.assertIn("1 × Finger hits table", viewer.breakdown.content)
        self.assertIn("1 × Opening too narrow", viewer.breakdown.content)
        self.assertIn("wider than the jaws can open", viewer.pose_diagnosis.content)

    def test_heatmap_click_only_inspects(self):
        viewer = Mock(held=None, mode=HEATMAP)
        viewer.view.value = "Three-quarter"
        viewer.lock.locked.return_value = False
        event = Mock()
        Viewer.pick(viewer, event)
        viewer.inspect_ray.assert_called_once_with(event)
        viewer.mode = GRASP
        Viewer.pick(viewer, event)
        viewer.inspect_ray.assert_called_once()
        viewer.replay.assert_not_called()
