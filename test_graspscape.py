"""Checks for the specific geometry and physics assumptions behind the map."""

import unittest
from unittest.mock import Mock

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from analysis import ERRORS, AngleResult, MapResult, _angles_at, measure_tolerance, perturb
from geometry import (
    BVH,
    ObjectModel,
    Pose,
    Surface,
    demos,
    import_object,
    initial_check,
)
from physics import PARTIAL_HOLD, Settings, Simulator


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.block = demos()["Block"]
        self.anchor = Pose(np.array([-0.026, 0, 0.0225]), 0.0)

    def test_bvh_nearest_hit_matches_brute_force(self):
        # A leaf containing the whole mesh exercises the same triangle query without a tree.
        tri = trimesh.creation.icosphere(subdivisions=2, radius=0.03).triangles
        tree = BVH(tri)
        leaf = BVH(tri[:1])
        leaf.triangles, leaf.ids = tri, np.arange(len(tri))
        leaf.low, leaf.high = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
        rng = np.random.default_rng(11)
        for _ in range(50):
            o = rng.uniform(-0.12, 0.12, 3)
            d = rng.uniform(-0.04, 0.04, 3) - o
            d /= np.linalg.norm(d)
            a, i = tree.ray(o, d)
            b, j = leaf.ray(o, d)
            self.assertEqual(i < 0, j < 0)
            if i >= 0:
                self.assertAlmostEqual(a, b)

    def test_opening_contacts_width_table_and_finger(self):
        reason, contacts = initial_check(self.block, self.anchor)
        self.assertIsNone(reason)
        np.testing.assert_allclose(contacts[:, 0], [-0.026, 0.026], atol=1e-8)
        self.assertEqual(
            initial_check(self.block, Pose(np.array([-0.026, 0, 0.003]), 0))[0],
            "Finger hits table",
        )
        self.assertEqual(
            initial_check(self.block, Pose(self.anchor.point, 16))[0],
            "Open gripper hits object",
        )
        wide = ObjectModel("wide", trimesh.creation.box(extents=(0.10, 0.03, 0.045)))
        self.assertEqual(
            initial_check(wide, Pose(np.array([-0.05, 0, 0.0225]), 0))[0],
            "Opening too narrow",
        )

    def test_spool_recess_and_compound_rigid_body(self):
        obj = demos()["Thread spool"]
        self.assertTrue(obj.mesh.is_volume)
        self.assertFalse(obj.mesh.is_convex)
        self.assertAlmostEqual(sum(part.volume for part in obj.parts), obj.mesh.volume)
        sim = Simulator(obj, Settings())
        self.assertEqual(len(sim.solids), 3)
        self.assertAlmostEqual(sim.model.body_mass[sim.body], Settings().mass)
        np.testing.assert_allclose(sim.model.body_ipos[sim.body], 0.0, atol=1e-8)
        for z, width, blocked in [
            (0.004, 0.054, True),
            (0.024, 0.030, False),
            (0.041, 0.054, True),
        ]:
            ray, _ = obj.tree.ray(np.array([-0.1, 0, z]), np.array([1.0, 0.0, 0.0]))
            self.assertAlmostEqual(2 * (0.1 - ray), width)
            self.assertEqual(
                obj.box_hits(np.array([0.021, 0, z]), np.eye(3), np.full(3, 0.0006)),
                blocked,
            )

    def test_finer_sites_cover_more_of_the_same_surface(self):
        sparse = Surface(self.block, 3072)
        dense = Surface(self.block, 6144)
        finest = Surface(self.block, 12288)
        self.assertEqual(len(np.unique(finest.sample_faces)), 12288)
        queries = finest.mesh.triangles_center
        distances = [
            cKDTree(s.points).query(queries)[0].mean() for s in (sparse, dense, finest)
        ]
        self.assertLess(distances[1], 0.82 * distances[0])
        self.assertLess(distances[2], 0.82 * distances[1])

    def test_import_scale_and_validation(self):
        mesh = self.block.mesh.copy()
        mesh.apply_scale(1000.0)
        for ext in ("stl", "obj"):
            data = mesh.export(file_type=ext)
            data = data.encode() if isinstance(data, str) else data
            obj = import_object("example." + ext, data, "mm")
            np.testing.assert_allclose(obj.mesh.extents, self.block.mesh.extents)
        ring = trimesh.creation.torus(major_radius=20.0, minor_radius=5.0)
        with self.assertRaisesRegex(ValueError, "convex"):
            import_object("ring.stl", ring.export(file_type="stl"), "mm")


class PhysicsTests(unittest.TestCase):
    def test_real_tilted_grasp_lifts_vertically(self):
        obj = demos()["River stone"]
        sim = Simulator(obj, Settings())
        pose = Pose(np.array([0.0156687, 0.01690911, 0.01]), 241.75847, 18.559365, 80.0)
        trial = sim.trial(pose, record=True)
        self.assertEqual(trial.reason, "Held")
        np.testing.assert_allclose(
            sim.data.xaxis[sim.model.joint("lift").id], [0.0, 0.0, 1.0], atol=1e-9
        )
        self.assertGreater(trial.frames[-1][1][2] - trial.frames[0][1][2], 0.032)

    def test_off_center_contacts_recover_a_missed_bottle_grasp(self):
        obj = demos()["Shouldered bottle"]
        point = np.array([0.025000000000000005, 0.012729166666666666, 0.031375])
        sim = Simulator(obj, Settings())
        angles = _angles_at(sim, point, np.array([1.0, 0.0, 0.0]), 2.0, 4.0)
        self.assertFalse(
            any(a.nominal == "Held" for a in angles if not any(a.pose.pad_offset))
        )
        grasp = MapResult(None, [angles], Settings(), 2.0, 4.0).best(0)
        self.assertIsNotNone(grasp)
        self.assertEqual(len(grasp.trials), len(ERRORS))
        trial = sim.trial(grasp.pose, record=True)
        self.assertEqual(trial.reason, "Held")
        self.assertGreater(trial.frames[-1][1][2] - obj.com[2], 0.032)
        # Compare actual end-of-hold contact centroids in the jaw frame.
        patches = {pad: [] for pad in sim.pads}
        for c in sim.data.contact:
            pair = {c.geom1, c.geom2}
            if c.efc_address >= 0 and pair & sim.solids:
                for pad in pair & sim.pads:
                    patches[pad].append(c.pos.copy())
        left, right = (np.mean(patch, axis=0) for patch in patches.values())
        delta = (left - right) @ grasp.pose.rotation
        self.assertGreater(np.linalg.norm(delta[1:]), 0.002)

    def test_off_center_fingers_still_reject_an_oversize_block(self):
        obj = ObjectModel("Wide", trimesh.creation.box(extents=(0.12, 0.04, 0.045)))
        pose = Pose(np.array([-0.060, 0, 0.020]), 0.0, pad_offset=(0.0, 0.005))
        self.assertEqual(
            Simulator(obj, Settings()).trial(pose).reason, "Open gripper hits object"
        )

    def test_every_original_triangle_has_3d_candidates(self):
        from analysis import candidate_poses

        for obj in demos().values():
            surface = Surface(obj, 48)
            children = len(surface.mesh.faces) // len(obj.mesh.faces)
            self.assertEqual(
                len(set(surface.sample_faces // children)), len(obj.mesh.faces)
            )
            for p, n in zip(surface.points, surface.normals):
                poses = list(candidate_poses(p, n))
                self.assertTrue(any(abs(q.rotation[2, 0]) > 0.1 for q in poses))
                self.assertGreater(len(poses), 1)

    def test_fixed_initial_object_and_free_lift(self):
        o = demos()["Block"]
        s = Simulator(o, Settings())
        p = Pose(np.array([-0.026, 0, 0.0225]), 0.0)
        a = s.trial(p, True)
        b = s.trial(perturb(p, ERRORS[0], 2.0, 4.0), True)
        c = s.trial(p, True)
        self.assertEqual(a.reason, "Held")
        for run in (a, b, c):
            np.testing.assert_allclose(run.frames[0][1], o.com, atol=1e-12)
        self.assertGreater(a.frames[-1][1][2] - o.com[2], 0.032)
        self.assertAlmostEqual(a.slip, c.slip)
        weak = Simulator(o, Settings(mass=0.5, friction=0.08, force=1.0))
        self.assertNotEqual(weak.trial(p).reason, "Held")

    def test_stop_at_first_failure_in_each_signed_direction(self):
        pose = Pose(np.zeros(3), 0.0)
        sim = Mock()
        def trial(q):
            # The middle negative step fails even though the largest would pass.
            mid_negative = np.isclose(q.point[1], -0.002 * 2 / 3)
            return Mock(reason="Slipped" if mid_negative else "Held")
        sim.trial.side_effect = trial
        outcomes = measure_tolerance(sim, pose, 2.0, 4.0)
        self.assertEqual(outcomes[:6], ("Held", "Slipped", None, "Held", "Held", "Held"))
        self.assertEqual(sim.trial.call_count, sum(r is not None for r in outcomes))
        self.assertEqual(AngleResult(pose, "Held", outcomes).margins[:2], (1 / 3, 1.0))
        self.assertAlmostEqual(sim.trial.call_args_list[0].args[0].point[1], -0.002/3)
        sim.trial.side_effect = lambda q: Mock(
            reason=PARTIAL_HOLD if np.isclose(q.point[1], -0.002/3) else "Held"
        )
        outcomes = measure_tolerance(sim, pose, 2.0, 4.0)
        self.assertEqual(outcomes[:3], (PARTIAL_HOLD, "Held", "Held"))
        self.assertEqual(AngleResult(pose, "Held", outcomes).direction_credits[0], 5/6)

    def test_difficulty_distinguishes_marginal_holds_from_ungraspable_sites(self):
        p = Pose(np.zeros(3), 0.0)
        full = ("Held",) * 3
        zero = ("Failed", None, None)
        early = ("Held", "Failed", None)
        ok = AngleResult(p, "Held", early + zero + full * 8)
        bad = AngleResult(p, "Did not clear table", ())
        brittle = AngleResult(p, "Held", zero * 10)
        data = MapResult(None, [[bad, brittle, ok], [bad], [brittle], []], Settings(), 2.0, 4.0)
        self.assertIs(data.best(0), ok)
        self.assertEqual(ok.margins[:2], (1/3, 0))
        self.assertEqual(data.score(0), .75)
        self.assertAlmostEqual(1 - ok.mean_tolerance, 5/24)
        self.assertIsNone(data.score(1))
        self.assertEqual(data.score(2), .75)
        self.assertIsNone(data.score(3))
        self.assertEqual(AngleResult(p, "Held", full*6 + zero*4).mean_tolerance, .75)
        # Equal mean, but one pose has a direction that fails at the first step.
        even = AngleResult(p, "Held", early*10)
        uneven = AngleResult(p, "Held", zero + ("Held", "Held", "Failed") + early*8)
        self.assertEqual(even.mean_tolerance, uneven.mean_tolerance)
        strong_except_one = AngleResult(p, "Held", zero + full * 9)
        self.assertGreater(strong_except_one.mean_tolerance, even.mean_tolerance)
        self.assertGreater(even.rank, strong_except_one.rank)
        self.assertGreater(even.rank, uneven.rank)
        partial = AngleResult(p, PARTIAL_HOLD, zero * 10)
        partial_error = AngleResult(p, "Held", (PARTIAL_HOLD, "Failed", None) * 10)
        self.assertEqual(partial.retention, .125)
        self.assertEqual(partial_error.tolerance, 1/6)
        self.assertEqual(partial_error.retention, .375)
        partial_only = MapResult(None, [[bad, partial]], Settings(), 2., 4.)
        self.assertEqual(partial_only.score(0), .875)

    def test_loose_grasp_is_credited_only_when_it_settles_between_fingers(self):
        from room_objects import household_objects

        obj = household_objects("Bedroom")["Travel clock"]
        pose = Pose(np.array([0.02416666666666667, -0.013000000000000003,
                              0.04633333333333334]), yaw=90.0)
        trial = Simulator(obj, Settings()).trial(pose, record=True)
        self.assertEqual(trial.reason, PARTIAL_HOLD)
        self.assertGreater(trial.slip, .004)
        self.assertGreater(trial.frames[-1][1][2] - obj.com[2], .032)
        weak = Simulator(obj, Settings(mass=.5, friction=.06, force=1.)).trial(pose)
        self.assertNotIn(weak.reason, ("Held", PARTIAL_HOLD))



if __name__ == "__main__":
    unittest.main()
