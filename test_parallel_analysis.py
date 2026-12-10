"""Parallel heatmaps must preserve per-site ordering and all reference trial outcomes."""

import unittest
from collections import OrderedDict
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from analysis import AngleResult, analyze
from geometry import Pose, demos
from parallel_analysis import analyze_parallel, fast_angles_at, rival_can_win
from physics import Settings
from placement import landed_model


class ParallelMapTests(unittest.TestCase):
    def test_reposed_model_and_distinct_settings_keep_all_trial_results(self):
        block = demos()["Block"]
        rotation = Rotation.from_euler("z", 24., degrees=True)
        model, _ = landed_model(block, block.com, rotation.as_quat(scalar_first=True), np.zeros(3))
        settings = Settings(.16, .48, 12.)
        reference = analyze(model, settings, 12, 2.5, 3., workers=1)
        progress = []
        with patch("parallel_analysis.worker_budget", return_value=2):
            result = analyze_parallel(model, settings, 12, 2.5, 3.,
                                      on_progress=lambda done, total: progress.append((done, total)))
        self.assertEqual(progress[-1], (len(reference.angles), len(reference.angles)))
        self.assertEqual(progress, sorted(set(progress)))
        self.assertIs(model.original_model, block)
        np.testing.assert_array_equal(result.surface.sample_faces, reference.surface.sample_faces)
        for expected, actual in zip(reference.angles, result.angles, strict=True):
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a.pose.point, b.pose.point)
                self.assertEqual((a.pose.yaw, a.pose.elevation, a.pose.roll, a.pose.pad_offset,
                                  a.nominal, a.trials), (b.pose.yaw, b.pose.elevation, b.pose.roll,
                                                         b.pose.pad_offset, b.nominal, b.trials))

    def test_refinement_reuses_identical_sites_and_respects_physical_settings(self):
        obj = demos()["Block"]
        settings = Settings()
        def fake_angles(sim, point, normal, mm, degrees):
            return [AngleResult(Pose(point, 0.0), "Held", ())]

        with (patch("parallel_analysis._site_cache", OrderedDict()),
              patch("parallel_analysis.worker_budget", return_value=1),
              patch("parallel_analysis._angles_at", side_effect=fake_angles) as simulate):
            coarse = analyze_parallel(obj, settings, 192)
            self.assertEqual(simulate.call_count, 192)
            dense = analyze_parallel(obj, settings, 384)
            self.assertEqual(simulate.call_count, 384)
            self.assertEqual(len(dense.angles), 384)
            self.assertIs(coarse.angles[0], dense.angles[0])
            np.testing.assert_array_equal(coarse.surface.points, dense.surface.points[:192])
            analyze_parallel(obj, replace(settings, force=10.), 384)
            self.assertEqual(simulate.call_count, 768)

    def test_perfect_angle_skips_only_nonwinning_tolerance(self):
        point = np.zeros(3)
        poses = [Pose(point, 0.), Pose(point, 30.)]
        simulator = Mock()
        simulator.trial.return_value.reason = "Held"
        with patch("parallel_analysis.candidate_poses", return_value=poses):
            angles = fast_angles_at(simulator, point, point, 2., 4.)
        self.assertEqual(len(angles[0].trials), 30)
        self.assertEqual(angles[0].rank, (1., 1., 1.))
        self.assertEqual(angles[1].nominal, "Held")
        self.assertFalse(angles[1].trials)
        self.assertEqual(simulator.trial.call_count, 32)

    def test_cpu_review_recovers_a_competitor_underestimated_by_cuda(self):
        point = np.zeros(3)
        gpu_rival = AngleResult(Pose(point, 15.), "Held", ("No two-pad grasp", None, None) + ("Held",)*27)
        verified_winner = AngleResult(Pose(point, 0.), "Held", ("Held", "Held", "Failed") + ("Held",)*27)
        sim = Mock()
        sim.trial.return_value.reason = "Held"
        self.assertTrue(rival_can_win(sim, gpu_rival, verified_winner, False, 2., 4.))
        sim.trial.return_value.reason = "No two-pad grasp"
        self.assertFalse(rival_can_win(sim, gpu_rival, verified_winner, False, 2., 4.))
