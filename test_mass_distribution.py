import unittest

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mass_distribution import shift_bounds
from parallel_analysis import site_cache_key
from physics import Settings, Simulator
from placement import landed_model
from replay import ReplaySimulator
from room_objects import household_objects


class MassDistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flask = household_objects("Bedroom")["Perfume flask"]

    def test_mass_shift_changes_inertia_and_center_without_moving_collision_geometry(self):
        obj = self.flask
        low, high = shift_bounds(obj)
        self.assertLess(low, -.008)
        self.assertGreater(high, .008)
        base = Simulator(obj, Settings())
        shifted = ReplaySimulator(obj, Settings(mass_center_shift=-.008))
        for simulation in (base, shifted):
            mj.mj_forward(simulation.model, simulation.data)
        self.assertAlmostEqual(shifted.model.body_mass[shifted.body], base.model.body_mass[base.body])
        np.testing.assert_allclose(
            shifted.data.geom_xpos[sorted(shifted.solids)],
            base.data.geom_xpos[sorted(base.solids)],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            shifted.data.xipos[shifted.body] - base.data.xipos[base.body],
            [0, 0, -.008],
            atol=1e-10,
        )
        moments = shifted.model.body_inertia[shifted.body]
        self.assertTrue((moments > 0).all())
        self.assertGreater(moments.sum() - 2 * max(moments), 0)
        self.assertFalse(np.allclose(sorted(moments), sorted(base.model.body_inertia[base.body])))

    def test_shift_rotates_with_the_flask_and_uses_a_distinct_cache_key(self):
        obj = self.flask
        turn = Rotation.from_euler("y", 90, degrees=True)
        settled, _ = landed_model(obj, obj.com, turn.as_quat(scalar_first=True), np.zeros(3))
        regular = Settings()
        heavy_base = Settings(mass_center_shift=-.008)
        before, after = Simulator(settled, regular), Simulator(settled, heavy_base)
        np.testing.assert_allclose(
            after.model.body_ipos[after.body] - before.model.body_ipos[before.body],
            turn.apply([0, 0, -.008]),
            atol=1e-9,
        )
        self.assertNotEqual(
            site_cache_key(settled, regular, 2., 4., True),
            site_cache_key(settled, heavy_base, 2., 4., True),
        )
