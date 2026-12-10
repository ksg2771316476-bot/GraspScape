import unittest

import numpy as np

from analysis import AngleResult, MapResult
from geometry import Pose, Surface, demos
from heatmap import Heatmap, _colors


class HeatmapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obj = demos()["Block"]
        cls.surface = Surface(cls.obj, 96)
        angles = []
        for point, normal in zip(cls.surface.points, cls.surface.normals):
            pose = Pose(point, 0.0)
            if abs(normal[2]) > 0.9:
                angles.append([AngleResult(pose, "Finger hits table", ())])
            elif normal[1] < -0.9 and point[0] < -0.009:
                angles.append([AngleResult(pose, "No two-pad grasp", ())])
            else:
                outcome = "Held" if normal[1] < -0.9 and point[2] < 0.024 else "Slipped"
                angles.append([AngleResult(pose, "Held", (outcome,) * 30)])
        cls.field = Heatmap(MapResult(cls.surface, angles, None, 2.0, 4.0))

    def test_interpolate_scores_but_keep_status_and_crease_separate(self):
        f = self.field
        rgb = f.mesh.visual.vertex_colors[f.mesh.faces][:, :, :3]
        np.testing.assert_allclose(f.mesh.area, self.obj.mesh.area, rtol=1e-9)
        self.assertGreater(len(np.unique(rgb.reshape(-1, 3), axis=0)), 25)
        caps = abs(f.mesh.face_normals[:, 2]) > 0.99
        np.testing.assert_array_equal(
            np.unique(rgb[caps].reshape(-1, 3), axis=0), _colors(np.array([np.nan]))
        )
        side = f.mesh.face_normals[:, 0] > 0.99
        np.testing.assert_array_equal(
            np.unique(rgb[side].reshape(-1, 3), axis=0), _colors(np.array([.75]))
        )
        np.testing.assert_array_equal(_colors(np.array([np.nan])), _colors(np.array([1.0])))

    def test_picking_returns_the_actual_site_in_every_class(self):
        for i, (p, n) in enumerate(zip(self.surface.points, self.surface.normals)):
            self.assertEqual(self.field.pick(p + n * 0.001, -n), i)
