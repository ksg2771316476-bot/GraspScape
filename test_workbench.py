import gzip
import json
from pathlib import Path
import unittest
from itertools import combinations
from unittest.mock import Mock, call

import numpy as np

from geometry import PARTS, Pose, Surface, demos
from parallel_analysis import verified_scene_key
from physics import Settings, hold_credit
from replay import ReplaySimulator, centered_pose
from supplies import PREVIEW_SITES, cabinet_supplies
from presets import read_preset
from app import HOME_SAMPLES
from room_objects import household_objects
from interiors import FLOOR, furniture_bounds
from placement import landed_model
from workbench import STATION_GAP, Workbench, layout
from scipy.spatial.transform import Rotation


class WorkbenchTests(unittest.TestCase):
    def assert_usable_map(self, obj, count):
        surface = Surface(obj, count)
        self.assertGreaterEqual(len(surface.points), count)
        result = read_preset(obj, count)
        if result is not None:
            self.assertEqual(len(result.angles), len(surface.points))
            self.assertTrue(any(result.best(i) for i in range(len(result.angles))))
            return
        # Recheck archived candidate inputs when platform-specific cache hashes differ.
        path = Path(__file__).parent / "demo_maps" / (obj.name.lower().replace(" ", "_") + ".json.gz")
        variant = path.with_name(path.name.removesuffix(".json.gz") + f".{count}.json.gz")
        with gzip.open(variant if variant.exists() else path, "rt") as file:
            data = json.load(file)
        self.assertEqual(len(data["sites"]), count)
        points = surface.mesh.triangles_center[np.asarray(data["sites"], dtype=int)]
        simulator = ReplaySimulator(obj, Settings())
        for point, records in zip(points, data["angles"], strict=True):
            for frame, nominal, *_ in records:
                if not hold_credit(nominal):
                    continue
                pose = Pose(point, *frame[:3], pad_offset=tuple(frame[3:]))
                gripper, trial = simulator.centered_trial(pose)
                if gripper is not None and hold_credit(simulator.outcome(gripper, trial)):
                    return
        self.fail(f"No archived candidate holds after local verification: {obj.name}")


    def test_layout_separates_station_envelopes(self):
        objects = demos()
        large = demos()["Block"]
        large.mesh.apply_scale(.30 / max(large.mesh.extents))
        objects["Large import"] = large
        at, size = layout(objects)
        reach = max(np.linalg.norm(np.abs(c) + h) for c, h in PARTS.values())
        self.assertGreater(STATION_GAP, reach + .032 + np.sqrt(2)*.008 + .007)
        for name, obj in objects.items():
            self.assertTrue(np.all(abs(at[name][:2]) + obj.mesh.extents[:2]/2 <= size/2))
        for a,b in combinations(objects,2):
            gap = abs(at[a]-at[b])[:2] - (objects[a].mesh.extents + objects[b].mesh.extents)[:2]/2
            self.assertGreaterEqual(max(gap), STATION_GAP-1e-9)

    def test_stock_has_pickable_geometry_and_measured_maps(self):
        stock = cabinet_supplies()
        spacer = stock["Hex spacer"]
        self.assertTrue(spacer.mesh.is_volume)
        self.assertFalse(spacer.mesh.is_convex)
        self.assertAlmostEqual(sum(p.volume for p in spacer.parts), spacer.mesh.volume)
        self.assertFalse(spacer.box_hits(np.array([0.,0.,.008]), np.eye(3), np.full(3, .002)))
        for obj in stock.values():
            self.assert_usable_map(obj, PREVIEW_SITES)

    def test_replay_hits_neighbor_in_the_jaw_path(self):
        objects = demos()
        box = objects["Block"]
        at, _ = layout(objects)
        pose, reason, _ = centered_pose(box, Pose(np.array([-.026, 0, .0225]), 0))
        self.assertIsNone(reason)
        nearby = [(obj, at[name] - at["Block"]) for name,obj in objects.items() if name != "Block"]
        self.assertEqual(ReplaySimulator(box, Settings(), nearby).trial(pose).reason, "Held")
        blocked = ReplaySimulator(box, Settings(), [(box, [.055,0,0])])
        self.assertEqual(blocked.trial(pose).reason, "Collision with neighboring object")

    def test_domestic_objects_have_matching_physics_and_previews(self):
        for room in ("Kitchen", "Bedroom"):
            for obj in household_objects(room).values():
                with self.subTest(room=room, item=obj.name):
                    self.assertTrue(obj.mesh.is_volume)
                    self.assertTrue(all(part.is_convex and part.is_volume for part in obj.parts))
                    self.assert_usable_map(obj, HOME_SAMPLES)
                    if hasattr(obj, "visual_mesh"):
                        rotation = Rotation.from_euler("xyz", [20, 8, 114], degrees=True)
                        posed, _ = landed_model(obj, np.array([.03,.12,.08]),
                                               rotation.as_quat(scalar_first=True), np.zeros(3))
                        np.testing.assert_allclose(posed.mesh.bounds, posed.visual_mesh.bounds, atol=1e-10)
                        self.assertIsNotNone(posed.visual_mesh.visual.material.baseColorTexture)

    def test_distant_moves_do_not_change_grasp_context(self):
        objects = household_objects("Bedroom")
        bench = object.__new__(Workbench)
        bench.locations, _ = layout(objects)
        target, other = "Travel clock", "Pocket notebook"
        settings = Settings()

        def context():
            return verified_scene_key(bench.grasp_neighbors(target, objects, settings.gripper, 2., 4.))

        start = context()
        bench.locations[other] = bench.locations[other] + [.04, .02, 0.]
        self.assertEqual(context(), start)
        bench.locations[other] = bench.locations[target] + [.09, 0., 0.]
        self.assertNotEqual(context(), start)

    def test_move_replaces_only_that_items_scene_handles(self):
        bench = object.__new__(Workbench)
        moving, kept = "Pocket notebook", "Travel clock"
        obj = household_objects("Bedroom")[moving]
        old, label, overlay = Mock(), Mock(), Mock()
        other, other_label, other_overlay = Mock(), Mock(), Mock()
        bench.nodes = [old, label, other, other_label]
        bench.item_order = [moving, kept]
        bench.props = {moving: old, kept: other}
        bench.labels = {moving: label, kept: other_label}
        other_map = (other_overlay, object())
        bench.maps = {moving: (overlay, object()), kept: other_map}
        bench.build_item = Mock()

        bench.update_item(obj)
        self.assertEqual(bench.nodes, [other, other_label])
        self.assertEqual(bench.maps, {kept: other_map})
        for handle in (old, label, overlay):
            handle.remove.assert_called_once_with()
        for handle in (other, other_label, other_overlay):
            handle.remove.assert_not_called()
        self.assertEqual(bench.build_item.call_args, call(0, obj))

    def test_furniture_leaves_the_station_and_front_floor_free(self):
        bench = object.__new__(Workbench)
        bounds = np.array([[-.025,-.025,0.], [.025,.025,.1]])
        for room in ("Bedroom","Kitchen"):
            bench.blockers = furniture_bounds(room, 1., .59)
            for _, low, high in bench.blockers:
                spot = np.r_[(np.array(low[:2])+high[:2])/2, FLOOR]
                self.assertTrue(bench.obstruction(spot,bounds))
            self.assertFalse(bench.obstruction(np.zeros(3),bounds))
            self.assertFalse(bench.obstruction(np.array([0.,-.62,FLOOR]),bounds))
