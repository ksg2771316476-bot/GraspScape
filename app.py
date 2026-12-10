"""GraspScape local interactive viewer. Run with .venv/bin/python app.py."""

import argparse
import asyncio
import logging
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from html import escape
from pathlib import Path
from weakref import WeakKeyDictionary

import numpy as np
import viser
import trimesh
from scipy.spatial.transform import Rotation

from analysis import DEFAULT_SAMPLES, DIRECTIONS, ERRORS, LEVELS, SAMPLE_COUNTS, perturb
from animation import approach, checked_frames, jaw_displacement, pad_compression, playable_frames, safe_open_stop
from geometry import ObjectModel, demos, import_object
from grippers import GRIPPERS, STANDARD, gripper_model
from heatmap import NO_GRASP, PALETTE, UNSAMPLED, Heatmap
from manipulation import GRASP, HEATMAP, FreeDrag, can_carry, cursor_style, drag_position, landing_error, pointer_turn
from mass_distribution import shift_bounds
from parallel_analysis import analyze_verified, verified_scene_key
from physics import PARTIAL_HOLD, Settings, hold_credit
from placement import HeldObject, destination_clear, failed_release_frames, free_drop, landed_model, release_and_settle, release_start, suggested_spots
from presets import read_verified_map, save_verified_map, verified_map_path
from pose_explorer import PANEL_STYLE, PoseExplorer, result_label
from room_objects import ROOMS, household_objects
from replay import CLOSURE_COLLISION, RecordedTrial, ReplayPose, ReplaySimulator, VerifiedAngle, pad_span
from supplies import PREVIEW_SITES, cabinet_supplies
from workbench import FLOOR_Z, Workbench

logger = logging.getLogger(__name__)
_map_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="surface-map")
_map_build_locks = tuple(threading.Lock() for _ in range(32))
# Four viewer units per metre gives a walking speed of 0.5 m/s.
SCALE = 4.0
AUTO_DROP_SECONDS = 8
QUICK_SAMPLES = 192
HOME_SAMPLES = 384
FIRST_OBJECT = "Thread spool"
NOMINAL = "Nominal pose"
PRACTICE_DIR = Path(__file__).resolve().parent / "imports" / "grasp_practice"
PRACTICE_MODELS = {
    "Chamfered block": "01_chamfered_block.stl",
    "Doorstop wedge": "02_doorstop_wedge.stl",
    "Offset hex knob": "03_offset_hex_knob.stl",
    "Wide test block": "04_wide_test_block.stl",
}
LEGEND = """
<div style="padding:9px 9px;color:#36544d;font-size:11px;line-height:1.4">
<strong style="font-size:13px">Difficulty scale</strong>
<div style="height:6px;margin:6px 0 3px;border-radius:5px;
background:linear-gradient(90deg,#20a98b,#7ec97e,#efcd60,#f1914b,#d24d48)"></div>
<div style="display:flex;justify-content:space-between;font-variant-numeric:tabular-nums">
<span>0% · easy</span><span>50%</span><span>100% · hard</span></div>
<div style="margin-top:5px"><b style="color:#b85a50">Dark red</b> · No tested pose held.</div></div>"""


FAILURE_DETAILS = {
    "Ray misses object": "The closing line misses the object.",
    "No opposite contact": "The closing line does not find a second surface for the opposite jaw.",
    "Opening too narrow": "The object is wider than the jaws can open along this direction.",
    "Outside jaw opening": "The contact points do not both fit between the open jaws.",
    "Finger hits table": "The gripper intersects the support surface before it closes.",
    "Open gripper hits object": "The open gripper intersects the object before it closes.",
    CLOSURE_COLLISION: "A rigid finger or the crossbar hit the workpiece, or the gripper hit the support. Pad contact with the workpiece is expected.",
    "No two-pad grasp": "Both finger pads were not in contact when the jaws finished closing.",
    "Collision during lift": "The gripper encountered an obstruction while lifting.",
    "Collision during hold": "The gripper encountered an obstruction after lifting.",
    "Collision with neighboring object": "The jaws or the target hit another object in the scene.",
    "Centered open gripper is obstructed": "The open fingers or crossbar have insufficient clearance.",
    "No clear approach found": "The open gripper could not reach this placement without touching an obstruction.",
    "Motion blocked by solid geometry": "The recorded motion would intersect the object or its surroundings.",
    "Did not clear table": "The lowest part of the object did not maintain enough clearance above the support surface.",
    "Slipped or rotated": "The object moved, rotated or lost pad contact and did not settle between both pads.",
    PARTIAL_HOLD: "The object slipped or rotated, then settled while still suspended between both pads.",
}

GRIPPER_PART_NAMES = {
    "pad_l": "Left finger pad",
    "pad_r": "Right finger pad",
    "arm_l": "Left rigid finger",
    "arm_r": "Right rigid finger",
    "bridge": "Crossbar",
    "target": "Target object",
}


def obstruction_detail(contact):
    part = GRIPPER_PART_NAMES[contact.part]
    return f"**Blocking contact** · {part} ↔ {escape(contact.obstacle)}"


def margin_extent(direction, fraction, result):
    _, side, height, yaw = direction
    values = []
    if side or height:
        values.append(f"{fraction * result.mm:.2f} mm")
    if yaw:
        values.append(f"{fraction * result.degrees:.2f}°")
    return " + ".join(values)


@dataclass
class RoomState:
    objects: dict
    selected: str
    stock: dict
    builtin_names: frozenset
    cache: dict
    selections: dict
    count: int
    fixtures: dict
    locations: dict | None = None
    size: np.ndarray | None = None


@dataclass(eq=False)
class MapRequest:
    room: str
    obj: ObjectModel
    key: tuple
    obstacles: tuple
    scene: tuple
    full_scene: tuple
    cancel: threading.Event = field(default_factory=threading.Event)


class Viewer:
    def __init__(self, client, objects):
        self.client, self.scene, self.gui = client, client.scene, client.gui
        self.workshop_objects = objects
        self.room = "Bedroom"
        self.room_states = {}
        self.mass_shifts = WeakKeyDictionary()
        self.active_gripper = STANDARD
        state = self.new_room(self.room)
        self.stock, self.builtin_names = state.stock, state.builtin_names
        self.objects, self.obj = state.objects, state.objects[state.selected]
        self.result = None
        self.lock = threading.Lock()
        self.connected = True
        self.map_request = None
        self.map_worker_running = False
        self.map_progress_lock = threading.Lock()
        self.held = None
        self.held_turn_screen = None
        self.held_settings = None
        self.auto_timer = None
        self.hold_id = None
        self.layers, self.parts = [], {}
        self.field = None
        self.tilted_example = None
        self.offset_example = None
        self.dots = None
        self.site = 0
        self.choices = {}
        self.cache = {}
        self.last_replay = None
        self.failure_view = None
        self.failure_selection = None
        self.preview_pose = None
        self.mode = GRASP
        self.drag = self.drop_guide = None
        self.bench = Workbench(self.scene, SCALE, self.objects, self.select_item, self.stock, self.toggle_fixture, self.click_support, self.bind_drag, theme=self.room)
        self.station = self.scene.add_frame("/active", show_axes=False)
        self.root = self.scene.add_frame("/active/solid", show_axes=False)
        self.grip = self.scene.add_frame("/active/gripper", show_axes=False, visible=False)
        tool = gripper_model(self.active_gripper)
        for name, (offset, half) in tool.parts.items():
            color = tool.pad if name.startswith("pad") else tool.housing
            self.parts[name] = self.scene.add_box(
                "/active/gripper/" + name,
                color=color,
                dimensions=2 * np.array(half) * SCALE,
                position=np.array(offset) * SCALE,
            )
        self.mark = self.scene.add_icosphere(
            "/active/sample", radius=.001 * SCALE, color=(255, 244, 200), visible=False
        )
        self.activity = None
        self.selections = {}
        self.build_panel()
        self.station.position = self.bench.locations[self.obj.name] * SCALE
        self.display(self.saved_result(), reset_camera=True)
        self.queue_current_map()

    def new_room(self, room):
        if room == "Workshop":
            models = dict(self.workshop_objects)
            stock = cabinet_supplies()
            return RoomState(models, FIRST_OBJECT, stock, frozenset(models) | stock.keys(), {},
                             {}, DEFAULT_SAMPLES, {"left": 0., "right": 0., "shade": 0.})
        models = dict(household_objects(room))
        selected = "Travel clock" if room == "Bedroom" else "Tea tin"
        return RoomState(models, selected, {}, frozenset(models), {}, {}, HOME_SAMPLES, {"lamp": 1., "storage": 0.})

    def switch_room(self, target):
        if target == self.room:
            return
        if self.activity or self.held is not None or not self.lock.acquire(blocking=False):
            self.scene_choice.value = self.room
            return
        try:
            self.busy(True)
            self.room_states[self.room] = RoomState(
                self.objects, self.obj.name, self.stock, self.builtin_names,
                self.cache, self.selections, int(self.count.value), self.bench.open,
                self.bench.locations, self.bench.size)
            state = self.room_states.pop(target, None) or self.new_room(target)
            with self.client.atomic():
                self.room = self.bench.theme = target
                self.stock = self.bench.stock = state.stock
                self.builtin_names = state.builtin_names
                self.objects, self.obj = state.objects, state.objects[state.selected]
                self.cache, self.selections = state.cache, state.selections
                self.bench.locations, self.bench.size, self.bench.open = state.locations, state.size, state.fixtures
                self.bench.clear_guides()
                self.count.value = str(state.count)
                self.view.options = self.room_views()
                self.view.value = "Workbench"
                self.cabinet.visible = target == "Workshop"
                self.home_lamp.visible = self.storage.visible = target != "Workshop"
                self.storage.label = "Dresser drawer" if target == "Bedroom" else "Refrigerator door"
                self.update_workbench()
                self.display(self.saved_result(), reset_camera=True)
            self.queue_current_map()
        finally:
            self.busy(False)
            self.lock.release()

    def room_views(self):
        return ("Workbench",) + (("Cabinet",) if self.room == "Workshop" else ()) + ("Three-quarter", "Top", "Underside")

    def toggle_names(self):
        self.bench.names_visible = self.names.value
        self.bench.show(self.obj.name, self.view.value == "Workbench", self.table_toggle.value)

    def build_panel(self):
        self.scene_choice = self.gui.add_dropdown("Scene", ROOMS, initial_value=self.room)
        self.scene_choice.on_update(lambda e: self.switch_room(e.target.value) if e.client else None)
        with self.gui.add_folder("Mode", expand_by_default=True):
            self.gui.add_html('<div class="gs-action-grid"></div>')
            self.grasp_mode = self.gui.add_button(GRASP, icon=viser.Icon.HAND_GRAB)
            self.map_mode = self.gui.add_button(HEATMAP, icon=viser.Icon.MAP_PIN)
            self.grasp_mode.on_click(lambda e: self.set_tool(GRASP))
            self.map_mode.on_click(lambda e: self.set_tool(HEATMAP))
        self.gripper_choice = self.gui.add_dropdown("Gripper", GRIPPERS, initial_value=self.active_gripper)
        self.gripper_description = self.gui.add_markdown("")
        self.describe_gripper()
        self.gripper_choice.on_update(lambda e: self.change_gripper(e.target.value) if e.client else None)
        for key, mode in (("G", GRASP), ("H", HEATMAP)):
            self.gui.add_command(mode, hotkey=key).on_trigger(lambda e, m=mode: self.set_tool(m))

        self.gui.add_command("Analyze at selected resolution", hotkey="H", modifier="shift").on_trigger(
            lambda e: self.analyze_shortcut()
        )
        for key, label, operation in (("R", "Raise", "up"), ("F", "Lower", "down"),
                                      ("T", "Tip 15°", "tip"), ("Y", "Turn 15°", "turn"),
                                      ("Z", "Roll left 10°", "roll_left"), ("X", "Roll right 10°", "roll_right"),
                                      ("space", "Switch between moving and turning", "toggle")):
            command = self.gui.add_command(label + " held object", hotkey=key)

            @command.on_trigger
            async def adjust(e, action=operation):
                self.adjust_drag(action)

        @self.gui.add_command("Put down here", hotkey="P").on_trigger
        async def put_down(e):
            if self.activity == "drag":
                self.release_drag()
            elif self.activity == "place":
                await asyncio.to_thread(self.put_down_here, self.hold_id)

        @self.gui.add_command("Reset object orientation", hotkey="0").on_trigger
        async def reset_orientation(e):
            if self.activity in ("drag", "place"):
                self.adjust_drag("reset")
            elif self.activity is None:
                await asyncio.to_thread(self.reset_resting_orientation, self.obj)

        @self.gui.add_command("Cancel grab", hotkey="escape").on_trigger
        async def cancel(e):
            if self.activity == "drag" and self.drag is not None:
                self.end_free_drag(restore=True)
            elif self.activity == "place":
                self.cancel_placement()

        self.gui.add_html(PANEL_STYLE)
        self.heading = self.gui.add_html("")
        self.status = self.gui.add_markdown("")
        self.replay_measurement = self.gui.add_markdown("", visible=False)
        self.analysis_status = self.gui.add_markdown("", visible=False)
        self.progress = self.gui.add_progress_bar(0, visible=False, color="teal")
        self.replay_result = self.gui.add_markdown("", visible=False)

        self.select = self.gui.add_dropdown("Object", tuple(self.objects), initial_value=self.obj.name)
        self.remove_import = self.gui.add_button("Remove imported object", color="red", visible=False,
            hint="Remove this object from the scene. The source file stays available.")
        self.remove_import.on_click(lambda e: self.remove_imported_object(self.obj))
        self.room_panel = self.gui.add_folder(None)
        with self.room_panel:
            self.focus = self.gui.add_button("Inspect selected object", icon=viser.Icon.FOCUS_2, color="teal")
            self.focus.on_click(lambda e: self.select_item(self.select.value))
            self.compare = self.gui.add_checkbox("Compare heatmaps", False)
            with self.gui.add_folder("Objects & furniture", expand_by_default=False):
                self.names = self.gui.add_checkbox("Show object names", False)
                self.names.on_update(lambda e: self.toggle_names() if e.client else None)
                self.home_lamp = self.gui.add_button("Toggle room lamp", visible=self.room != "Workshop")
                self.home_lamp.on_click(lambda e: self.toggle_fixture("lamp"))
                self.storage = self.gui.add_button("Dresser drawer", visible=self.room != "Workshop")
                self.storage.on_click(lambda e: self.toggle_fixture("storage"))
                self.cabinet = self.gui.add_button("Open cabinet", icon=viser.Icon.DOOR, visible=self.room == "Workshop")
                self.cabinet.on_click(lambda e: self.open_cabinet())
                self.swap_target = self.gui.add_dropdown("Swap with", tuple(n for n in self.objects if n != self.obj.name))
                swap = self.gui.add_button("Swap object positions")
                swap.on_click(lambda e: self.swap_stations())
            with self.gui.add_folder("Import object", expand_by_default=False):
                self.practice_files = {
                    name: PRACTICE_DIR / filename
                    for name, filename in PRACTICE_MODELS.items()
                    if (PRACTICE_DIR / filename).is_file()
                }
                self.practice_inputs = []
                if self.practice_files:
                    sample = self.gui.add_dropdown("Practice model", tuple(self.practice_files))
                    add_sample = self.gui.add_button("Import practice model", color="teal")
                    add_sample.on_click(lambda e: self.load_file(practice=sample.value))
                    self.practice_inputs.extend((sample, add_sample))
                self.gui.add_markdown("Custom file · One closed, convex STL or OBJ, up to 10 MB.")
                self.units = self.gui.add_dropdown("File unit", ("mm", "cm", "m"))
                self.upload = self.gui.add_upload_button("Import STL / OBJ", mime_type=".stl,.obj")

        self.inspect_panel = self.gui.add_folder(None, visible=False)
        with self.inspect_panel:
            self.site_panel = self.gui.add_folder(None)
            with self.site_panel:
                self.detail = self.gui.add_html("")
                self.pose_diagnosis = self.gui.add_markdown("", visible=False)
                self.preview_key = self.gui.add_html("", visible=False)
                self.pose_explorer = PoseExplorer(
                    self.gui, self.scene, SCALE, self.choose_visual_pose, self.change_pose_page,
                )
                self.fit_pose = self.gui.add_button("Fit gripper in view", icon=viser.Icon.FOCUS_2)
                with self.gui.add_folder("Try this grasp", expand_by_default=True):
                    self.gui.add_html('<div class="gs-action-grid"></div>')
                    self.play = self.gui.add_button("Play grasp", color="teal", icon=viser.Icon.PLAYER_PLAY)
                    self.pickup = self.gui.add_button("Pick up & move", icon=viser.Icon.HAND_GRAB)
                    self.nearby_grasp = self.gui.add_button("Inspect nearest stable grasp", visible=False)
                with self.gui.add_folder("Pose details", expand_by_default=False):
                    self.angle = self.gui.add_dropdown("Gripper pose", ("—",),
                        hint="Exact closing direction and roll in degrees.")
                    self.show = self.gui.add_checkbox("Show gripper in scene", True)
                    self.error = self.gui.add_dropdown("Trial", (NOMINAL,))
                    self.trial_text = self.gui.add_markdown("", visible=False)
                    self.show_lift = self.gui.add_checkbox("Show lift in replay", True)
                    self.tilt_button = self.gui.add_button("Inspect a tilted grasp")
                    self.offset_button = self.gui.add_button("Inspect an off-center grasp")
                with self.gui.add_folder("Trial outcomes", expand_by_default=False):
                    self.breakdown = self.gui.add_markdown("")
                self.gui.add_html(LEGEND)
            self.run = self.gui.add_button("Analyze surface", color="teal", icon=viser.Icon.SCAN)
            with self.gui.add_folder("Analysis settings", expand_by_default=False):
                self.count = self.gui.add_dropdown("Surface samples", tuple(map(str, SAMPLE_COUNTS)), initial_value=str(self.default_count(self.obj.name)))
                self.mass = self.gui.add_number("Mass (g)", 120, min=10, max=1000, step=10)
                self.mass_shift = self.gui.add_number(
                    "Center of mass shift (mm)", 0.0, step=0.1,
                    hint="Negative shifts mass toward the original base. Zero uses uniform density.",
                )
                self.mass_height = self.gui.add_markdown("")
                self.mu = self.gui.add_number("Pad friction", 0.55, min=0.05, max=1.5, step=0.05)
                self.force = self.gui.add_number("Grip force (N)", 14.0, min=1.0, max=40.0, step=1.0)
                self.mm = self.gui.add_number("Position error (mm)", 2.0, min=0.25, max=8.0, step=0.25)
                self.deg = self.gui.add_number("Angle error (°)", 4.0, min=1.0, max=20.0, step=1.0)
            with self.gui.add_folder("View options", expand_by_default=False):
                self.view = self.gui.add_dropdown("View", self.room_views())
                self.show_sites = self.gui.add_checkbox("Show tested sites", False)
                self.table_toggle = self.gui.add_checkbox("Show room geometry", True)
        self.put_away = self.gui.add_button("Return to cabinet", visible=False)
        self.put_away.on_click(lambda e: self.store_supply())

        self.place_panel = self.gui.add_folder(None, visible=False)
        with self.place_panel:
            self.destination = self.gui.add_dropdown("Landing surface", ("Table", "Floor"))
            self.release_angle = self.gui.add_dropdown("Release roll", ("0°", "30°", "60°", "90°"))
            self.put_down = self.gui.add_button("Put down here (P)", color="teal")
            self.put_down.on_click(lambda e: self.put_down_here(self.hold_id))
            self.reset_turn = self.gui.add_button("Reset orientation (0)")
            self.reset_turn.on_click(lambda e: self.adjust_drag("reset"))
            self.auto_putdown = self.gui.add_checkbox(f"Auto put down after {AUTO_DROP_SECONDS} s idle", True)
            for control in (self.auto_putdown, self.release_angle):
                control.on_update(lambda e: self.refresh_auto_putdown() if e.client else None)
            self.auto_refresh = self.gui.add_checkbox("Analyze after settling", True)
            self.auto_refresh.on_update(lambda e: self.refresh_auto_putdown() if e.client else None)
            self.cancel_place = self.gui.add_button("Cancel placement", icon=viser.Icon.ARROW_BACK_UP)
        self.overview = self.gui.add_button("Back to room", icon=viser.Icon.ARROW_LEFT, color="gray", order=-1, visible=False)

        self.inputs = [self.scene_choice, self.gripper_choice, self.names, self.storage, self.home_lamp, self.focus, self.cabinet, swap, self.swap_target, self.compare, self.select,
            *self.practice_inputs, self.units, self.upload, self.mass, self.mass_shift, self.mu, self.force, self.count, self.mm, self.deg,
            self.run, self.show_sites, self.tilt_button, self.offset_button, self.view, self.table_toggle,
            self.angle, self.error, self.show, self.show_lift, self.grasp_mode, self.map_mode, self.play, self.pickup,
            self.fit_pose, self.nearby_grasp, *self.pose_explorer.controls, self.put_away, self.remove_import, self.overview]
        self.overview.on_click(lambda e: self.set_view("Workbench"))
        self.destination.on_update(lambda e: self.aim_if_idle(e.target.value.lower()) if e.client else None)
        self.cancel_place.on_click(lambda e: self.cancel_placement())
        self.select.on_update(lambda e: self.select_item(e.target.value) if e.client else None)
        self.upload.on_upload(lambda e: self.load_file())
        self.compare.on_update(lambda e: self.compare_maps() if e.client else None)
        self.pickup.on_click(lambda e: self.replay(placing=True))
        self.play.on_click(lambda e: self.replay())
        self.fit_pose.on_click(lambda e: self.fit_selected_pose())
        self.nearby_grasp.on_click(lambda e: self.inspect_nearest_grasp())
        self.angle.on_update(lambda e: self.inspect_angle() if e.client else None)
        self.error.on_update(lambda e: self.preview() if e.client else None)
        self.show.on_update(lambda e: self.preview() if e.client else None)
        self.tilt_button.on_click(lambda e: self.inspect_example(self.tilted_example))
        self.offset_button.on_click(lambda e: self.inspect_example(self.offset_example))
        self.show_sites.on_update(lambda e: self.toggle_sites())
        self.table_toggle.on_update(lambda e: self.bench.show(self.obj.name, self.view.value == "Workbench", self.table_toggle.value))
        self.view.on_update(lambda e: self.set_view(e.target.value) if e.client else None)
        self.run.on_click(lambda e: self.run_analysis())
        self.mass_shift.on_update(lambda e: self.change_mass_shift() if e.client else None)
        for control in (self.mass, self.mu, self.force, self.count, self.mm, self.deg):
            control.on_update(lambda e: self.run_analysis() if e.client else None)

    def bind_drag(self, name, node):
        node.remove_drag_callback()

        @node.on_drag
        async def drag(event):
            self.handle_free_drag(name, event)
        node.on_drag("right")(drag)

    def analyze_shortcut(self):
        self.set_tool(HEATMAP)

    def set_tool(self, mode):
        if self.activity is not None or not self.lock.acquire(blocking=False):
            return
        try:
            self.mode = mode
            self.bench.compare = self.compare.value and mode == HEATMAP
            overview = self.view.value == "Workbench"
            if overview and self.bench.compare:
                self.prepare_comparison()
            self.bench.show(self.obj.name, overview, self.table_toggle.value)
            self.grip.visible = False
            self.clear_failure_picture()
            if mode == HEATMAP:
                cached = self.saved_result()
                if cached is not self.result:
                    self.display(cached, keep_camera=True)
                elif not overview:
                    self.preview()
                self.queue_current_map()
            self.status_update()
        finally:
            self.lock.release()

    def handle_free_drag(self, name, event):
        if event.phase == "start":
            if self.activity is not None or not self.lock.acquire(blocking=False):
                return
            try:
                if name not in self.objects:
                    self.lock.release()
                    return
                source = self.bench.locations[name].copy()
                hit = np.asarray(event.start_position) / SCALE
                self.drag = FreeDrag(name, event.target, source, hit - source, hit,
                                     source.copy(), self.objects[name].mesh.bounds.copy())
                self.drag.surface = "floor" if source[2] < -.1 else "table"
                self.drag.position[2] += self.drag.height
                self.drag.rotating = event.button == "right"
                self.drag.screen = np.asarray(event.start_screen_pos)
                self.busy(True)
                self.set_activity("drag")
                self.bench.labels[name].visible = False
                self.mark.visible = self.grip.visible = False
                radius = max(.014, min(.055, max(self.objects[name].mesh.extents[:2]) * .52))
                ring = trimesh.creation.annulus(r_min=radius*.87, r_max=radius, height=.0005, sections=40)
                self.drop_guide = self.scene.add_mesh_simple("/drag/landing", ring.vertices*SCALE, ring.faces,
                    cast_shadow=False, receive_shadow=False)
            except Exception:
                self.end_free_drag(restore=True)
                raise
        drag = self.drag
        if drag is None or drag.target is not event.target or self.activity != "drag":
            return
        drag.pointer = np.asarray(event.end_position) / SCALE
        screen = np.asarray(event.end_screen_pos)
        delta = screen - drag.screen
        if drag.rotating:
            if np.any(delta):
                self.turn_free_drag(self.screen_turn(delta))
        elif np.any(drag.pointer_offset):
            # Rejoin the cursor smoothly after rotation.
            travel = np.hypot(delta[0] * self.client.camera.aspect, delta[1])
            drag.pointer_offset *= np.exp(-20. * travel)
        drag.screen = screen
        self.update_free_drag(from_pointer=not drag.rotating)
        if event.phase == "end":
            self.release_drag()

    def release_drag(self):
        drag = self.drag
        if drag is None or self.activity != "drag":
            return
        if drag.reason:
            reason = drag.reason
            self.end_free_drag(restore=True)
            self.status.content = f"Returned to start. {escape(reason)}"
        else:
            self.set_activity("drop")
            self.status.content = "Released · Waiting for stable contact"
            asyncio.get_running_loop().run_in_executor(None, self.finish_free_drag, drag)

    def camera_rotation(self):
        return Rotation.from_quat(self.client.camera.wxyz, scalar_first=True)

    def screen_turn(self, delta):
        return pointer_turn(delta, self.client.camera.aspect, self.camera_rotation())

    def key_turn(self, action):
        view = self.camera_rotation()
        if action == "tip":
            return Rotation.from_rotvec(view.apply([np.deg2rad(15.), 0., 0.]))
        if action == "turn":
            return Rotation.from_rotvec([0., 0., np.deg2rad(15.)])
        angle = -10. if action == "roll_left" else 10.
        return Rotation.from_rotvec(view.apply([0., 0., np.deg2rad(angle)]))

    def turn_free_drag(self, turn):
        drag = self.drag
        rotation, bounds, position = drag.turned_pose(self.objects[drag.name], turn)
        if (self.bench.obstruction(position, bounds) or
                not can_carry(drag.name, position, bounds, self.bench.size, self.objects, self.bench.locations)):
            return False
        drag.rotation, drag.bounds, drag.position = rotation, bounds, position
        drag.height = position[2] - (FLOOR_Z if drag.surface == "floor" else 0.)
        return True

    def reset_turn_for(self, obj, current_turn):
        original_to_current = current_turn * getattr(obj, "scene_rotation", Rotation.identity())
        return original_to_current.inv()

    def reset_resting_orientation(self, selected):
        if not self.lock.acquire(blocking=False):
            return
        try:
            if self.activity is not None or self.obj is not selected:
                return
            original = getattr(selected, "original_model", selected)
            if selected is not original:
                at = self.bench.locations[selected.name]
                surface = "floor" if at[2] < -.1 else "table"
                reason = landing_error(selected.name, at, original.mesh.bounds, surface,
                                       self.bench.size, self.objects, self.bench.locations)
                reason = reason or self.bench.obstruction(at, original.mesh.bounds)
                if reason:
                    self.status.content = f"Cannot reset here. {escape(reason)}"
                    return
                self.invalidate_pose(selected.name)
                self.objects[selected.name] = self.obj = original
                self.update_workbench(moved=selected.name)
                self.display(self.saved_result(), keep_camera=True)
                self.queue_current_map()
            self.status.content = f"**{escape(selected.name)}** · Original orientation restored."
        finally:
            self.lock.release()

    def adjust_drag(self, action):
        turn_keys = ("tip", "turn", "roll_left", "roll_right")
        if self.activity == "place" and self.held is not None and action in (*turn_keys, "reset"):
            if self.lock.acquire(blocking=False):
                try:
                    if self.activity == "place" and self.held is not None:
                        self.arm_auto_putdown()
                        if action == "reset":
                            if self.turn_held(self.reset_turn_for(self.obj, self.held.rotation)):
                                self.status.content = "Original orientation restored · P to put down here."
                        else:
                            self.turn_held(self.key_turn(action))
                finally:
                    self.lock.release()
            return
        drag = self.drag
        if self.activity != "drag" or drag is None:
            return
        if action in ("up", "down"):
            step = .025 if action == "up" else -.025
            drag.height = float(np.clip(drag.height + step, .005, .28))
            drag.position[2] = drag.height + (FLOOR_Z if drag.surface == "floor" else 0.)
        elif action == "reset":
            obj = self.objects[drag.name]
            if not self.turn_free_drag(self.reset_turn_for(obj, drag.rotation)):
                self.status.content = "Move to a clearer spot to reset the orientation."
                return
        elif action == "toggle":
            drag.rotating = not drag.rotating
        else:
            self.turn_free_drag(self.key_turn(action))
        drag.reanchor_pointer(self.client.camera.position / SCALE, self.camera_rotation().apply([0., 0., 1.]))
        self.update_free_drag(from_pointer=False)

    def update_free_drag(self, from_pointer=True):
        drag = self.drag
        target = (drag.surface, drag.position)
        if from_pointer:
            anchor = drag.rotation.apply(drag.anchor)
            anchor[2] -= drag.bounds[0, 2]
            target = drag_position(self.client.camera.position / SCALE, drag.pointer + drag.pointer_offset,
                                   anchor, drag.height, self.bench.size)
        if target is None:
            drag.reason = "Point at the table or floor."
            self.drop_guide.visible = False
        else:
            surface, position = target
            level = FLOOR_Z if surface == "floor" else 0.
            drag.reason = landing_error(drag.name, position, drag.bounds, surface, self.bench.size,
                                        self.objects, self.bench.locations)
            drag.reason = drag.reason or self.bench.obstruction(np.r_[position[:2], level], drag.bounds)
            with self.client.atomic():
                self.drop_guide.visible = True
                self.drop_guide.position = np.r_[position[:2] + drag.bounds[:, :2].mean(axis=0), level + .001] * SCALE
                self.drop_guide.color = (208, 66, 57) if drag.reason else (12, 145, 115)
                if (not self.bench.obstruction(position, drag.bounds) and
                    (not drag.reason or can_carry(drag.name, position, drag.bounds, self.bench.size,
                                                  self.objects, self.bench.locations))):
                    drag.surface, drag.position = surface, position
                    origin = position - [0., 0., drag.bounds[0, 2]]
                    self.draw_drag(drag, origin, drag.rotation.as_quat(scalar_first=True))
        action = "Turning" if drag.rotating else "Moving"
        detail = escape(drag.reason.rstrip(".")) if drag.reason else f"Release on {drag.surface} · {drag.height*1000:.0f} mm high"
        self.status.content = (f"**{action} {escape(drag.name)}** · {detail}. "
                               "P puts down · 0 resets orientation · Space switches move/turn · Z/X roll · R/F height · Esc cancels.")

    def draw_drag(self, drag, at, rotation=None):
        node = self.root if self.obj.name == drag.name else drag.target
        origin = drag.source if node is self.root else np.zeros(3)
        node.position = (at - origin) * SCALE
        if rotation is not None:
            node.wxyz = rotation

    def end_free_drag(self, restore):
        try:
            if self.drop_guide is not None:
                self.drop_guide.remove()
                self.drop_guide = None
            if restore and self.drag is not None:
                self.draw_drag(self.drag, self.drag.source, (1., 0., 0., 0.))
            self.drag = None
            self.activity = None
            self.bench.show(self.obj.name, self.view.value == "Workbench", self.table_toggle.value)
            self.busy(False)
            self.status_update()
        finally:
            self.lock.release()

    def finish_free_drag(self, drag):
        committed = False
        try:
            obj = self.objects[drag.name]
            plane = drag.position.copy()
            plane[2] = FLOOR_Z if drag.surface == "floor" else 0.
            neighbors = self.bench.neighbors(drag.name, self.objects)
            neighbors = [(other, delta + drag.source - plane) for other, delta in neighbors]
            frames = free_drop(obj, self.key()[1], drag.height, neighbors, drag.rotation)
            new_obj, at = landed_model(obj, *frames[-1][:2], plane)
            reason = landing_error(drag.name, at, new_obj.mesh.bounds, drag.surface, self.bench.size, self.objects, self.bench.locations)
            reason = reason or self.bench.obstruction(at, new_obj.mesh.bounds)
            if reason:
                raise ValueError(reason)
            for center, quat, _, _ in frames:
                if not self.connected:
                    raise InterruptedError
                rotation = Rotation.from_quat(quat, scalar_first=True)
                self.draw_drag(drag, plane + center - rotation.apply(obj.com), quat)
                time.sleep(.020)
            self.invalidate_pose(drag.name)
            self.objects[drag.name] = self.obj = new_obj
            self.bench.locations[drag.name] = at
            self.update_workbench(moved=drag.name)
            committed = True
            self.put_away.visible = drag.name in self.stock
            self.display(None, keep_camera=True)
            self.queue_current_map()
            message = f"**{escape(drag.name)} settled on the {drag.surface}.**"
        except InterruptedError:
            message = ""
        except ValueError as exc:
            message = f"Returned to start. {escape(str(exc))}"
        except Exception:
            logger.exception("Free placement failed")
            message = "Could not finish placement. Try another spot."
        finally:
            self.end_free_drag(restore=not committed)
        if message:
            self.status.content = message

    def sync_panel(self):
        room_view = self.view.value in ("Workbench", "Cabinet")
        stage = self.activity or ("room" if room_view else "inspect")
        on_floor = self.bench.locations[self.obj.name][2] < -.1
        support = "Floor" if on_floor else "Table"
        title = self.obj.name
        if stage in ("drag", "drop"):
            title = self.drag.name
            where = "Free grasp" if stage == "drag" else "Settling"
        elif stage == "room":
            title = "Supply cabinet" if self.view.value == "Cabinet" else self.room
            where = f"{len(self.objects)} objects in the room"
        else:
            where = {"inspect": f"{'Grasp object' if self.mode == GRASP else 'Inspect surface'} · {support}",
                     "grasp": "Testing grasp",
                     "place": "Choose a landing spot", "transfer": "Placing object"}[stage]
        with self.client.atomic():
            self.heading.content = cursor_style(self.mode == GRASP or stage in ("drag", "drop"), stage in ("drag", "place")) + (
                f'<div class="gs-header"><small>{escape(where)}</small><strong>{escape(title)}</strong></div>'
            )
            self.grasp_mode.color = "teal" if self.mode == GRASP else "gray"
            self.map_mode.color = "teal" if self.mode == HEATMAP else "gray"
            self.select.visible = stage == "inspect" or (stage == "room" and self.view.value == "Workbench")
            self.remove_import.visible = self.select.visible and self.obj.name not in self.builtin_names
            self.room_panel.visible = stage == "room"
            self.inspect_panel.visible = stage == "inspect" and self.mode == HEATMAP
            self.raw.visible = self.mode == GRASP or self.field is None
            if self.map_layer is not None:
                self.map_layer.visible = self.mode == HEATMAP
            self.compare.visible = self.mode == HEATMAP
            if self.dots is not None:
                self.dots.visible = self.mode == HEATMAP and self.show_sites.value
            if self.activity is None:
                self.mark.visible = self.mode == HEATMAP and self.site is not None and not room_view
            self.put_away.visible = self.obj.name in self.stock and stage == "inspect"
            self.site_panel.visible = self.result is not None
            self.place_panel.visible = stage == "place"
            self.overview.visible = stage == "inspect" or (stage == "room" and self.view.value == "Cabinet")
            self.focus.visible = self.view.value == "Workbench"
            self.replay_result.visible = stage == "inspect" and self.last_replay == (self.site, self.angle.value, self.error.value)
            if stage != "inspect" or self.mode != HEATMAP:
                self.pose_explorer.arrows.visible = False
                if self.activity is None:
                    self.grip.visible = False

    def set_activity(self, activity):
        if self.activity == "place" and activity != "place":
            self.hold_id = None
            self.stop_auto_putdown()
            self.bench.clear_guides()
            self.bind_held_turn(False)
        elif activity == "place" and self.activity != "place":
            self.hold_id = object()
            self.bind_held_turn(True)
        self.activity = activity
        if activity != "grasp":
            self.replay_measurement.visible = False
        self.sync_panel()

    def bind_held_turn(self, enable):
        self.held_turn_screen = None
        for node in (self.raw, self.map_layer, *self.parts.values()):
            if node is None:
                continue
            node.remove_drag_callback()
            if enable:
                node.on_drag("left")(self.handle_held_turn)
                node.on_drag("right")(self.handle_held_turn)
        if not enable:
            self.bind_drag(self.obj.name, self.raw)
            if self.map_layer is not None:
                self.bind_drag(self.obj.name, self.map_layer)

    async def handle_held_turn(self, event):
        hold_id = self.hold_id
        if self.activity != "place":
            return
        if not self.lock.acquire(blocking=False):
            # Never drop mouse-up: it resumes the inactivity timer.
            if event.phase not in ("start", "end"):
                return
            await asyncio.to_thread(self.lock.acquire)
        try:
            if self.activity != "place" or self.hold_id is not hold_id:
                return
            if event.phase == "start":
                self.stop_auto_putdown()
                self.held_turn_screen = np.asarray(event.start_screen_pos)
            if self.held_turn_screen is None:
                return
            screen = np.asarray(event.end_screen_pos)
            delta = screen - self.held_turn_screen
            self.held_turn_screen = None if event.phase == "end" else screen
            if np.any(delta):
                self.turn_held(self.screen_turn(delta))
            if event.phase == "end":
                self.arm_auto_putdown()
        finally:
            self.lock.release()

    def turn_held(self, turn):
        held = self.held.turned(self.obj, turn)
        origin = held.center - held.rotation.apply(self.obj.com)
        station = self.bench.locations[self.obj.name]
        vertices = held.rotation.apply(self.obj.mesh.vertices)
        bounds = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
        bottom = station + origin + [0., 0., bounds[0, 2]]
        if (self.bench.obstruction(bottom, bounds) or
                not can_carry(self.obj.name, bottom, bounds, self.bench.size, self.objects, self.bench.locations)):
            self.status.content = "The object needs more clearance to turn this way."
            return
        jaw = held.gripper
        neighbors = self.bench.neighbors(self.obj.name, self.objects)
        for name, (local, half) in gripper_model(jaw.gripper).parts.items():
            local = np.array(local) + [jaw_displacement(name, held.slides), 0., 0.]
            center = jaw.origin + jaw.rotation @ local
            extent = abs(jaw.rotation) @ half
            base = station + center - [0., 0., extent[2]]
            if (self.bench.obstruction(base, np.array([-extent, extent])) or
                    any(obj.box_hits(center - at, jaw.rotation, half) for obj, at in neighbors)):
                self.status.content = "The gripper needs more clearance to turn this way."
                return
        self.held = held
        with self.client.atomic():
            self.root.position = origin * SCALE
            self.root.wxyz = held.rotation.as_quat(scalar_first=True)
            self.place_gripper(jaw, close=held.slides, pads=held.pads)
        self.status.content = "Holding this orientation. Drag to turn · Z/X roll · P puts down here · 0 resets orientation."
        return True

    def describe_gripper(self):
        tool = gripper_model(self.active_gripper)
        _, half = tool.parts["pad_l"]
        self.gripper_description.content = (
            f"**{tool.gap * 1000:g} mm opening** · "
            f"{2 * half[1] * 1000:g} × {2 * half[2] * 1000:g} mm pads"
        )

    def change_gripper(self, name):
        if name == self.active_gripper:
            return
        if self.activity is not None or self.held is not None or not self.lock.acquire(blocking=False):
            self.gripper_choice.value = self.active_gripper
            return
        try:
            self.busy(True)
            self.active_gripper = name
            self.describe_gripper()
            tool = gripper_model(name)
            for part, (center, half) in tool.parts.items():
                handle = self.parts[part]
                handle.position = np.array(center) * SCALE
                handle.dimensions = 2 * np.array(half) * SCALE
                handle.color = tool.pad if part.startswith("pad") else tool.housing
            self.display(self.saved_result(), keep_camera=True)
            self.queue_current_map()
        finally:
            self.busy(False)
            self.lock.release()

    def refresh_mass_controls(self):
        original = getattr(self.obj, "original_model", self.obj)
        shift = self.mass_shifts.get(original, 0.)
        low, high = shift_bounds(original)
        self.mass_shift.min = float(np.ceil(low * 10000) / 10)
        self.mass_shift.max = float(np.floor(high * 10000) / 10)
        self.mass_shift.value = shift * 1000
        self.mass_height.content = (
            f"**Upright center of mass** · {(original.com[2] + shift) * 1000:.1f} mm above base."
        )

    def change_mass_shift(self):
        original = getattr(self.obj, "original_model", self.obj)
        value = float(self.mass_shift.value)
        if np.isfinite(value):
            value = float(np.clip(value, self.mass_shift.min, self.mass_shift.max))
            self.mass_shifts[original] = value / 1000
        self.refresh_mass_controls()
        self.run_analysis()

    def key(self):
        original = getattr(self.obj, "original_model", self.obj)
        return (
            self.obj.name,
            Settings(self.mass.value / 1000, self.mu.value, self.force.value,
                     self.mass_shifts.get(original, 0.), self.active_gripper),
            int(self.count.value),
            self.mm.value,
            self.deg.value,
        )

    def grasp_neighbors(self, key):
        name, settings, _, mm, degrees = key
        return self.bench.grasp_neighbors(name, self.objects, settings.gripper, mm, degrees)

    def scene_key(self, key):
        return verified_scene_key(self.grasp_neighbors(key))

    def map_for(self, key):
        result = self.cache.get(key)
        if result is not None and result.verified_scene == self.scene_key(key):
            return result
        return None

    def status_update(self):
        current = self.result is not None and self.map_for(self.key()) is self.result
        self.run.visible = not current and self.map_request is None
        self.sync_panel()
        if self.activity is not None:
            return
        if self.view.value == "Cabinet":
            self.status.content = "Click a supply to bring it to the table and inspect its surface."
        elif self.mode == GRASP:
            self.status.content = "W/A/S/D move the camera. Left-drag to carry, right-drag to turn. Click to test a grasp · P puts down · 0 resets orientation · H for difficulty."
        elif self.view.value == "Workbench":
            self.status.content = "Click a workpiece to inspect difficulty at that point."
        elif self.result is None:
            self.status.content = ("Drag to move this object while the heatmap loads." if self.map_request is not None
                                   else "Analyze surface to verify each sampled pose before playback.")
        elif not current:
            self.status.content = f"Showing the previous {len(self.result.angles):,}-site map while the new settings are checked."
            if self.result.settings.mass_center_shift != self.key()[1].mass_center_shift:
                self.status.content += " The map still uses the previous center of mass."
        else:
            reused = f" {self.result.reused_sites:,} sites reused." if self.result.reused_sites else ""
            self.status.content = (
                f"**{self.held_sites:,} / {len(self.result.angles):,} sites** had a successful grasp "
                f"(including partial holds). All sampled poses verified with both jaws.{reused} Click a point to inspect it."
            )

    def prepare_comparison(self):
        self.bench.compare = self.compare.value and self.mode == HEATMAP
        if not self.bench.compare:
            return
        # Use the displayed map's requested density, not its raised site count.
        key = next((k for k, r in self.cache.items() if r is self.result), None)
        settings = key[1:] if key else (
            (Settings(), self.default_count(self.obj.name), 2.0, 4.0) if self.result is not None else self.key()[1:]
        )
        for name, obj in self.objects.items():
            if name == self.obj.name:
                continue
            original = getattr(obj, "original_model", obj)
            local = replace(settings[0], mass_center_shift=self.mass_shifts.get(original, 0.))
            cache_key = (name, local, *settings[1:])
            result = self.map_for(cache_key)
            if result is None:
                scene = self.scene_key(cache_key)
                result = self.load_cached_map(obj, *cache_key[1:], scene)
                if result is not None:
                    self.remember_map(cache_key, result)
            previous = self.bench.maps.get(name)
            if previous is None and result is None:
                continue
            if previous is None or previous[1] is not result:
                self.bench.color_item(name, result, Heatmap(result).mesh if result else None)

    def compare_maps(self):
        if self.held is not None or not self.lock.acquire(blocking=False):
            return
        try:
            self.busy(True)
            self.view.value = "Workbench"
            self.reset_camera()
        finally:
            self.busy(False)
            self.lock.release()

    def default_count(self, name):
        if name not in self.builtin_names:
            return QUICK_SAMPLES
        if self.room != "Workshop":
            return HOME_SAMPLES
        return PREVIEW_SITES if name in self.stock else DEFAULT_SAMPLES

    def animate_fixture(self, key, target):
        start = self.bench.open[key]
        if start != target:
            for t in np.linspace(0., 1., 12):
                if not self.connected:
                    break
                with self.client.atomic():
                    self.bench.pose_fixture(key, start+(target-start)*t*t*(3-2*t))
                time.sleep(.023)

    def toggle_fixture(self, key):
        if self.held is not None or not self.lock.acquire(blocking=False):
            return
        try:
            self.busy(True)
            if key == "table":
                if self.view.value != "Workbench":
                    self.view.value = "Workbench"
                    self.reset_camera()
            else:
                self.animate_fixture(key, float(self.bench.open[key] < .5))
        finally:
            self.busy(False)
            self.lock.release()

    def open_cabinet(self):
        if self.held is not None or not self.lock.acquire(blocking=False):
            return
        try:
            self.busy(True)
            self.view.value = "Cabinet"
            self.reset_camera()
            for key in ("left","right"):
                self.animate_fixture(key, 1.)
        finally:
            self.busy(False)
            self.lock.release()

    def update_workbench(self, moved=None):
        if moved is None:
            self.bench.build(self.objects)
        else:
            self.bench.update_item(self.objects[moved])
        self.select.options = tuple(self.objects)
        self.select.value = self.obj.name
        self.station.position = self.bench.locations[self.obj.name] * SCALE
        self.swap_target.options = tuple(n for n in self.objects if n != self.obj.name)

    def swap_stations(self):
        if self.held is not None or not self.lock.acquire(blocking=False):
            return
        try:
            names = list(self.objects)
            a, b = names.index(self.obj.name), names.index(self.swap_target.value)
            loc = self.bench.locations
            loc[names[a]], loc[names[b]] = loc[names[b]], loc[names[a]]
            names[a], names[b] = names[b], names[a]
            self.objects = {n: self.objects[n] for n in names}
            self.update_workbench()
            self.view.value = "Workbench"
            self.display(self.saved_result(), reset_camera=True)
            self.queue_current_map()
        finally:
            self.lock.release()

    def store_supply(self):
        if self.held is not None or not self.lock.acquire(blocking=False):
            return
        try:
            if self.obj.name not in self.stock:
                return
            self.invalidate_pose(self.obj.name)
            del self.objects[self.obj.name]
            if int(self.count.value) == PREVIEW_SITES:
                self.count.value = str(DEFAULT_SAMPLES)
            self.obj = self.objects[FIRST_OBJECT]
            self.update_workbench()
            self.show_selected_object()
            self.view.value = "Cabinet"
            self.reset_camera()
        finally:
            self.lock.release()

    def remove_imported_object(self, selected):
        if not self.lock.acquire(blocking=False):
            return
        try:
            name = selected.name
            if (self.activity is not None or self.held is not None or self.obj is not selected
                    or name in self.builtin_names):
                return
            self.busy(True)
            from_room = self.view.value == "Workbench"
            with self.client.atomic():
                self.invalidate_pose(name)
                previous_count = self.default_count(name)
                del self.objects[name]
                self.obj = next((obj for key, obj in self.objects.items() if key not in self.builtin_names),
                                next(iter(self.objects.values())))
                if int(self.count.value) == previous_count:
                    self.count.value = str(self.default_count(self.obj.name))
                self.view.value = "Workbench"
                self.update_workbench()
                self.display(self.saved_result(), reset_camera=not from_room, keep_camera=from_room)
                self.queue_current_map()
                self.status.content = f"Removed **{escape(name)}** from this scene."
        finally:
            self.busy(False)
            self.lock.release()

    def select_item(self, name, event=None):
        if self.activity == "place":
            self.status.content = f"**{escape(name)} occupies that spot.** Choose an empty spot or a ring."
            return
        if self.held is not None:
            return
        # Let an in-flight mode/map commit finish before applying the choice.
        acquired = self.lock.acquire(timeout=1.) if event is None else self.lock.acquire(blocking=False)
        if not acquired:
            if event is None:
                self.select.value = self.obj.name
            return
        try:
            if name not in self.objects and name not in self.stock:
                return
            self.busy(True)
            keep_view = self.mode == GRASP and event is not None
            if name == self.obj.name:
                if keep_view:
                    self.play_grasp(placing=True, contact=event)
                    return
                self.view.value = "Three-quarter"
                self.reset_camera()
                if self.mode == HEATMAP:
                    self.inspect_ray(event)
                return
            previous = self.obj.name
            if name in self.stock and name not in self.objects:
                self.objects[name] = self.stock[name]
                self.obj = self.objects[name]
                self.update_workbench()
            else:
                self.obj = self.objects[name]
                self.select.value = name
            if int(self.count.value) == self.default_count(previous):
                self.count.value = str(self.default_count(name))
            self.show_selected_object(keep_camera=keep_view)
            if keep_view:
                self.play_grasp(placing=True, contact=event)
            elif self.mode == HEATMAP:
                self.inspect_ray(event)
        finally:
            if self.held is None:
                self.busy(False)
            self.lock.release()

    def inspect_ray(self, event):
        if event is None:
            return
        if self.result is None:
            self.queue_current_map()
        if self.field is not None:
            site = self.field.pick((np.array(event.ray_origin) - self.station.position) / SCALE,
                                   np.array(event.ray_direction))
            if site is not None:
                self.pick_site(site)

    def set_view(self, view):
        if view == "Cabinet":
            self.open_cabinet()
        elif self.held is None and not self.lock.locked():
            self.clear_failure_picture()
            self.view.value = view
            self.reset_camera()
            self.preview()

    def reset_camera(self):
        overview = self.view.value == "Workbench"
        if overview:
            self.prepare_comparison()
        self.table_toggle.value = self.view.value != "Underside"
        self.bench.show(self.obj.name, overview, self.table_toggle.value)
        if overview:
            w, d = self.bench.size
            center = np.array([0., 0., .014]) * SCALE
            span = max(w / max(self.client.camera.aspect, .5), d * .88, w * .67)
            distance = span * .65 / np.tan(self.client.camera.fov / 2)
            delta = np.array([.20, -.87, .55]) * distance * SCALE
            floor_items = [at for at in self.bench.locations.values() if at[2] < -.1]
            if self.mode == GRASP:
                floor_items.append(np.array([0., -d/2-.27, FLOOR_Z]))
            if floor_items:
                corners = np.array([[-w/2, -d/2, .10], [w/2, d/2, .10], *floor_items])
                low, high = corners.min(axis=0), corners.max(axis=0)
                center = (low + high) * (.5 * SCALE)
                fov = min(self.client.camera.fov, 2*np.arctan(np.tan(self.client.camera.fov/2)*self.client.camera.aspect))
                delta = np.array([.28, -.81, .56]) * (.55*np.linalg.norm(high-low)/np.sin(fov/2))*SCALE
            if self.room != "Workshop":
                center = np.array([-.12 if self.room == "Bedroom" else 0., .16, .15])*SCALE
                direction = np.array([.29, -.94, .32]) if self.room == "Bedroom" else np.array([.34, -.92, .33])
                distance = max(1.70, (w+2.20)*.52 / (np.tan(self.client.camera.fov/2)*max(.65,self.client.camera.aspect)))
                delta = direction / np.linalg.norm(direction) * distance * SCALE
        elif self.view.value == "Cabinet":
            center = self.bench.cabinet_center * SCALE
            delta = np.array([.018, -.48, .14]) * SCALE
        else:
            extent = max(self.obj.mesh.extents) * SCALE
            center = self.station.position + [0, 0, self.obj.mesh.extents[2] * SCALE * .48]
            delta = extent * np.array({
                "Three-quarter": [.88, -1.34, .67],
                "Top": [0, -.02, 2.1],
                "Underside": [0, -.02, -2.1],
            }[self.view.value])
        self.client.camera.up_direction = (0, 0, 1)
        self.client.camera.position = center + delta
        self.client.camera.look_at = center
        self.status_update()

    def draw_heatmap(self, result):
        previous = self.map_layer
        self.field = Heatmap(result)
        self.map_layer = self.scene.add_mesh_trimesh(
            "/active/solid/heatmap", self.field.mesh, scale=SCALE, visible=self.mode == HEATMAP,
        )
        self.map_layer.on_click(self.pick)
        self.bind_drag(self.obj.name, self.map_layer)
        if previous is not None:
            self.layers.remove(previous)
        self.layers.append(self.map_layer)

    def display(self, result, reset_camera=False, keep_camera=False):
        self.result = result
        self.refresh_mass_controls()
        self.clear_failure_picture()
        self.last_replay = None
        self.replay_result.visible = False
        self.root.position = (0, 0, 0)
        self.root.wxyz = (1, 0, 0, 0)
        self.mark.visible = self.grip.visible = False
        for layer in self.layers:
            layer.remove()
        self.layers.clear()
        self.field = self.dots = None
        self.stable_sites = []
        self.tilted_example = None
        self.offset_example = None
        self.show_sites.disabled = result is None
        self.map_layer = None
        self.raw = self.bench.object_node("/active/solid/raw", self.obj, np.zeros(3))
        self.raw.on_click(lambda e: self.select_item(self.obj.name, e))
        self.bind_drag(self.obj.name, self.raw)
        self.layers.append(self.raw)
        if result is None:
            self.site = None
            self.choices = {}
            self.angle.options = ("—",)
            self.error.options = (NOMINAL,)
            self.detail.content = "Run the analysis to inspect this object."
            self.pose_diagnosis.visible = False
            self.breakdown.content = ""
            self.trial_text.visible = False
            self.disable_inspection()
        else:
            surface = result.surface
            self.draw_heatmap(result)
            spacing = np.sqrt(self.obj.mesh.area / len(surface.points))
            self.dots = self.scene.add_point_cloud(
                "/active/solid/sites",
                points=(surface.points + surface.normals * spacing * 0.025) * SCALE,
                colors=(42, 51, 62),
                point_size=spacing * SCALE * 0.15,
                point_shape="circle",
                precision="float32",
                visible=self.show_sites.value,
            )
            self.layers.append(self.dots)
            self.tilted_example = max(
                (
                    (i, a)
                    for i, angles in enumerate(result.angles)
                    for a in angles
                    if a.nominal == "Held" and abs(a.pose.elevation) >= 5
                ),
                key=lambda pair: (pair[1].rank, abs(pair[1].pose.elevation)),
                default=None,
            )
            self.offset_example = max(
                (
                    (i, a)
                    for i, angles in enumerate(result.angles)
                    for a in angles
                    if a.nominal == "Held" and any(a.pose.pad_offset)
                ),
                key=lambda pair: pair[1].rank,
                default=None,
            )
            target = np.array(
                [0.0, self.obj.mesh.bounds[0, 1], self.obj.mesh.extents[2] * 0.5]
            )
            good = [i for i in range(len(result.angles)) if result.best(i)]
            self.held_sites = len(good)
            self.stable_sites = [i for i in good if any(a.nominal == "Held" for a in result.angles[i])]
            pool = good or list(range(len(result.angles)))
            saved = self.selections.get(self.obj.name)
            if saved is None:
                self.pick_site(min(pool, key=lambda i: np.linalg.norm(surface.points[i] - target)))
            else:
                point, normal, pose_label, trial = saved
                # Distinguish nearby opposite faces when the sampling density changes.
                distance = np.linalg.norm(surface.points - point, axis=1)
                distance += max(self.obj.mesh.extents) * (1 - np.clip(surface.normals @ normal, -1, 1))
                self.pick_site(int(np.argmin(distance)))
                if pose_label in self.choices:
                    self.angle.value = pose_label
                    self.inspect_angle()
                    if trial in self.error.options:
                        self.error.value = trial
                        self.preview()
        self.tilt_button.disabled = self.tilted_example is None
        self.offset_button.disabled = self.offset_example is None
        if not keep_camera and (reset_camera or self.view.value == "Workbench"):
            self.reset_camera()
        elif self.view.value == "Workbench":
            self.prepare_comparison()
            self.bench.show(self.obj.name, True, self.table_toggle.value)
        self.status_update()

    def inspect_example(self, example):
        if self.lock.locked() or example is None:
            return
        self.set_view("Three-quarter")
        site, angle = example
        self.pick_site(site)
        self.angle.value = next(
            label for label, candidate in self.choices.items() if candidate is angle
        )
        self.show.value = True
        self.inspect_angle()
        outward = self.result.surface.normals[site]
        target = (
            angle.pose.point
            + 0.022 * angle.pose.rotation[:, 0]
            + 0.014 * angle.pose.rotation[:, 2]
        )
        direction = outward + np.array([0.23, -0.18, 0.55])
        eye = target + direction / np.linalg.norm(direction) * max(
            0.15, max(self.obj.mesh.extents) * 2.3
        )
        self.client.camera.position = self.station.position + eye * SCALE
        self.client.camera.look_at = self.station.position + target * SCALE

    def toggle_sites(self):
        if self.dots is not None:
            self.dots.visible = self.show_sites.value

    def pick(self, event):
        if self.held is not None or self.lock.locked() or self.field is None:
            return
        if self.mode != HEATMAP or not self.lock.acquire(blocking=False):
            return
        try:
            if self.view.value == "Workbench":
                self.view.value = "Three-quarter"
                self.reset_camera()
            self.inspect_ray(event)
        finally:
            self.lock.release()

    def choose_visual_pose(self, slot):
        if self.mode != HEATMAP or self.activity is not None or not self.lock.acquire(blocking=False):
            return
        try:
            if slot >= len(self.pose_explorer.labels):
                return
            label = self.pose_explorer.labels[slot]
            if label not in self.choices:
                return
            self.angle.value = label
            self.show.value = True
            self.inspect_angle()
        finally:
            self.lock.release()

    def change_pose_page(self, step):
        if self.activity is not None or not self.lock.acquire(blocking=False):
            return
        try:
            self.pose_explorer.page += step
            self.refresh_pose_picker(follow_selection=False)
        finally:
            self.lock.release()

    def refresh_pose_picker(self, *, follow_selection=True):
        if self.result is None or self.site is None:
            return
        best = self.result.best(self.site)
        self.pose_explorer.render(
            (id(self.result.surface), self.site), self.choices, self.angle.value,
            best.pose if best is not None else None, follow_selection=follow_selection,
        )

    def fit_selected_pose(self):
        if self.activity is not None or self.mode != HEATMAP or not self.lock.acquire(blocking=False):
            return
        try:
            if self.site is None or self.active_pose() is None:
                return
            self.clear_failure_picture()
            self.show.value = True
            self.preview()
            if self.preview_pose is not None:
                camera = self.client.camera
                self.frame_attempt(self.preview_pose, camera.position - camera.look_at)
        finally:
            self.lock.release()

    def inspect_nearest_grasp(self):
        if self.activity is not None or not self.lock.acquire(blocking=False):
            return
        try:
            if self.site is None or not self.stable_sites or self.result.best(self.site) is not None:
                return
            points = self.result.surface.points
            origins = np.asarray(self.stable_sites)
            distance = np.linalg.norm(points[origins] - points[self.site], axis=1)
            nearest = int(np.argmin(distance))
            previous = self.site
            self.pick_site(int(origins[nearest]))
            self.show.value = True
            self.angle.value = max(
                (label for label, angle in self.choices.items() if angle.nominal == "Held"),
                key=lambda label: self.choices[label].rank,
            )
            self.inspect_angle()
            self.status.content = (
                f"**Nearest stable grasp** · Site {self.site + 1}, "
                f"{distance[nearest] * 1000:.1f} mm from site {previous + 1}."
            )
        finally:
            self.lock.release()

    def pick_site(self, i):
        if i is None:
            self.site = None
            self.mark.visible = self.grip.visible = False
            self.choices = {}
            self.angle.options = ("—",)
            self.error.options = (NOMINAL,)
            self.trial_text.visible = False
            self.detail.content = "No measured site on this part of the surface."
            self.pose_diagnosis.visible = False
            self.clear_failure_picture()
            self.breakdown.content = ""
            self.disable_inspection()
            return
        self.clear_failure_picture()
        self.site = i
        self.mark.position = self.result.surface.points[i] * SCALE
        self.mark.visible = True
        options = self.result.angles[i]
        self.choices = {
            (
                f"{i + 1} · {a.pose.yaw:.1f}° / {a.pose.elevation:+.1f}° / {a.pose.roll:+.0f}°"
                + (" · pad edge" if any(a.pose.pad_offset) else "")
            ): a
            for i, a in enumerate(options)
        }
        best = self.result.best(i)
        if best is None and options and options[0].nominal == "Opening too narrow":
            best = options[0]
        if best is None:
            # If no pose held, show the most informative physical attempt available.
            best = next(
                (
                    a
                    for a in options
                    if a.nominal in ("Slipped or rotated", "Did not clear table")
                ),
                None,
            )
            if best is None:
                best = next(
                    (
                        a
                        for a in options
                        if a.nominal
                        in (
                            "No two-pad grasp",
                            "Collision during closure",
                            "Collision during lift",
                            "Collision during hold",
                        )
                    ),
                    None,
                )
        self.angle.options = tuple(self.choices) or ("—",)
        self.angle.value = next(
            (k for k, v in self.choices.items() if v is best), self.angle.options[0]
        )
        self.inspect_angle()

    def inspect_angle(self):
        label = self.angle.value
        a = self.choices.get(label)
        self.angle.disabled = self.show.disabled = self.pickup.disabled = self.play.disabled = self.fit_pose.disabled = a is None
        self.error.disabled = a is None or not a.trials
        self.error.options = (
            (NOMINAL,) + tuple(e[0] for e, r in zip(ERRORS, a.trials) if r is not None) if a else (NOMINAL,)
        )
        self.error.value = NOMINAL
        pt = self.result.surface.points[self.site] * 1000
        xyz = " / ".join(f"{x:.1f}" for x in pt)
        counts = Counter(candidate.nominal for candidate in self.result.angles[self.site])
        best = self.result.best(self.site)
        site_score = self.result.score(self.site)
        if best is None:
            headline = "100% difficulty"
            outcome = "No tested pose held." if counts else "No grasp directions were tested at this point."
        else:
            headline = f"{site_score:.0%} difficulty"
            outcome = "Based on how much position and angle error the best pose can tolerate."
            if best.nominal == PARTIAL_HOLD:
                outcome += " It held after slipping."
        held_count = counts["Held"]
        partial_count = counts[PARTIAL_HOLD]
        total = len(self.result.angles[self.site])
        counts_label = f"{held_count}/{total} stable"
        if partial_count:
            counts_label += f" · {partial_count} held after slipping"
        accent = NO_GRASP if best is None else PALETTE[round(site_score * (len(PALETTE) - 1))]
        top = (
            f'<div style="margin:9px 0 5px;padding:10px 12px;background:#f5f8f7;border:1px solid #dce5e2;'
            f'border-left:4px solid rgb({accent[0]},{accent[1]},{accent[2]});border-radius:5px">'
            f'<div style="font-size:12px;color:#445652">Tested site {self.site + 1} · {counts_label}</div>'
            f'<div style="margin:4px 0;font-size:18px;font-weight:650">{headline}</div>'
            f'<div style="font-size:12px;color:#455650">{outcome}</div></div>'
        )
        report = ""
        diagnosis = ""
        if a:
            number = self.angle.value.split(" · ", 1)[0]
            diagnosis = f"**Pose {number} · {result_label(a.nominal)}**"
            if a.trials:
                diagnosis += f"  \n{1 - a.retention:.0%} difficulty for this pose."
                if a.nominal == PARTIAL_HOLD:
                    diagnosis += f" {FAILURE_DETAILS[PARTIAL_HOLD]}"
                lines = []
                for j, (direction, margin) in enumerate(zip(DIRECTIONS, a.margins)):
                    passed = a.steps_held[j]
                    line = (f"- {direction[0]} · {margin_extent(direction, margin, self.result)} retained"
                            f" · {a.direction_credits[j]:.0%} credit")
                    partial_steps = [margin_extent(direction, LEVELS[k], self.result)
                                     for k in range(passed) if a.trials[j * len(LEVELS) + k] == PARTIAL_HOLD]
                    if partial_steps:
                        line += f" (partial hold at {', '.join(partial_steps)})"
                    if passed < len(LEVELS):
                        next_step = LEVELS[passed]
                        reason = a.trials[j * len(LEVELS) + passed]
                        line += f" (failed at {margin_extent(direction, next_step, self.result)}: {reason})"
                    lines.append(line)
                report = (
                    f"**Selected pose · confirmed margins**  \n"
                    f"Test limits: {self.result.mm:g} mm and {self.result.degrees:g}°. "
                    "Each signed direction is tested at ⅓, ⅔ and full range until the first failure. "
                    "A stable hold earns 1, a settled hold after slipping earns 0.5, and a failed trial earns 0. "
                    "Difficulty uses the weakest direction and the nominal trial. "
                    "Distances and angles show the last retained step.\n\n" + "\n".join(lines)
                )
            else:
                diagnosis += f"  \n{a.nominal}."
                if a.nominal == "Opening too narrow":
                    width = pad_span(self.obj, a.pose)
                    gap = gripper_model(a.pose.gripper).gap
                    if width and width[1] - width[0] > gap:
                        needed = (width[1] - width[0]) * 1000
                        diagnosis += f"  \nRequired opening **{needed:.1f} mm** · gripper maximum **{gap * 1000:g} mm**."
                    else:
                        diagnosis += f"  \n{FAILURE_DETAILS[a.nominal]}"
                elif a.nominal in FAILURE_DETAILS:
                    diagnosis += f"  \n{FAILURE_DETAILS[a.nominal]}"
                report = "Error trials start after a stable or partial nominal hold."
            if any(a.pose.pad_offset):
                diagnosis += ("  \n" if diagnosis else "") + "Target at the edge of the reference pad."
            report += "\n\n**All tested poses**  \n" + "  \n".join(
                f"{n} × {reason}" for reason, n in counts.most_common()
            )
        self.detail.content = top
        self.pose_diagnosis.content = diagnosis
        self.pose_diagnosis.visible = bool(diagnosis)
        self.nearby_grasp.visible = best is None and bool(self.stable_sites)
        self.breakdown.content = f"**Site XYZ (mm)** · {xyz}\n\n{report}"
        self.refresh_pose_picker()
        self.preview()

    def active_pose(self):
        a = self.choices.get(self.angle.value)
        if a is None:
            return None
        err = next((e for e in ERRORS if e[0] == self.error.value), None)
        return (
            perturb(a.pose, err, self.result.mm, self.result.degrees) if err else a.pose
        )

    def place_gripper(self, pose, up=0.0, close=0.0, pads=None, offset=None, *, preview=False):
        origin = pose.origin + np.array([0.0, 0.0, up])
        if offset is not None:
            origin += pose.rotation @ offset
        self.grip.position = origin * SCALE
        self.grip.wxyz = Rotation.from_matrix(pose.rotation).as_quat(scalar_first=True)
        for name, (center, half) in gripper_model(pose.gripper).parts.items():
            pos = np.array(center)
            pos[0] += jaw_displacement(name, close)
            if name.startswith("pad"):
                depth = (pads or {}).get(name, 0.0)
                pos[0] += (1 if name.endswith("_r") else -1) * depth / 2
                self.parts[name].dimensions = (
                    2 * np.array(half) - [depth, 0.0, 0.0]
                ) * SCALE
            self.parts[name].position = pos * SCALE
            self.parts[name].opacity = (.66 if name.startswith("pad") else .40) if preview else None
            self.parts[name].cast_shadow = not preview

    def selected_outcome(self):
        angle = self.choices.get(self.angle.value)
        if angle is None:
            return None
        if self.error.value == NOMINAL:
            return angle.nominal
        return next((reason for error, reason in zip(ERRORS, angle.trials)
                     if error[0] == self.error.value), None)

    def clear_failure_picture(self):
        if self.failure_view is not None:
            self.failure_view.remove()
            self.failure_view = None
        self.failure_selection = None

    def display_placement(self, pose, selected):
        if isinstance(selected, VerifiedAngle):
            return selected.execution_pose(pose)
        span = pad_span(self.obj, pose)
        if span is None:
            return pose
        gap = gripper_model(pose.gripper).gap
        origin = pose.origin + pose.rotation[:, 0] * ((sum(span) - gap) / 2)
        return ReplayPose(origin, pose.rotation, pose.gripper)

    def preview(self):
        selection = (self.site, self.angle.value, self.error.value)
        if self.failure_selection != selection:
            self.clear_failure_picture()
        outcome = self.selected_outcome()
        if outcome in (None, "Held"):
            self.play.label = "Play grasp"
        elif outcome == PARTIAL_HOLD:
            self.play.label = "Play partial hold"
        else:
            self.play.label = "Play failure"
        self.replay_result.visible = self.last_replay == selection
        pose = self.active_pose()
        if pose is not None and self.site is not None:
            self.selections[self.obj.name] = (self.result.surface.points[self.site],
                self.result.surface.normals[self.site], self.angle.value, self.error.value)
        self.grip.visible = False
        self.pose_explorer.arrows.visible = False
        self.preview_key.visible = False
        self.preview_pose = None
        self.trial_text.visible = self.error.value != NOMINAL and pose is not None
        if self.trial_text.visible:
            a = self.choices[self.angle.value]
            index = next(i for i, e in enumerate(ERRORS) if e[0] == self.error.value)
            direction, step = divmod(index, len(LEVELS))
            amount = margin_extent(DIRECTIONS[direction], LEVELS[step], self.result)
            self.trial_text.content = f"**Selected error trial** · {DIRECTIONS[direction][0]} · {amount} → {a.trials[index]}"
        if (pose is None or not self.show.value or self.mode != HEATMAP
                or self.view.value in ("Workbench", "Cabinet") or self.activity is not None
                or self.failure_view is not None):
            return

        pose = self.display_placement(pose, self.choices[self.angle.value])
        neighbors = self.bench.neighbors(self.obj.name, self.objects)
        pads = pad_compression(self.obj, pose, self.obj.com, np.eye(3), obstacles=neighbors)
        stopped = pads is None
        if stopped:
            offset = safe_open_stop(self.obj, pose, obstacles=neighbors)
            pose = ReplayPose(pose.origin + pose.rotation @ offset, pose.rotation, pose.gripper)
            if pad_compression(
                self.obj, pose, self.obj.com, np.eye(3), max_compression=0.0, obstacles=neighbors,
            ) is None:
                return
        with self.client.atomic():
            self.place_gripper(pose, pads=pads, preview=True)
            self.preview_pose = pose
            self.grip.visible = True
            if stopped:
                explanation = "<b>Safe stop</b> · The gripper is shown short of the rejected open pose."
            else:
                self.pose_explorer.draw(pose)
                explanation = "<b>Yellow arrows</b> · How the fingers close"
            self.preview_key.content = (
                '<p class="gs-preview-key">White dot · Target point<br>' + explanation + '</p>'
            )
            self.preview_key.visible = True

    def busy(self, value):
        for h in self.inputs:
            h.disabled = value
        if not value:
            self.tilt_button.disabled = self.tilted_example is None
            self.offset_button.disabled = self.offset_example is None
            self.show_sites.disabled = self.result is None
            if self.result and self.site is not None:
                a = self.choices.get(self.angle.value)
                self.angle.disabled = self.show.disabled = self.pickup.disabled = self.play.disabled = self.fit_pose.disabled = a is None
                self.error.disabled = a is None or not a.trials
                self.refresh_pose_picker(follow_selection=False)
            else:
                self.disable_inspection()

    def disable_inspection(self):
        for h in (self.angle, self.error, self.play, self.pickup, self.show, self.fit_pose):
            h.disabled = True
        self.preview_key.visible = False
        self.nearby_grasp.visible = False
        self.pose_explorer.folder.visible = False
        self.pose_explorer.arrows.visible = False

    def show_selected_object(self, keep_camera=False):
        self.put_away.visible = self.obj.name in self.stock
        self.swap_target.options = tuple(n for n in self.objects if n != self.obj.name)
        self.station.position = self.bench.locations[self.obj.name] * SCALE
        if not keep_camera:
            self.view.value = "Three-quarter"
        result = self.saved_result()
        self.display(result, reset_camera=not keep_camera, keep_camera=keep_camera)
        self.queue_current_map()

    def load_cached_map(self, obj, settings, count, mm, degrees, scene):
        path = verified_map_path(obj, settings, count, mm, degrees, scene)
        return read_verified_map(path, obj, settings, count, mm, degrees, scene)

    def saved_result(self):
        key = self.key()
        existing = self.map_for(key)
        if existing is not None or self.mode != HEATMAP:
            return existing
        return next(
            (result for cached, result in reversed(self.cache.items())
             if cached[0] == self.obj.name and cached[1].gripper == self.active_gripper
             and result.verified_scene == self.scene_key(cached)),
            None,
        )

    def load_file(self, *, practice=None):
        if self.held is not None or not self.lock.acquire(blocking=False):
            return
        try:
            self.busy(True)
            if practice is None:
                file = self.upload.value
                obj = import_object(file.name, file.content, self.units.value)
            else:
                path = self.practice_files[practice]
                with path.open("rb") as stream:
                    obj = import_object(path.name, stream.read(10_000_001), "mm")
            base = obj.name
            n = 2
            while obj.name in self.objects or obj.name in self.stock:
                obj.name = f"{base} ({n})"
                n += 1
            previous_count = self.default_count(self.obj.name)
            self.objects[obj.name] = obj
            self.obj = obj
            if int(self.count.value) == previous_count:
                self.count.value = str(self.default_count(obj.name))
            self.update_workbench()
            self.show_selected_object()
        except Exception as exc:
            logger.exception("Mesh import failed")
            self.client.add_notification("Import failed", str(exc), color="red")
        finally:
            self.busy(False)
            self.lock.release()

    def stop_map_request(self):
        with self.map_progress_lock:
            if self.map_request is not None:
                self.map_request.cancel.set()
                self.map_request = None
            self.progress.visible = False

    def queue_current_map(self):
        """Capture the settled scene while the viewer lock protects it."""
        if not self.connected:
            return
        key = self.key()
        obstacles = tuple(self.grasp_neighbors(key))
        scene = verified_scene_key(obstacles)
        request = self.map_request
        if (request is not None and request.room == self.room and request.obj is self.obj
                and request.key == key and request.scene == scene):
            return
        self.stop_map_request()
        cached = self.cache.get(key)
        if cached is not None and cached.verified_scene == scene:
            self.show_map_ready(cached)
            return
        full_scene = verified_scene_key(self.bench.neighbors(key[0], self.objects))
        with self.map_progress_lock:
            self.map_request = MapRequest(self.room, self.obj, key, obstacles, scene, full_scene)
            self.analysis_status.content = f"**Preparing heatmap** · {escape(key[0])}"
            self.analysis_status.visible = True
            self.progress.value = 0
            self.progress.visible = True
        self.run.visible = False
        if not self.map_worker_running:
            self.map_worker_running = True
            _map_workers.submit(self.build_queued_maps)

    def show_map_ready(self, result):
        self.analysis_status.content = f"**Heatmap ready** · {escape(self.obj.name)} · {len(result.angles):,} sites"
        self.analysis_status.visible = True

    def compute_requested_map(self, request):
        _, settings, count, mm, degrees = request.key
        path = verified_map_path(request.obj, settings, count, mm, degrees, request.scene)
        def cancelled():
            return request.cancel.is_set() or not self.connected

        # Share an identical pending analysis across viewers.
        gate = _map_build_locks[int(path.name[:8], 16) % len(_map_build_locks)]
        while not cancelled():
            if gate.acquire(timeout=.15):
                try:
                    return self.load_or_compute_map(request, path, cancelled)
                finally:
                    gate.release()
        raise InterruptedError

    def load_or_compute_map(self, request, path, cancelled):
        _, settings, count, mm, degrees = request.key
        if cancelled():
            raise InterruptedError
        result = read_verified_map(path, request.obj, settings, count, mm, degrees, request.scene)
        if result is not None:
            return result
        if request.full_scene != request.scene:
            full_path = verified_map_path(request.obj, settings, count, mm, degrees, request.full_scene)
            result = read_verified_map(full_path, request.obj, settings, count, mm, degrees, request.scene)

        last_update = 0.

        def progress(done, total):
            nonlocal last_update
            if cancelled():
                raise InterruptedError
            now = time.monotonic()
            if not (now - last_update >= .15 or done == total):
                return
            # This status has its own lock so it can advance during a drag.
            with self.map_progress_lock:
                if self.map_request is request:
                    last_update = now
                    self.progress.value = 100 * done / total
                    self.analysis_status.content = (
                        f"**Building heatmap** · {escape(request.key[0])} · {done:,} / {total:,} sites"
                    )

        if result is None:
            result = analyze_verified(request.obj, settings, count, mm, degrees, request.obstacles,
                                      progress, cancelled=cancelled)
        if cancelled():
            raise InterruptedError
        try:
            save_verified_map(path, result)
        except OSError:
            logger.warning("Could not cache the verified map", exc_info=True)
        return result

    def build_queued_maps(self):
        """Coalesce successive selections and publish only the latest settled request."""
        while self.connected:
            if not self.lock.acquire(timeout=.15):
                continue
            try:
                request = self.map_request
                if request is None:
                    self.map_worker_running = False
                    return
            finally:
                self.lock.release()

            result = None
            try:
                result = self.compute_requested_map(request)
            except InterruptedError:
                pass
            except Exception:
                logger.exception("Background surface analysis failed")

            while self.connected:
                if not self.lock.acquire(timeout=.15):
                    continue
                try:
                    if self.map_request is not request:
                        break
                    self.stop_map_request()
                    current = (
                        self.room == request.room and self.obj is request.obj and self.key() == request.key
                        and self.scene_key(request.key) == request.scene
                    )
                    if current and result is not None:
                        self.remember_map(request.key, result)
                        self.show_map_ready(result)
                        if self.mode == HEATMAP and self.activity is None:
                            self.display(result, keep_camera=True)
                    elif current and result is None:
                        self.analysis_status.content = "**Heatmap could not be generated.** Select Analyze surface to retry."
                        self.analysis_status.visible = True
                    elif self.activity is None:
                        self.queue_current_map()
                    self.status_update()
                    break
                except Exception:
                    logger.exception("Could not show the verified heatmap")
                    self.analysis_status.content = "**Heatmap could not be displayed.**"
                    break
                finally:
                    self.lock.release()

    def remember_map(self, key, result):
        if key not in self.cache and len(self.cache) >= 6:
            del self.cache[next(iter(self.cache))]
        self.cache[key] = result

    def run_analysis(self):
        with self.lock:
            if self.activity is not None:
                return
            self.queue_current_map()
            cached = self.map_for(self.key())
            if self.mode == HEATMAP and cached is not None and cached is not self.result:
                self.display(cached, keep_camera=True)
            else:
                self.status_update()

    def aim_if_idle(self, surface):
        if self.activity == "place" and self.lock.acquire(blocking=False):
            try:
                self.aim(surface)
                self.arm_auto_putdown()
            finally:
                self.lock.release()

    def aim(self, surface, reframe=True):
        if self.held is None:
            return
        w, d = self.bench.size
        if surface == "table":
            center = np.zeros(3)
            offset = np.array([.06, -.51, .65])*max(1, w/.7, d/.5)
        else:
            center = np.array([0., -d/2-.32, FLOOR_Z])
            offset = np.array([.08, -.50, .58])*max(1, w/.7)
        self.bench.show(self.obj.name, False, True)
        if reframe:
            with self.client.atomic():
                self.client.camera.position = (center + offset) * SCALE
                self.client.camera.look_at = center * SCALE
        spots = suggested_spots(self.obj, surface, center, self.bench.size, self.objects, self.bench.locations)
        radius = np.linalg.norm(self.obj.mesh.vertices - self.obj.com, axis=1).max()
        bounds = np.array([[-radius, -radius, 0.], [radius, radius, 2*radius]])
        spots = [point for point in spots if not self.bench.obstruction(point,bounds)]
        self.bench.show_landing_spots(spots, surface, self.request_placement)
        instruction = "Click a ring or another empty spot" if spots else "Click an empty spot"
        self.status.content = (f"**Holding {escape(self.obj.name)}** · Drag the object or jaws to turn; "
                               f"P puts down here · 0 resets orientation. {instruction} on the {surface}.")

    def stop_auto_putdown(self):
        if self.auto_timer is not None:
            self.auto_timer.cancel()
            self.auto_timer = None

    def arm_auto_putdown(self):
        self.stop_auto_putdown()
        if self.auto_putdown.value and self.activity == "place" and self.held_turn_screen is None:
            timer = threading.Timer(AUTO_DROP_SECONDS, self.put_down_here, (self.hold_id,), {"automatic": True})
            timer.daemon = True
            self.auto_timer = timer
            timer.start()

    def refresh_auto_putdown(self):
        with self.lock:
            if self.activity == "place":
                self.arm_auto_putdown()

    def put_down_here(self, hold_id, *, automatic=False):
        with self.lock:
            if (not self.connected or self.activity != "place" or self.hold_id is not hold_id
                    or self.held is None):
                return
            if automatic and (not self.auto_putdown.value or self.auto_timer is not threading.current_thread()):
                return
            self.stop_auto_putdown()
            station = self.bench.locations[self.obj.name]
            surface = "floor" if station[2] < -.1 else "table"
            try:
                self.place_at(station.copy(), surface, directly_below=True)
            except ValueError as exc:
                self.status.content = f"**Still holding.** {escape(str(exc))} Choose a clear landing spot."

    def cancel_placement(self):
        if self.held is None or not self.lock.acquire(blocking=False):
            return
        try:
            self.held = None
            self.set_activity(None)
            self.root.position = (0,0,0)
            self.root.wxyz = (1,0,0,0)
            self.grip.visible = False
            self.mark.visible = self.site is not None
            self.bench.show(self.obj.name, self.view.value == "Workbench", self.table_toggle.value)
            with self.client.atomic():
                self.client.camera.position, self.client.camera.look_at = self.pick_camera
            self.busy(False)
            self.preview()
            self.status_update()
        finally:
            self.lock.release()

    def invalidate_pose(self, name):
        self.selections.pop(name, None)
        for key in list(self.cache):
            if key[0] == name:
                del self.cache[key]

    def click_support(self, surface, event):
        if self.held is None:
            if surface == "table" and self.mode == HEATMAP:
                self.toggle_fixture("table")
            return
        eye = np.asarray(event.ray_origin) / SCALE
        ray = np.asarray(event.ray_direction)
        height = 0. if surface == "table" else FLOOR_Z
        if ray[2] < -1e-8 and eye[2] > height:
            self.request_placement(eye + ray * ((height - eye[2]) / ray[2]), surface)

    def request_placement(self, destination, surface):
        if self.activity != "place" or not self.lock.acquire(blocking=False):
            return
        try:
            self.place_at(destination, surface)
        except ValueError as exc:
            self.arm_auto_putdown()
            self.status.content = f"**Choose another spot.** {escape(str(exc))}"
        finally:
            self.lock.release()

    def place_at(self, destination, surface, *, directly_below=False):
        obj, held = self.obj, self.held
        locations = self.bench.locations
        radius = np.linalg.norm(obj.mesh.vertices - obj.com, axis=1).max()
        def check(point):
            reason = destination_clear(point, radius, surface, self.bench.size, self.objects, locations, obj.name)
            bounds = np.array([[-radius, -radius, 0.], [radius, radius, 2*radius]])
            reason = reason or self.bench.obstruction(point, bounds)
            if reason:
                raise ValueError(reason)
        if not directly_below:
            check(destination)
        neighbors = [(o, locations[n] - destination) for n,o in self.objects.items() if n != obj.name]
        tilt = 0. if directly_below else float(self.release_angle.value[:-1])
        start_pose = release_start(obj, held, tilt, directly_below=directly_below)
        _, frames = release_and_settle(obj, self.held_settings, held, tilt, neighbors, start=start_pose)
        new_obj, location = landed_model(obj, *frames[-1][:2], destination)
        if directly_below:
            bounds = new_obj.mesh.bounds
            reason = landing_error(obj.name, location, bounds, surface, self.bench.size, self.objects, locations)
            reason = reason or self.bench.obstruction(location, bounds)
            if reason:
                raise ValueError(reason)
        else:
            check(location)
        self.set_activity("transfer")
        self.animate_placement(held, destination, start_pose, frames, tilt, directly_below=directly_below)
        self.held = None
        self.invalidate_pose(obj.name)
        self.objects[obj.name] = self.obj = new_obj
        locations[obj.name] = location
        self.update_workbench(moved=obj.name)
        self.view.value = "Three-quarter"
        self.display(None, reset_camera=True)
        self.set_activity(None)
        self.busy(False)
        if self.auto_refresh.value:
            self.queue_current_map()
        else:
            self.stop_map_request()
            self.analysis_status.visible = False
        self.status_update()
        self.status.content = f"**Settled on {surface}.**"

    def animate_placement(self, held, destination, start_pose, frames, tilt, *, directly_below, follow_camera=True):
        obj = self.obj
        locations = self.bench.locations
        source = locations[obj.name]
        delta = destination - source
        end = start_pose[0] + delta
        grip = start_pose[2]
        waypoints = [held.center, end]
        if not directly_below:
            radius = np.linalg.norm(obj.mesh.vertices - obj.com, axis=1).max()
            high = max(at[2] + self.objects[n].mesh.bounds[1, 2] for n, at in locations.items())
            high = max(high + radius + .12 - source[2], held.center[2], end[2])
            waypoints = [held.center, np.r_[held.center[:2], high], np.r_[end[:2], high], end]
        relative = held.gripper.origin - held.center
        def draw(pos, rotation, jaw, up, slides, pads):
            with self.client.atomic():
                self.root.position = (pos-rotation.apply(obj.com))*SCALE
                self.root.wxyz = rotation.as_quat(scalar_first=True)
                self.place_gripper(jaw, up, slides, pads)
        extent = max(.09, max(obj.mesh.extents))
        camera_offset = np.array([1., -2., 1.45]) * extent
        self.status.content = "Lowering the object" if directly_below else "**Carrying** · Moving above the landing spot"
        # Transport is commanded; release and settling use free-body dynamics.
        for leg,(start,stop) in enumerate(zip(waypoints,waypoints[1:])):
            for t in np.linspace(0,1,14):
                if not self.connected:
                    return
                t = t*t*(3-2*t)
                pos = start + (stop-start)*t
                turn = Rotation.from_rotvec(held.gripper.rotation[:,0]*np.deg2rad(tilt)*np.clip(leg-1+t,0,1))
                jaw = ReplayPose(pos + turn.apply(relative), turn.as_matrix() @ held.gripper.rotation, held.gripper.gripper)
                with self.client.atomic():
                    if follow_camera:
                        focus = source + pos
                        self.client.camera.position = (focus + camera_offset) * SCALE
                        self.client.camera.look_at = focus * SCALE
                    draw(pos,turn*held.rotation,jaw,0,held.slides,held.pads)
                time.sleep(.024)
        if follow_camera:
            with self.client.atomic():
                focus = destination + [0, 0, .035]
                self.client.camera.position = (focus + camera_offset) * SCALE
                self.client.camera.look_at = focus * SCALE
        self.status.content = "**Released** · Waiting for stable contact"
        jaw = ReplayPose(grip.origin + delta, grip.rotation, grip.gripper)
        for pos,quat,up,slides in frames:
            if not self.connected:
                return
            draw(pos+delta,Rotation.from_quat(quat,scalar_first=True),jaw,up,slides,{})
            time.sleep(.021)

    def frame_attempt(self, pose, direction):
        vertices = [self.obj.mesh.bounds]
        for offset, half in gripper_model(pose.gripper).parts.values():
            center = pose.origin + pose.rotation @ offset
            radius = abs(pose.rotation) @ half
            vertices.append(np.array([center - radius, center + radius]))
        low, high = np.min(vertices, axis=(0, 1)), np.max(vertices, axis=(0, 1))
        focus = (low + high) / 2
        direction = direction / np.linalg.norm(direction)
        camera = self.client.camera
        fov = min(camera.fov, 2 * np.arctan(np.tan(camera.fov / 2) * camera.aspect))
        distance = .57 * np.linalg.norm(high - low) / np.sin(fov / 2)
        with self.client.atomic():
            camera.position = self.station.position + (focus + direction * distance) * SCALE
            camera.look_at = self.station.position + focus * SCALE

    def draw_stopped_gripper(self, pose, reason, *, obstacles):
        offset = safe_open_stop(self.obj, pose, obstacles=obstacles)
        stopped = ReplayPose(pose.origin + pose.rotation @ offset, pose.rotation, pose.gripper)
        name = "/active/failure"
        self.failure_view = self.scene.add_frame(name, show_axes=False)
        rotation = Rotation.from_matrix(stopped.rotation).as_quat(scalar_first=True)
        tool = gripper_model(pose.gripper)
        for part, (center, half) in tool.parts.items():
            color = tool.pad if part.startswith("pad") else tool.housing
            self.scene.add_box(
                f"{name}/{part}", color, dimensions=2 * np.asarray(half) * SCALE,
                position=(stopped.origin + stopped.rotation @ center) * SCALE, wxyz=rotation,
            )
        if reason == "Opening too narrow":
            opening = np.array([stopped.origin, stopped.origin + stopped.rotation[:, 0] * tool.gap])
            self.scene.add_line_segments(
                f"{name}/opening", opening[None] * SCALE, (255, 179, 44),
                thickness=2.5, thickness_units="screen",
            )
            self.scene.add_label(
                f"{name}/opening-label", f"{tool.gap * 1000:g} mm open",
                position=opening.mean(axis=0) * SCALE,
            )
        travel = float(np.linalg.norm(offset))
        if travel:
            color = (246, 157, 46)
            pad_midpoint = (np.asarray(tool.parts["pad_l"][0]) + tool.parts["pad_r"][0]) / 2
            intended = pose.origin + pose.rotation @ pad_midpoint
            delta = stopped.origin - pose.origin
            count = max(2, min(16, int(travel / .003)))
            steps = np.arange(count) / count
            dashes = np.column_stack((steps, steps + .52 / count))
            self.scene.add_line_segments(
                f"{name}/stop-path", (intended + dashes[..., None] * delta) * SCALE, color,
                thickness=2.5, thickness_units="screen",
            )
            self.scene.add_icosphere(
                f"{name}/tested-position", radius=.0017 * SCALE, color=color,
                position=intended * SCALE, cast_shadow=False,
            )
            bridge, half = tool.parts["bridge"]
            label_position = stopped.origin + stopped.rotation @ (
                np.asarray(bridge) + [0, 0, half[2] + .005]
            )
            self.scene.add_label(
                f"{name}/safe-stop", "Safe stop", position=label_position * SCALE, depth_test=False,
            )
        return stopped, travel

    def animate_gripper_entry(self, pose, offset, pads, label):
        self.status.content = f"**{label}** · Approaching"
        for t in np.linspace(0.0, 1.0, 16):
            if not self.connected:
                break
            self.place_gripper(pose, offset=(1 - t * t * (3 - 2 * t)) * offset, pads=pads)
            time.sleep(.035)

    def draw_trial_frame(self, pose, frame):
        phase, pos, quat, up, slide, pads = frame
        with self.client.atomic():
            self.place_gripper(pose, up, slide, pads)
            self.root.wxyz = quat
            rotation = Rotation.from_quat(quat, scalar_first=True)
            self.root.position = (pos - rotation.apply(self.obj.com)) * SCALE
        return phase

    def replay(self, site=None, placing=False):
        if self.held is not None or not self.lock.acquire(blocking=False):
            return
        try:
            self.play_grasp(site, placing)
        finally:
            self.lock.release()

    def replay_stop_details(self, pose, trial, outcome, frames, obstacles):
        geometry_stop = outcome == "Motion blocked by solid geometry"
        if geometry_stop:
            failure = next((frame for frame, pads in checked_frames(
                self.obj, pose, trial, obstacles, measure=False,
            ) if pads is None), None)
            phases = {"Closing": "closure", "Lifting": "lift", "Lifting higher": "extended lift",
                      "Holding": "hold"}
            phase = phases.get(failure[0], "final hold") if failure is not None else "motion"
            details = [f"**Stopped during {phase}** · The next pose would intersect solid geometry."]
        elif outcome == "No two-pad grasp":
            details = ["**Stopped after closing** · Both pads must make contact before lifting."]
        elif outcome == "Did not clear table":
            details = ["**Lift failed** · The lowest point stayed too close to the support."]
        elif outcome.startswith("Collision during "):
            phase = outcome.removeprefix("Collision during ")
            details = [f"**Stopped during {phase}** · Collision detected."]
        else:
            details = [f"**Grasp stopped** · {outcome}"]

        if any(frame[0].startswith("Lifting") for frame in frames):
            travel = max(frame[3] for frame in frames)
            details.append(f"Last clear gripper lift · {max(0., travel * 1000):.1f} mm.")
        if not geometry_stop and trial.obstruction is not None:
            details.append(obstruction_detail(trial.obstruction))
        return details

    def play_grasp(self, site=None, placing=False, contact=None):
        camera = self.client.camera
        previous_eye, previous_target = camera.position.copy(), camera.look_at.copy()
        outcome = trial = None
        keep_picture = released_failure = False
        stop_travel = 0.0
        stop_details = []
        stop_marker = None
        try:
            if site is not None:
                self.pick_site(site)
            if contact is None:
                if self.result is None or self.active_pose() is None:
                    return
                verified_key = (self.obj.name, self.result.settings, len(self.result.angles),
                                self.result.mm, self.result.degrees)
                if self.result.verified_scene != self.scene_key(verified_key):
                    return
            self.clear_failure_picture()
            self.busy(True)
            self.set_activity("grasp")
            self.replay_measurement.visible = False
            self.status.content = "Checking the selected contact and closing the jaws…"
            self.bench.show(self.obj.name, False, self.table_toggle.value)
            self.grip.visible = False
            all_neighbors = self.bench.neighbors(self.obj.name, self.objects)
            neighbors = all_neighbors if contact is not None else self.grasp_neighbors(verified_key)
            expected = self.selected_outcome() if contact is None else None
            if contact is not None:
                origin = (np.asarray(contact.ray_origin) - self.station.position) / SCALE
                ray = np.asarray(contact.ray_direction)
                distance, face = self.obj.tree.ray(origin, ray)
                if face < 0:
                    return
                settings = self.key()[1]
                sim = ReplaySimulator(self.obj, settings, neighbors)
                pose, trial = sim.grasp_contact(origin + ray * distance, self.obj.normals[face])
            else:
                pose = self.active_pose()
                settings = self.result.settings
                selected = self.choices[self.angle.value]
                if isinstance(selected, VerifiedAngle):
                    pose = selected.execution_pose(pose)
                    trial = ReplaySimulator(self.obj, settings, neighbors).grasp_trial(pose)
                else:
                    trial = RecordedTrial(expected)
            motion = "Pick up" if placing else "Replay"
            show_lift = placing or self.show_lift.value
            frames, outcome = playable_frames(
                self.obj, pose, trial, show_lift=show_lift, obstacles=neighbors,
            )
            if frames:
                offset, entry_pads = approach(self.obj, pose, obstacles=neighbors)
                if not np.any(offset):
                    frames, outcome = [], "No clear approach found"
            if not hold_credit(outcome) and (frames or outcome == "Motion blocked by solid geometry"):
                stop_details = self.replay_stop_details(pose, trial, outcome, frames, neighbors)
            if frames:
                lift_height = max(frame[3] for frame in frames) if show_lift else 0.0
                if show_lift and not hold_credit(outcome):
                    lift_height += .06  # Include the failed-grasp withdrawal in the view.
                lift_room = np.array([0, 0, lift_height])
                extents = [
                    self.obj.mesh.bounds[0],
                    self.obj.mesh.bounds[1] + lift_room,
                ]
                for local, half in gripper_model(pose.gripper).parts.values():
                    for entry_offset in (offset, np.zeros(3)):
                        center = pose.origin + pose.rotation @ (np.array(local) + entry_offset)
                        radius = abs(pose.rotation) @ half
                        extents.extend((center - radius, center + radius + lift_room))
                low, high = np.min(extents, axis=0), np.max(extents, axis=0)
                target = (low + high) * 0.5
                direction = previous_eye - previous_target
                direction /= max(np.linalg.norm(direction), 1e-9)
                if show_lift and abs(direction[2]) > .74:
                    across = direction[:2]
                    if np.linalg.norm(across) < .1:
                        across = np.array([.55, -.83])
                    direction = np.r_[across / np.linalg.norm(across) * .89, .46]
                fov = min(
                    camera.fov, 2 * np.arctan(np.tan(camera.fov / 2) * camera.aspect)
                )
                distance = 0.57 * np.linalg.norm(high - low) / np.sin(fov / 2)
                with self.client.atomic():
                    if contact is None:
                        camera.position = self.station.position + (target + direction * distance) * SCALE
                        camera.look_at = self.station.position + target * SCALE
                    self.mark.visible = False
                    self.place_gripper(
                        pose, offset=offset, pads=entry_pads or frames[0][-1]
                    )
                    self.grip.visible = True
                self.animate_gripper_entry(pose, offset, entry_pads, motion)
                support_vertices = self.obj.mesh.vertices - self.obj.com
                for frame in frames:
                    if not self.connected:
                        break
                    phase = self.draw_trial_frame(pose, frame)
                    self.status.content = f"**{motion}** · {phase}"
                    if phase.startswith("Lifting") or phase == "Holding":
                        _, pos, quat, lift, _, _ = frame
                        vertical = Rotation.from_quat(quat, scalar_first=True).as_matrix()[2]
                        gap = max(0., float((support_vertices @ vertical).min() + pos[2]))
                        self.replay_measurement.content = (
                            f"Gripper raised **{max(0., lift * 1000):.1f} mm**  \n"
                            f"Lowest point above support **{gap * 1000:.1f} mm**"
                        )
                        self.replay_measurement.visible = True
                    time.sleep(0.045)
                if stop_details:
                    self.status.content = "  \n".join(stop_details)
                    if outcome != "Motion blocked by solid geometry" and trial.obstruction is not None:
                        stop_marker = self.scene.add_icosphere(
                            "/active/replay-blocking-contact", radius=.0025 * SCALE,
                            color=(255, 151, 36), position=trial.obstruction.point * SCALE,
                            cast_shadow=False, receive_shadow=False,
                        )
                    time.sleep(.95)
                    if stop_marker is not None:
                        stop_marker.remove()
                        stop_marker = None
                else:
                    time.sleep(.6)
                self.replay_measurement.visible = False
            else:
                self.status.content = "  \n".join(stop_details) if stop_details else f"**Grasp stopped** · {outcome}"
                if contact is None and not placing:
                    display_pose = self.display_placement(self.active_pose(), selected)
                    stopped, stop_travel = self.draw_stopped_gripper(display_pose, outcome, obstacles=neighbors)
                    direction = previous_eye - previous_target
                    if stop_travel:
                        travel_axis = (stopped.origin - display_pose.origin) / stop_travel
                        view_axis = direction / max(np.linalg.norm(direction), 1e-9)
                        if abs(view_axis @ travel_axis) > .82:
                            direction = np.array([.60, -.80, .45])
                    self.frame_attempt(stopped, direction)
                    self.failure_selection = (self.site, self.angle.value, self.error.value)
                    keep_picture = True
            release_error = None
            if show_lift and frames and self.connected:
                _, pos, q, up, slides, pads = frames[-1]
                held = HeldObject(ReplayPose(pose.origin + [0, 0, up], pose.rotation, pose.gripper), pos,
                                  Rotation.from_quat(q, scalar_first=True), slides, pads)
            else:
                held = None
            if held is not None and hold_credit(outcome):
                if placing:
                    self.held_settings = settings
                    self.pick_camera = (previous_eye, previous_target)
                    self.held = held
                    self.release_angle.value = "0°"
                    self.destination.value = "Floor" if self.bench.locations[self.obj.name][2] < -.1 else "Table"
                    self.set_activity("place")
                    self.aim(self.destination.value.lower(), reframe=contact is None)
                    self.arm_auto_putdown()
                    return
                station = self.bench.locations[self.obj.name]
                start = release_start(self.obj, held, 0., directly_below=True)
                try:
                    _, landing = release_and_settle(self.obj, settings, held, 0., all_neighbors, start=start)
                    self.animate_placement(held, station, start, landing, 0.,
                                           directly_below=True, follow_camera=False)
                except ValueError as exc:
                    release_error = str(exc)
            elif held is not None:
                try:
                    release_pose, release_frames = failed_release_frames(self.obj, settings, held, all_neighbors)
                    self.status.content = f"**{motion}** · Releasing after failed grasp"
                    for frame in release_frames:
                        if not self.connected:
                            break
                        self.draw_trial_frame(release_pose, frame)
                        time.sleep(.028)
                    if self.connected:
                        self.status.content = "**Released** · The object has settled on the support"
                        released_failure = True
                        time.sleep(.8)
                except ValueError as exc:
                    release_error = str(exc)
            if contact is not None:
                return
            selection = (self.site, self.angle.value, self.error.value)
            self.last_replay = selection
            title = "Symmetric replay" if hold_credit(outcome) else "Failure demonstration"
            lines = [f"**{title}** · {outcome}"]
            if stop_travel:
                lines.append(f"**Safe stop** · {stop_travel * 1000:.1f} mm short of the tested open position.")
                lines.append("The dashed orange line marks the remaining travel. The jaws stay open.")
            elif keep_picture:
                lines.append("The jaws stay open at this position.")
            if outcome != expected:
                logger.warning("Replay differed from validated map: expected %s, got %s", expected, outcome)
                lines.append(f"Analysis result · {expected}")
            if trial.extended_lift:
                lines.append("Lift extended · The object was still close to the support after the first lift.")
            if outcome == trial.reason:
                if trial.clearance is not None:
                    lines.append(f"Minimum support clearance · {trial.clearance * 1000:.1f} mm during the final hold.")
                elif trial.support_gap is not None:
                    lines.append(f"Final gap below the lowest point · {max(0., trial.support_gap * 1000):.1f} mm.")
            lines.extend(stop_details)
            if released_failure:
                lines.append("Jaws opened · Object settled clear of the gripper.")
            if release_error:
                lines.append(f"Release stopped · {escape(release_error)}")
            self.replay_result.content = "  \n".join(lines)
            self.replay_result.visible = True
        finally:
            if stop_marker is not None:
                stop_marker.remove()
            self.replay_measurement.visible = False
            if self.held is None:
                with self.client.atomic():
                    self.grip.visible = False
                    self.root.position = (0, 0, 0)
                    self.root.wxyz = (1, 0, 0, 0)
                    self.bench.show(self.obj.name, self.view.value == "Workbench", self.table_toggle.value)
                    if not keep_picture:
                        camera.position = previous_eye
                        camera.look_at = previous_target
                    self.mark.visible = self.site is not None
                    self.activity = None
                    self.busy(False)
                    self.preview()
                    self.status_update()
                    if contact is not None and outcome is not None:
                        self.status.content = f"**Grasp stopped** · {escape(outcome)}. Try another contact or drag to move freely."
                        if released_failure:
                            self.status.content += "  \nJaws opened · Object settled clear of the gripper."
                        if trial and trial.obstruction:
                            self.status.content += "  \n" + obstruction_detail(trial.obstruction)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    objects = demos()
    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="GraspScape")
    server.initial_camera.near = .0004 * SCALE
    server.scene.set_up_direction("+z")
    server.scene.world_axes.visible = False
    server.scene.configure_default_lights(False)
    server.scene.configure_environment_map("apartment", environment_intensity=.82)
    daylight = np.array([-.85, -1.05, 1.50])
    server.scene.add_light_spot("/lighting/daylight", position=daylight*SCALE,
        direction=tuple(-daylight/np.linalg.norm(daylight)), color=(255,246,233), intensity=10.94*SCALE**2,
        angle=1.12, penumbra=.68, cast_shadow=True)
    server.scene.add_light_hemisphere("/lighting/sky", sky_color=(232,238,248),
        ground_color=(194,170,141), intensity=1.15)
    server.gui.main_panel.dock_right()
    server.gui.main_panel.set_width(360)
    server.gui.configure_theme(
        control_width="medium",
        show_logo=False,
        show_share_button=False,
        brand_color=(18, 119, 108),
    )
    clients = {}

    @server.on_client_connect
    def connect(client):
        clients[client.client_id] = Viewer(client, objects)

    @server.on_client_disconnect
    def disconnect(client):
        viewer = clients.pop(client.client_id, None)
        if viewer:
            viewer.connected = False

    url = f"http://127.0.0.1:{server.get_port()}"
    print(f"GraspScape ready at {url}", flush=True)
    if args.open:
        import webbrowser

        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        for viewer in tuple(clients.values()):
            viewer.connected = False
        server.stop()


if __name__ == "__main__":
    main()
