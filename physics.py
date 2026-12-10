"""Force-limited closure and lift of a free rigid body using MuJoCo."""

import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from geometry import initial_check
from grippers import STANDARD, gripper_model
from mass_distribution import apply_mass_shift


NORMAL_LIFT_TRAVEL = .045
PARTIAL_HOLD = "Held after slipping"
HOLD_CREDITS = {"Held": 1.0, PARTIAL_HOLD: 0.5}


def hold_credit(reason):
    return HOLD_CREDITS.get(reason, 0.0)


def rotation_distance(left, right):
    return float(np.rad2deg(2 * np.arccos(np.clip(abs(left @ right), 0, 1))))


def settled_between_pads(history):
    # Four consecutive suspended, two-pad observations at 20 ms intervals.
    if len(history) < 4:
        return False
    end_position, end_rotation = history[-1]
    return all(np.linalg.norm(position - end_position) <= .0015
               and rotation_distance(rotation, end_rotation) <= 4
               for position, rotation in history)


def numbers(xs):
    return " ".join(f"{v:.10g}" for v in xs)


@dataclass(frozen=True)
class Settings:
    mass: float = 0.12
    friction: float = 0.55
    force: float = 14.0
    mass_center_shift: float = 0.0  # metres along the original model's upright axis
    gripper: str = STANDARD


@dataclass
class Trial:
    reason: str
    contacts: np.ndarray | None = None
    frames: list = field(default_factory=list)
    slip: float = 0.0
    tilt: float = 0.0


class Simulator:
    def __init__(self, obj, settings):
        self.obj = obj
        self.gripper = settings.gripper
        tool = gripper_model(self.gripper)
        self.gap = tool.gap
        xml = ET.fromstring("""
        <mujoco model="GraspScape">
          <compiler angle="radian"/>
          <option timestep="0.002" integrator="implicitfast" cone="elliptic">
            <flag multiccd="enable"/>
          </option>
          <default><geom solref="0.008 1" solimp=".94 .99 .001" condim="4"/></default>
          <asset/><worldbody>
            <geom name="table" type="plane" size=".5 .5 .01" friction=".55 .002 .0001"/>
            <body name="object"><freejoint/></body>
            <body name="mount" mocap="true"><body name="carriage">
              <joint name="lift" type="slide" axis="0 0 1" damping="12"/>
              <body name="moving"><joint name="close" type="slide" axis="-1 0 0"
                    limited="true" range="0 .0798" damping="1.2"/></body>
            </body></body>
          </worldbody>
          <contact/><actuator>
            <position name="up" joint="lift" kp="16000" kv="120" forcerange="-150 150"/>
            <position name="squeeze" joint="close" kp="2200" kv="12"/>
          </actuator>
        </mujoco>""")
        world = xml.find("worldbody")
        body = world.find("body[@name='object']")
        body.set("pos", numbers(obj.com))
        if settings.mass_center_shift:
            body.set("simple", "false")
        solid_names = []
        for i, part in enumerate(obj.parts):
            name = f"solid{i}"
            solid_names.append(name)
            # Convex pieces tile a single rigid body. Uniform density preserves
            # its centre of mass and inertia, also for flanges and narrow necks.
            mass = (
                settings.mass
                if len(obj.parts) == 1
                else settings.mass * part.volume / obj.mesh.volume
            )
            shape = ET.SubElement(body, "geom", name=name, mass=str(mass))
            if obj.box:
                shape.set("type", "box")
                shape.set("size", numbers(obj.mesh.extents / 2))
            else:
                ET.SubElement(
                    xml.find("asset"),
                    "mesh",
                    name=name,
                    vertex=numbers((part.vertices - obj.com).ravel()),
                    face=" ".join(map(str, part.faces.ravel())),
                )
                shape.set("type", "mesh")
                shape.set("mesh", name)
        carriage = world.find(".//body[@name='carriage']")
        moving = carriage.find("body")
        moving.find("joint").set("range", numbers([0, self.gap - .0002]))
        for name, (offset, half) in tool.parts.items():
            owner = moving if name.endswith("_r") else carriage
            ET.SubElement(
                owner,
                "geom",
                type="box",
                name=name,
                pos=numbers(offset),
                size=numbers(half),
                mass=".045",
                contype="2",
                conaffinity="1",
            )
            if name.startswith("pad"):
                mu = settings.friction
                for solid in solid_names:
                    ET.SubElement(
                        xml.find("contact"),
                        "pair",
                        geom1=solid,
                        geom2=name,
                        condim="4",
                        friction=numbers([mu, mu, 0.0002, 0.00001, 0.00001]),
                        solref=".008 1",
                        solimp=".94 .99 .001",
                    )
        xml.find(".//position[@name='squeeze']").set(
            "forcerange", numbers([-settings.force, settings.force])
        )
        self.configure_gripper(xml)
        self.model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.body = self.model.body("object").id
        if settings.mass_center_shift:
            apply_mass_shift(self.model, self.data, self.body, obj, settings.mass_center_shift)
        self.solids = {self.model.geom(name).id for name in solid_names}
        self.pads = {self.model.geom(k).id for k in ("pad_l", "pad_r")}
        self.table = self.model.geom("table").id
        self.hardware = {
            self.model.geom(k).id for k in tool.parts if not k.startswith("pad")
        }
        self.gripper_geoms = self.hardware | self.pads
        self.lift = self.model.joint("lift").qposadr[0]
        self.close = self.model.joint("close").qposadr[0]

    def configure_gripper(self, xml):
        """The validation model uses the fixed reference pad defined above."""

    def check_open(self, pose):
        return initial_check(self.obj, pose)

    def recorded_closure(self):
        return float(self.data.qpos[self.close])

    def neighbors(self):
        result = set()
        obstructed = False
        for c in self.data.contact:
            a, b = c.geom1, c.geom2
            if c.efc_address >= 0 and c.dist <= 0.0002:
                if self.table in (a, b) and (
                    a in self.gripper_geoms or b in self.gripper_geoms
                ):
                    obstructed = True
                if a in self.solids:
                    result.add(b)
                elif b in self.solids:
                    result.add(a)
        return result, obstructed or bool(result & self.hardware)

    def lift_target(self, contacts):
        return NORMAL_LIFT_TRAVEL

    def clears_support(self, contacts):
        return self.table not in contacts and self.data.xpos[self.body, 2] - self.obj.com[2] >= .032

    def trial(self, pose, record=False):
        reason, contacts = self.check_open(pose)
        if reason:
            return Trial(reason, contacts)
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.mocap_pos[0] = pose.origin
        d.mocap_quat[0] = Rotation.from_matrix(pose.rotation).as_quat(scalar_first=True)
        # The lift slide is expressed in the rotated mount frame. Lift in world Z.
        m.jnt_axis[m.joint("lift").id] = pose.rotation[2]
        mj.mj_forward(m, d)
        frames = []

        def advance(phase, steps):
            if record:
                frames.append(
                    (
                        phase,
                        d.xpos[self.body].copy(),
                        d.xquat[self.body].copy(),
                        float(d.qpos[self.lift]),
                        self.recorded_closure(),
                    )
                )
            mj.mj_step(m, d, nstep=steps)
            mj.mj_kinematics(m, d)

        for t in range(1, 21):
            d.ctrl[1] = self.gap * t / 20
            advance("Closing", 10)
            if self.neighbors()[1]:
                return Trial("Collision during closure", contacts, frames)
        advance("Closing", 35)
        neighbors, blocked = self.neighbors()
        if blocked:
            return Trial("Collision during closure", contacts, frames)
        if not self.pads.issubset(neighbors):
            return Trial("No two-pad grasp", contacts, frames)

        def relative_position():
            return d.xpos[self.body] - np.array([0, 0, d.qpos[self.lift]])

        ref = relative_position()
        quat = d.xquat[self.body].copy()
        def lift(start, stop, samples, phase):
            for t in range(1, samples + 1):
                fraction = t / samples
                d.ctrl[0] = start + (stop - start) * (3 * fraction * fraction - 2 * fraction * fraction * fraction)
                advance(phase, 8)
                nearby, blocked = self.neighbors()
                if blocked:
                    return nearby, False
            return nearby, True

        nearby, clear_path = lift(0., NORMAL_LIFT_TRAVEL, 20, "Lifting")
        if not clear_path:
            return Trial("Collision during lift", contacts, frames)
        target = self.lift_target(nearby)
        if target > NORMAL_LIFT_TRAVEL:
            _, clear_path = lift(NORMAL_LIFT_TRAVEL, target, 25, "Lifting higher")
            if not clear_path:
                return Trial("Collision during lift", contacts, frames)
        largest_slip = largest_tilt = 0.0
        reason = "Held"
        final_hold = deque(maxlen=4)
        for _ in range(12):
            advance("Holding", 10)
            position = relative_position()
            orientation = d.xquat[self.body]
            slip = float(np.linalg.norm(position - ref))
            tilt = rotation_distance(orientation, quat)
            largest_slip, largest_tilt = (
                max(largest_slip, slip),
                max(largest_tilt, tilt),
            )
            near, blocked = self.neighbors()
            if blocked:
                return Trial("Collision during hold", contacts, frames)
            clear = self.clears_support(near)
            two_pads = self.pads.issubset(near)
            if clear and two_pads:
                final_hold.append((position, orientation.copy()))
            else:
                final_hold.clear()
            if not clear:
                reason = "Did not clear table"
            elif reason == "Held" and (not two_pads or slip > 0.004 or tilt > 12):
                reason = "Slipped or rotated"
        if reason == "Slipped or rotated" and settled_between_pads(final_hold):
            reason = PARTIAL_HOLD
        if record:
            frames.append(
                (
                    reason if hold_credit(reason) else "Failed",
                    d.xpos[self.body].copy(),
                    d.xquat[self.body].copy(),
                    float(d.qpos[self.lift]),
                    self.recorded_closure(),
                )
            )
        return Trial(reason, contacts, frames, largest_slip, largest_tilt)
