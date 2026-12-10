"""Two-jaw tools in the analysis coordinate system (metres)."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


STANDARD = "Standard 80 mm"
FRANKA = "Franka Hand"
ROBOTIQ = "Robotiq 2F-85"
WSG = "Weiss WSG 50"
PIPER = "AgileX PiPER"
GRIPPERS = (STANDARD, FRANKA, ROBOTIQ, WSG, PIPER)
URDFS = {
    FRANKA: "franka-hand.urdf",
    ROBOTIQ: "robotiq-2f85.urdf",
    WSG: "weiss-wsg50.urdf",
    PIPER: "agilex-piper.urdf",
}
COLORS = {
    STANDARD: ((152, 172, 187), (42, 50, 61)),
    FRANKA: ((217, 222, 221), (40, 50, 52)),
    ROBOTIQ: ((67, 77, 86), (29, 35, 39)),
    WSG: ((168, 177, 184), (43, 55, 64)),
    PIPER: ((196, 205, 226), (42, 46, 54)),
}
GAP = .080
PARTS = {
    "pad_l": ((-.002, 0, 0), (.002, .004, .005)),
    "pad_r": ((GAP + .002, 0, 0), (.002, .004, .005)),
    "arm_l": ((-.0055, 0, .022), (.0015, .004, .027)),
    "arm_r": ((GAP + .0055, 0, .022), (.0015, .004, .027)),
    "bridge": ((GAP / 2, 0, .052), (GAP / 2 + .007, .007, .003)),
}


@dataclass(frozen=True)
class Gripper:
    gap: float
    parts: dict
    housing: tuple
    pad: tuple


@lru_cache(maxsize=len(GRIPPERS))
def gripper_model(name=STANDARD):
    housing, pad = COLORS[name]
    if name == STANDARD:
        return Gripper(GAP, PARTS, housing, pad)

    path = Path(__file__).resolve().parent / "assets" / "grippers" / URDFS[name]
    robot = ET.parse(path).getroot()
    travels = {joint.find("child").get("link"): float(joint.find("limit").get("upper"))
               for joint in robot.findall("joint[@type='prismatic']")}
    gap = travels["left"] + travels["right"]
    parts = {}
    for link in robot.findall("link"):
        side = link.get("name")
        translation = -travels["left"] if side == "left" else travels["right"] if side == "right" else 0.
        for collision in link.findall("collision"):
            center = list(map(float, collision.find("origin").get("xyz").split()))
            # The app anchors at the left inner pad face with both jaws open.
            center[0] += travels["left"] + translation
            half = tuple(float(dimension) / 2 for dimension in collision.find("geometry/box").get("size").split())
            parts[collision.get("name")] = (tuple(center), half)
    if set(parts) != set(PARTS):
        raise ValueError(f"Unexpected collision links in {path.name}")
    # Preserve a common part order for rendering and the simulation.
    return Gripper(gap, {part: parts[part] for part in PARTS}, housing, pad)
