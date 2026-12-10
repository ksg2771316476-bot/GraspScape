"""Pointer placement in world metres, with the original grab point as the anchor."""
from dataclasses import dataclass, field
from urllib.parse import quote

import numpy as np
from scipy.spatial.transform import Rotation

from workbench import FLOOR_Z

GRASP = "G · Grasp"
HEATMAP = "H · Difficulty"


def cursor_url(closed):
    # The hotspot is midway between the two contact pads.
    left, right = (10, 22) if closed else (5, 27)
    outline = (f"M13 2h6v5H13z M{left-2} 8h{right-left+4}v5h-3v12"
               f"h-5v-6h2v-6H{left+3}v6h2v6h-5V13h-2z")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32">'
           f'<path d="{outline}" fill="#174d4a" stroke="white" stroke-width="2.5" stroke-linejoin="round"/>'
           f'<path d="{outline}" fill="#174d4a" stroke="#173938" stroke-width=".7" stroke-linejoin="round"/>'
           '<circle cx="16" cy="23" r="1.6" fill="#50ffcd" stroke="#133d39"/></svg>')
    return 'url("data:image/svg+xml,' + quote(svg, safe="") + '") 16 23'


OPEN_CURSOR, CLOSED_CURSOR = cursor_url(False), cursor_url(True)


def cursor_style(grasp, holding):
    if not grasp:
        return ""
    return (f"<style>canvas{{cursor:{CLOSED_CURSOR if holding else OPEN_CURSOR},grab!important}}"
            f"canvas:active{{cursor:{CLOSED_CURSOR},grabbing!important}}</style>")


@dataclass
class FreeDrag:
    name: str
    target: object
    source: np.ndarray
    anchor: np.ndarray
    pointer: np.ndarray
    position: np.ndarray
    bounds: np.ndarray
    rotation: Rotation = field(default_factory=Rotation.identity)
    height: float = .035
    surface: str = "table"
    reason: str = ""
    rotating: bool = False
    screen: np.ndarray = field(default_factory=lambda: np.zeros(2))
    pointer_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def reanchor_pointer(self, eye, camera_forward):
        """Rebase the translation gesture after a turn, keeping the object under control."""
        origin = self.position - [0., 0., self.bounds[0, 2]]
        ray = origin + self.rotation.apply(self.anchor) - eye
        depth = np.dot(ray, camera_forward)
        if depth > 1e-8:
            # Viser projects pointer events onto a fixed camera-facing plane.
            # Intersect the new grab-point ray with that same plane.
            on_plane = eye + ray * (np.dot(self.pointer - eye, camera_forward) / depth)
            self.pointer_offset = on_plane - self.pointer

    def turned_pose(self, obj, turn):
        """Turn around the mass center, raising it only when needed to clear the support."""
        center = self.position - [0., 0., self.bounds[0, 2]] + self.rotation.apply(obj.com)
        rotation = turn * self.rotation
        vertices = rotation.apply(obj.mesh.vertices)
        bounds = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
        position = center - rotation.apply(obj.com) + [0., 0., bounds[0, 2]]
        level = FLOOR_Z if self.surface == "floor" else 0.
        position[2] = max(position[2], level + .005)
        return rotation, bounds, position


def pointer_turn(delta, aspect, view_rotation):
    """Horizontal and vertical pointer motion turn the near face toward the pointer."""
    dx, dy = delta
    # Normalized screen coordinates have separate X/Y scales. In OpenCV camera
    # coordinates X points right, Y down and Z away from the viewer.
    camera_vector = np.array([dy, -dx * aspect, 0.]) * (2.5 * np.pi)
    return Rotation.from_rotvec(view_rotation.apply(camera_vector))


def point_on_plane(eye, direction, z):
    if direction[2] >= -1e-8 or eye[2] <= z:
        return None
    return eye + direction * ((z - eye[2]) / direction[2])


def drag_position(eye, pointer, anchor, height, size):
    """XY follows the pointer, while height is measured above the pointed-at support."""
    direction = pointer - eye
    table_hit = point_on_plane(eye, direction, 0.)
    if table_hit is not None and np.all(np.abs(table_hit[:2]) <= size / 2):
        surface, level = "table", 0.
    else:
        surface, level = "floor", FLOOR_Z
    contact = point_on_plane(eye, direction, level + height + anchor[2])
    if contact is None:
        return None
    position = contact - anchor
    position[2] = level + height
    return surface, position


def can_carry(name, position, bounds, size, objects, locations):
    """A blocked landing spot can still be crossed with sufficient vertical clearance."""
    origin = position - [0., 0., bounds[0, 2]]
    low, high = bounds + origin
    if low[2] < 0 and np.all(low[:2] < size / 2) and np.all(high[:2] > -size / 2):
        return False
    for other, location in locations.items():
        if other != name:
            other_low, other_high = objects[other].mesh.bounds + location
            if np.all(low < other_high) and np.all(high > other_low):
                return False
    return True


def landing_error(name, position, bounds, surface, size, objects, locations):
    """Reserve the actual footprint of a manually carried object and a small contact gap."""
    half = (bounds[1, :2] - bounds[0, :2]) / 2
    xy = position[:2] + bounds[:, :2].mean(axis=0)
    if surface == "table":
        if np.any(np.abs(xy) + half > size / 2 - .002):
            return "Move farther from the table edge."
    else:
        width = max(3., size[0] * 3.2)
        depth = 2.2 + size[1]
        if (abs(xy[0]) + half[0] > width / 2 - .02 or
                abs(xy[1] + .20) + half[1] > depth / 2 - .02 or
                xy[1] + half[1] > size[1]/2 + .12):
            return "Move inside the room."
        if np.all(np.abs(xy) - half < size / 2 + .01):
            return "Move clear of the workbench."
    level = 0. if surface == "table" else FLOOR_Z
    for other, at in locations.items():
        if other == name or abs(at[2] - level) > .01:
            continue
        if np.all(np.abs(at[:2] - xy) < half + objects[other].mesh.extents[:2]/2 + .004):
            return f"Leave room for {other}."
    return ""
