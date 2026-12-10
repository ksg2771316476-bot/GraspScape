"""Controls and scene overlays for browsing tested grasps."""

import math

import numpy as np
import viser

from grippers import gripper_model
from physics import PARTIAL_HOLD


PANEL_STYLE = """
<style>
.gs-header { padding: 14px 12px 12px; margin: 2px 6px 10px; border-radius: 14px;
  background: linear-gradient(125deg,#122e2a,#1d5148); color: #f7fffc; }
.gs-header small { display: block; color: #b9d9cd; font-size: 11px; line-height: 1.35; }
.gs-header strong { display: block; font-size: 23px; line-height: 1.16;
  margin-top: 3px; letter-spacing: -.028em; }
.gs-pose-hint, .gs-preview-key { margin: 1px 2px; color: #415c53; font-size: 11px; line-height: 1.4; }
.gs-preview-key { margin: 4px 8px; }
.gs-preview-key b { color: #786018; }
.gs-pose-page { margin: 0 4px; color: #415c53; font-size: 11px; text-align: center; }
div:has(> div > .gs-pose-hint), div:has(> div > .gs-action-grid) {
  display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 5px; padding: 5px 7px;
}
div:has(> div > .gs-pose-hint) > div:has(> .gs-pose-hint),
div:has(> div > .gs-pose-hint) > div:has(> .gs-pose-page),
div:has(> div > .gs-action-grid) > div:has(> .gs-action-grid) { grid-column: 1 / -1; }
div:has(> div > .gs-pose-hint) > div:has(> button),
div:has(> div > .gs-action-grid) > div:has(> button) { margin: 0; padding: 0; min-width: 0; }
div:has(> div > .gs-pose-hint) > div > button { min-height: 36px; height: auto;
  width: 100%; border-radius: 7px; padding: 4px 6px; color: #193e34; }
div:has(> div > .gs-pose-hint) > div > button:not(:disabled):hover { filter: brightness(.96); }
div:has(> div > .gs-pose-hint) > div > button:not(:disabled):focus-visible { outline-offset: 1px; }
div:has(> div > .gs-pose-hint) .mantine-Button-label { white-space: pre-line;
  height: auto; line-height: 1.24; text-align: left; font-size: 11px; }
div:has(> div > .gs-pose-page) > div:nth-last-child(-n+2) > button { min-height: 29px; }
div:has(> div > .gs-action-grid) > div > button { min-height: 34px; border-radius: 8px; }
div:has(> div > .gs-action-grid) .mantine-Button-label {
  font-size: 11px; white-space: normal; height: auto; line-height: 1.18; }
</style>
"""

PAGE_SIZE = 6
RESULT_COLORS = {
    "Stable hold": ((223, 242, 233), (112, 193, 164)),
    "Held after slipping": ((250, 239, 208), (238, 190, 101)),
    "Failed": ((246, 229, 226), (226, 159, 147)),
}


def result_label(outcome):
    if outcome == "Held":
        return "Stable hold"
    if outcome == PARTIAL_HOLD:
        return "Held after slipping"
    return "Failed"


class PoseExplorer:
    def __init__(self, gui, scene, scale, on_pick, on_page):
        self.scale = scale
        self.site = None
        self.labels = ()
        self.order = ()
        self.page = 0
        self.buttons = []
        self.folder = gui.add_folder("Grasp directions", expand_by_default=True)
        with self.folder:
            gui.add_html(
                '<p class="gs-pose-hint">Choose a tested pose to see where the two fingers line up.</p>'
            )
            for i in range(PAGE_SIZE):
                button = gui.add_button("—", visible=False)
                button.on_click(lambda event, slot=i: on_pick(slot))
                self.buttons.append(button)
            self.page_text = gui.add_html("", visible=False)
            self.back = gui.add_button("Previous", color=(227, 237, 232))
            self.forward = gui.add_button("Next", color=(227, 237, 232))
            self.back.on_click(lambda event: on_page(-1))
            self.forward.on_click(lambda event: on_page(1))

        self.arrows = scene.add_arrows(
            "/active/pose-closing-arrows", np.zeros((2, 2, 3)), (255, 204, 63),
            shaft_radius=.0007 * scale, head_radius=.0021 * scale,
            head_length=.0045 * scale, visible=False,
        )

    @property
    def controls(self):
        return [*self.buttons, self.back, self.forward]

    def render(self, site, choices, selected, best, *, follow_selection=True):
        if site != self.site or set(self.order) != set(choices):
            self.site = site
            self.order = tuple(sorted(
                choices, key=lambda label: (label == selected, choices[label].rank), reverse=True,
            ))
            self.page = 0
        if follow_selection and selected in self.order:
            self.page = self.order.index(selected) // PAGE_SIZE
        pages = max(1, math.ceil(len(self.order) / PAGE_SIZE))
        self.page = min(pages - 1, max(0, self.page))
        start = self.page * PAGE_SIZE
        self.labels = self.order[start:start + PAGE_SIZE]
        self.folder.visible = bool(choices)
        self.page_text.visible = pages > 1
        self.page_text.content = f'<div class="gs-pose-page">Page {self.page + 1} of {pages} · {len(self.order)} poses</div>'
        self.back.visible = self.forward.visible = pages > 1
        self.back.disabled = self.page == 0
        self.forward.disabled = self.page == pages - 1
        for i, button in enumerate(self.buttons):
            button.visible = i < len(self.labels)
            if not button.visible:
                continue
            label = self.labels[i]
            angle = choices[label]
            active = selected == label
            number = label.split(" · ", 1)[0]
            status = result_label(angle.nominal)
            heading = f"Pose {number}" + (" · Selected" if active else "")
            detail = "Recommended" if angle.pose is best else status
            button.label = f"{heading}\n{detail}"
            light, accent = RESULT_COLORS[status]
            button.color = accent if active else light

    def draw(self, pose):
        tool = gripper_model(pose.gripper)
        points = []
        for name, sign in (("pad_l", 1), ("pad_r", -1)):
            center, half = tool.parts[name]
            tip = np.asarray(center) + [sign * (half[0] + .001), 0., half[2] + .003]
            start = tip - [sign * .013, 0., 0.]
            points.append([start, tip])
        self.arrows.points = (np.asarray(points) @ pose.rotation.T + pose.origin) * self.scale
        self.arrows.visible = True
