"""Indoor bench, in metres. Object transforms are translations on the support plane."""

import math

import numpy as np
import trimesh
from PIL import Image

from grippers import gripper_model
from interiors import FLOOR, furniture_bounds, room_models, workshop_finish
from room_objects import ASSETS, COLORS as HOME_COLORS

FLOOR_Z = FLOOR
STATION_GAP = 0.165
COLORS = ((142, 92, 62), (201, 158, 97), (84, 143, 129), (155, 100, 74), (110, 125, 138))


def supply_color(name):
    return (200, 113, 102) if name == "Eraser" else (125, 145, 159)


def layout(objects):
    names = list(objects)
    cols = min(3, len(names))
    rows = math.ceil(len(names) / cols)
    sizes = np.array([objects[n].mesh.extents[:2] for n in names])
    pitch = sizes.max(axis=0) + STATION_GAP
    locations = {}
    for i, name in enumerate(names):
        row, col = divmod(i, cols)
        row_count = min(cols, len(names) - row * cols)
        locations[name] = np.array([(col - (row_count - 1) / 2) * pitch[0],
                                     (row - (rows - 1) / 2) * pitch[1], 0.0])
    size = pitch * [cols, rows] + [0.015, 0.06]
    return locations, size


def oak_surface(w, d):
    pixels = Image.open(ASSETS / "oak.jpg").copy()
    pixels.format = "JPEG"
    mesh = trimesh.Trimesh(
        vertices=[[-w/2,-d/2,-.0001], [w/2,-d/2,-.0001], [w/2,d/2,-.0001], [-w/2,d/2,-.0001]],
        faces=[[0,1,2],[0,2,3]], process=False,
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=[[0,0],[1,0],[1,1],[0,1]],
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=pixels,
                                                      metallicFactor=0, roughnessFactor=.85),
    )
    return mesh


class Workbench:
    def __init__(self, scene, scale, objects, select, stock, fixture, surface_click=None, bind_drag=None, theme="Workshop"):
        self.bind_drag = bind_drag
        self.surface_click = surface_click
        self.scene, self.scale, self.select = scene, scale, select
        self.stock, self.fixture = stock, fixture
        self.open = {"left": 0., "right": 0., "shade": 0.}
        self.hinges = {}
        self.cabinet_items = {}
        self.theme = theme
        if theme != "Workshop":
            self.open = {"lamp": 1., "storage": 0.}
        self.names_visible = False
        self.environment_key = None
        self.fixtures = []
        self.nodes = []
        self.maps = {}
        self.compare = False
        self.props = {}
        self.labels = {}
        self.guides = []
        self.frame = scene.add_frame("/room", show_axes=False)
        self.build(objects)

    def build(self, objects):
        for node in reversed(self.nodes):
            node.remove()
        self.nodes.clear()
        for handle, _ in self.maps.values():
            handle.remove()
        self.maps.clear()
        self.props.clear()
        self.labels.clear()
        planned, dimensions = layout(objects)
        if self.theme != "Workshop":
            dimensions = np.maximum(dimensions, (.88,.55) if self.theme=="Bedroom" else (1.02,.59))
        if getattr(self, "locations", None) is not None:
            # Existing objects keep their world locations, including floor landings.
            old = self.locations
            self.locations = {n: old[n] for n in objects if n in old}
            w, d = self.size
            for n in objects.keys() - self.locations.keys():
                at = planned[n].copy()
                at[1] = np.clip(at[1], -d/2+objects[n].mesh.extents[1]/2, d/2-objects[n].mesh.extents[1]/2)
                while any(abs(at[2]-other[2]) < .01 and
                          np.all(abs(at[:2]-other[:2]) < (objects[n].mesh.extents[:2]+objects[k].mesh.extents[:2])/2 + STATION_GAP-1e-8)
                          for k,other in self.locations.items()):
                    at[0] += objects[n].mesh.extents[0] + STATION_GAP
                self.locations[n] = at
                w = max(w, 2*abs(at[0])+objects[n].mesh.extents[0]+.08)
            self.size = np.array([w,d])
        else:
            self.locations, self.size = planned, dimensions
        w, d = self.size
        key = (self.theme, float(w), float(d), tuple(n for n in self.stock if n in objects))
        if key != self.environment_key:
            for handle in reversed(self.fixtures):
                handle.remove()
            self.fixtures.clear()
            self.cabinet_items.clear()
            self.hinges.clear()
            self.blockers = furniture_bounds(self.theme, w, d)
            if self.theme == "Workshop":
                self.build_workshop(objects)
            else:
                self.build_home()
            self.environment_key = key
        self.build_items(objects)

    def build_workshop(self, objects):
        w, d = self.size
        scale = self.scale
        def box(name, center, size, color):
            handle = self.scene.add_box("/room/" + name, color=color,
                dimensions=np.array(size)*scale, position=np.array(center)*scale)
            self.fixtures.append(handle)
            return handle

        wood = (164, 128, 93)
        steel = (60, 79, 78)
        wall = (199, 209, 201)
        box("worktop", (0,0,-.016), (w,d,.030), wood)
        self.fixtures.append(self.scene.add_mesh_trimesh("/room/oak", oak_surface(w,d), scale=scale))
        for i, x in enumerate((-w/2+.034, w/2-.034)):
            for j, y in enumerate((-d/2+.032, d/2-.032)):
                box(f"leg-{i}-{j}", (x,y,-.37), (.035,.035,.69), steel)
            box(f"footrail-{i}", (x,0,-.54), (.024,d-.06,.026), steel)
        box("apron",(0,-d/2+.035,-.055),(w-.06,.022,.05),steel)
        for i, part in enumerate(self.fixtures):
            if i < 2 and self.surface_click:
                part.on_click(lambda e: self.surface_click("table", e))
            else:
                part.on_click(lambda e: self.fixture("table"))
        back = d/2+.17
        width = max(3.,w*3.2)
        box("wall",(0,back,.0),(width,.025,1.62),wall)
        box("return-wall",(-width/2,back-.9,0),(.025,1.8,1.62),(222,218,203))
        extras, flooring = workshop_finish(float(w), float(d))
        self.fixtures.append(self.scene.add_glb("/room/tools",extras,scale=scale))
        floor = self.scene.add_glb("/room/floor",flooring,scale=scale)
        self.fixtures.append(floor)
        if self.surface_click:
            floor.on_click(lambda e: self.surface_click("floor", e))
        box("skirting",(0,back-.016,-.68),(width,.014,.07),(223,222,205))
        wx, wz = -.30*w, .235
        ww, wh = .51,.34
        window = [box("window-trim",(wx,back-.022,wz),(ww+.034,.025,wh+.034),(226,226,209)),
                  box("window-glass",(wx,back-.037,wz),(ww,.008,wh),(208,232,241))]
        for i, xx in enumerate((wx-ww/2,wx,wx+ww/2)):
            window.append(box(f"mullion-{i}",(xx,back-.045,wz),(.012,.014,wh+.01),steel))
        for i, zz in enumerate((wz-wh/2,wz+.025,wz+wh/2)):
            window.append(box(f"transom-{i}",(wx,back-.045,zz),(ww,.014,.009),steel))
        window.append(box("sill",(wx,back-.055,wz-wh/2-.011),(ww+.07,.095,.018),wood))
        self.shade_top = np.array([wx, back-.061, wz+wh/2])
        self.shade = box("shade-cloth", self.shade_top, (ww,.004,.01), (224, 209, 172))
        self.hem = box("shade-rail",self.shade_top,(ww+.008,.010,.008),steel)
        for panel in [*window,self.shade,self.hem]:
            panel.on_click(lambda e: self.fixture("shade"))

        cx = wx + ww/2 + .23
        self.cabinet_center = np.array([cx,back-.076,.23])
        box("cabinet-back",(cx,back-.019,.26),(.30,.012,.22),wood)
        for z in (.15,.37):
            box(f"cabinet-board-{z}",(cx,back-.067,z),(.31,.105,.009),wood)
        for i, (key, side) in enumerate((("left",-1),("right",1))):
            box(f"jamb-{key}",(cx+side*.15,back-.066,.26),(.008,.102,.22),wood)
            hinge = self.scene.add_frame(f"/room/hinge-{key}", show_axes=False,
                                        position=np.array([cx+side*.15,back-.122,.26])*scale)
            self.hinges[key] = hinge
            self.fixtures.append(hinge)
            panel = box(f"hinge-{key}/door", (-side*.075,0,0), (.147,.012,.214), (187,196,178))
            pull = box(f"hinge-{key}/pull", (-side*.138,-.012,-.023),(.006,.014,.042),steel)
            for part in (panel,pull):
                part.on_click(lambda e, k=key: self.fixture(k))
            for name,obj in list(self.stock.items())[i:i+1]:
                if name in objects:
                    continue
                location = np.array([cx+side*.075,back-.079,.155])
                part = self.scene.add_mesh_simple(f"/room/supply-{key}",obj.mesh.vertices*scale,
                            obj.mesh.faces,position=location*scale,color=supply_color(name), flat_shading=True)
                part.on_click(lambda e,n=name:self.select(n))
                self.cabinet_items[key] = part
                self.fixtures.append(part)
        for key, amount in self.open.items():
            self.pose_fixture(key, amount)

    def build_home(self):
        w,d = map(float,self.size)
        fixtures, top, floor, shade, light, moving, self.storage_pivot = room_models(self.theme,w,d)
        def model(name, asset):
            node=self.scene.add_glb("/room/" + name, asset, scale=self.scale)
            self.fixtures.append(node)
            return node
        model("interior", fixtures)
        model("top", top).on_click(lambda e: self.surface_click("table",e))
        model("floor", floor).on_click(lambda e: self.surface_click("floor",e))
        model("light-fixture",shade).on_click(lambda e: self.fixture("lamp"))
        self.storage = model("storage",moving)
        self.storage.on_click(lambda e: self.fixture("storage"))
        self.pose_fixture("storage", self.open["storage"])
        self.lamp = self.scene.add_light_point("/room/warm-light",position=np.asarray(light)*self.scale,
            color=(255,215,161),intensity=.108*self.scale**2,distance=.78*self.scale)
        self.fixtures.append(self.lamp)
        self.pose_fixture("lamp",self.open.get("lamp",1.))

    def obstruction(self,position,bounds):
        low,high=bounds+position-[0,0,bounds[0,2]]
        for name,a,b in self.blockers:
            if np.all(low < b) and np.all(high > a):
                return f"Move clear of the {name.lower()}."
        return ""

    def object_node(self,path,obj,at):
        skin=getattr(obj,"visual_mesh",None)
        if skin is not None:
            return self.scene.add_mesh_trimesh(path,skin,scale=self.scale,position=at*self.scale)
        index=self.item_order.index(obj.name)
        color=HOME_COLORS.get(obj.name, supply_color(obj.name) if obj.name in self.stock else COLORS[index%len(COLORS)])
        return self.scene.add_mesh_simple(path,obj.mesh.vertices*self.scale,obj.mesh.faces,color=color,
            position=at*self.scale,flat_shading=obj.box or obj.name in ("Tapered block","Shouldered bottle"))

    def build_items(self, objects):
        self.item_order = list(objects)
        for index, obj in enumerate(objects.values()):
            self.build_item(index, obj)

    def build_item(self, index, obj):
        name, scale = obj.name, self.scale
        at = self.locations[name]
        mesh = self.object_node(f"/items/item-{index}", obj, at)
        mesh.on_click(lambda event: self.select(name, event))
        if self.bind_drag:
            self.bind_drag(name, mesh)
        self.props[name] = mesh
        label = self.scene.add_label(f"/captions/item-{index}", name,
            position=(at + [0, -obj.mesh.extents[1]/2 - .017, .001]) * scale,
            font_screen_scale=.77, anchor="top-center")
        self.labels[name] = label
        self.nodes.extend((mesh, label))

    def update_item(self, obj):
        for node in (self.props[obj.name], self.labels[obj.name]):
            node.remove()
            self.nodes.remove(node)
        self.color_item(obj.name, None, None)
        self.build_item(self.item_order.index(obj.name), obj)

    def pose_fixture(self, key, amount):
        self.open[key] = amount
        if key == "lamp":
            self.lamp.intensity = .108 * self.scale**2 * amount
        elif key == "storage":
            if self.theme == "Bedroom":
                self.storage.position = (self.storage_pivot + [0., -.25*amount, 0.])*self.scale
            else:
                angle = np.deg2rad(-102*amount)
                self.storage.wxyz = (math.cos(angle/2), 0., 0., math.sin(angle/2))
                self.storage.position = self.storage_pivot*self.scale
        elif key == "shade":
            length = .018 + .312 * amount
            self.shade.dimensions = np.array([.51,.004,length])*self.scale
            self.shade.position = (self.shade_top-[0,0,length/2])*self.scale
            self.hem.position = (self.shade_top-[0,0,length])*self.scale
        else:
            angle = np.deg2rad(102 * amount) * (-1 if key == "left" else 1)
            self.hinges[key].wxyz = (math.cos(angle/2),0.,0.,math.sin(angle/2))
            if key in self.cabinet_items:
                self.cabinet_items[key].visible = amount > .45

    def color_item(self, name, result, mesh):
        previous = self.maps.pop(name, None)
        if previous is not None:
            previous[0].remove()
        if result is not None:
            index = self.item_order.index(name)
            handle = self.scene.add_mesh_trimesh(
                f"/comparison/item-{index}", mesh, scale=self.scale,
                position=self.locations[name]*self.scale, visible=False,
            )
            handle.on_click(lambda e: self.select(name, e))
            if self.bind_drag:
                self.bind_drag(name, handle)
            self.maps[name] = (handle, result)

    def show(self, active, overview, tabletop):
        self.frame.visible = tabletop
        for name, mesh in self.props.items():
            color = name in self.maps and self.compare and overview and name != active
            mesh.visible = name != active and not color
            if name in self.maps:
                self.maps[name][0].visible = color
            self.labels[name].visible = overview and self.names_visible

    def clear_guides(self):
        for handle in self.guides:
            handle.remove()
        self.guides.clear()

    def show_landing_spots(self, points, surface, choose):
        self.clear_guides()
        ring = trimesh.creation.annulus(r_min=.014, r_max=.018, height=.0005, sections=40)
        for i, point in enumerate(points):
            handle = self.scene.add_mesh_simple(
                f"/landing/spot-{i}", ring.vertices * self.scale, ring.faces,
                color=(22, 153, 137), position=(point + [0, 0, .0005]) * self.scale,
                cast_shadow=False, receive_shadow=False,
            )
            handle.on_click(lambda e, at=point: choose(at, surface))
            self.guides.append(handle)

    def neighbors(self, name, objects):
        origin = self.locations[name]
        return [(objects[n], at-origin) for n, at in self.locations.items() if n != name]

    def grasp_neighbors(self, name, objects, gripper, mm, degrees):
        """Return only workpieces near the complete grasp and error sweeps."""
        obj = objects[name]
        tool = gripper_model(gripper)
        midpoint = np.array([tool.gap / 2, 0., 0.])
        reach = max(
            np.linalg.norm(np.abs(np.asarray(center) - midpoint) + half)
            for center, half in tool.parts.values()
        )
        pad_half = np.asarray(tool.parts["pad_l"][1])[1:]
        diagonal = np.linalg.norm(obj.mesh.extents)
        error_shift = mm / 1000 * np.sqrt(2.)
        angular_shift = 2 * diagonal * np.sin(np.deg2rad(degrees) / 2.)
        # Include approach motion, both pad offsets and room for a loose
        # workpiece to shift during contact before it is released.
        margin = reach + .032 + 2 * np.linalg.norm(pad_half) + error_shift + angular_shift + .020
        low, high = obj.mesh.bounds[:, :2]
        nearby = []
        for other, offset in self.neighbors(name, objects):
            bounds = other.mesh.bounds[:, :2] + offset[:2]
            separation = np.maximum(bounds[0] - high, low - bounds[1])
            if np.linalg.norm(np.maximum(separation, 0.)) <= margin:
                nearby.append((other, offset))
        return nearby
