"""What the camera sees of the swamp: only what is in view, and the water with everything that floats on it."""
import mujoco
import numpy as np

from body import WATER_LEVEL
from landscape import COARSE, HALF, current, grid, look, river
from swamp import ground, scenery

HIDDEN = 5  # the group of things that are not drawn
STEP_ASIDE = ("reed", "reedmace", "bulrush", "tussock", "iris", "rush", "rockrose", "waterlily", "duckweed", "grass", "crowfoot", "streamer")


class Scenery:
    """Draws only what the camera can see. Without this a picture would take many times longer."""

    def __init__(self, model):
        self.model, self.table = model, scenery()[3]
        first = model.geom("s0").id
        self.ids = np.arange(first, first + len(self.table))
        assert model.geom(int(self.ids[-1])).name == f"s{len(self.table) - 1}"
        names = [model.mesh(model.geom_dataid[k]).name for k in self.ids]
        self.soft = np.array([n.startswith("far_") or "crown" in n or "wood" in n or n.rstrip("0123") in STEP_ASIDE for n in names])
        self.aside, self.fixed = np.zeros(len(names), bool), False  # fixed: a film knows beforehand what will be in the way

    def measure(self, camera):
        """(distance, depth along the view, distance to the side, height in the picture) of every piece."""
        e, a = np.radians([camera.elevation, camera.azimuth])
        ahead = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        side = np.array([-np.sin(a), np.cos(a), 0])
        way = self.table[:, :3] - (camera.lookat - camera.distance * ahead)
        return np.linalg.norm(way, axis=1), way @ ahead, np.abs(way @ side), np.abs(way @ np.cross(side, ahead))

    def in_the_way(self, camera, margin=1.0):
        """Plants between the camera and the place it looks at."""
        _, depth, across, _ = self.measure(camera)
        radius, wide = self.table[:, 3], .3 * np.maximum(depth, 0)
        aside = (depth < margin * min(.8 * camera.distance, 4.5)) & (across < margin * (.25 + wide + .5 * radius))
        if camera.distance < 1:  # seen from above, plants right next to an animal would hide it as well
            reach = (.8 - .5 * np.sin(np.radians(camera.elevation))) * camera.distance
            aside |= (depth < margin * reach) & (across < margin * (.12 + wide + .25 * radius))
        return self.soft & aside

    def show(self, camera, shape=16 / 9, perched=()):
        """What stands in the way steps aside, and comes back only when it is well out of the way, so that nothing flickers."""
        if not self.fixed:
            self.aside = self.in_the_way(camera) | self.aside & self.in_the_way(camera, 1.5)
        far, depth, across, up = self.measure(camera)
        radius, start, end = self.table[:, 3:].T
        stays = self.aside.copy()
        for x, y, _ in perched:  # nobody may sit on a plant that has stepped aside
            stays[np.hypot(self.table[:, 0] - x, self.table[:, 1] - y) < .22] = False
        half = np.tan(np.radians(self.model.vis.global_.fovy / 2))
        seen = (across < depth * half * shape * 1.05 + 1.6 * radius) & (up < depth * half * 1.05 + 1.6 * radius) & (depth > -radius)
        seen |= far < 1.8 * radius  # its shadow may fall into the picture
        self.model.geom_group[self.ids] = np.where(seen & ~stays & (far >= start) & (far < end), 0, HIDDEN)


class Drift:
    """Leaves, foam and glints that float with the current and show where the water runs."""

    LEAVES, GLINTS = 170, 420

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        maps, (x, y) = river(), grid(COARSE)
        fast = np.hypot(maps["flow_x"], maps["flow_y"])
        self.fast = np.stack([x[fast > .025], y[fast > .025]], 1)  # where glints appear
        self.wet = np.stack([x[fast > .004], y[fast > .004]], 1)
        number = self.LEAVES + self.GLINTS
        self.foam = np.arange(number) % 3 == 0
        self.glint = np.arange(number) >= self.LEAVES
        self.turn = self.rng.uniform(0, 7, number)
        self.life, self.age = self.rng.uniform(1.5, 4, number), self.rng.uniform(0, 1.5, number)
        self.place = np.where(self.glint[:, None], self.anywhere(self.fast, number), self.anywhere(self.wet, number))
        self.speed = np.zeros(number)

    def anywhere(self, places, number):
        return places[self.rng.integers(len(places), size=number)] + self.rng.uniform(-COARSE / 2, COARSE / 2, (number, 2))

    def step(self, dt):
        flow = np.stack(current(*self.place.T, np.full(len(self.place), WATER_LEVEL)), 1)
        self.speed = np.hypot(*flow.T)
        new = self.place + dt * flow + ~self.glint[:, None] * self.rng.normal(0, .004 * np.sqrt(dt), self.place.shape)
        floats = look(ground(), *new.T) < WATER_LEVEL - .004
        self.place = np.where(floats[:, None], new, self.place)
        self.age += dt
        old = self.glint & (self.age > self.life)
        self.place[old], self.age[old] = self.anywhere(self.fast, old.sum()), 0
        gone = ~self.glint & (self.place[:, 0] > HALF[0] - .1)
        self.place[gone] = self.anywhere(self.wet[self.wet[:, 0] < -HALF[0] + .5], gone.sum())
        self.turn += dt * self.rng.normal(0, .3, len(self.turn))
        self.turn[self.glint] = np.arctan2(flow[self.glint, 1], flow[self.glint, 0])


def add_water(scene, model, drift=None, camera=None):
    """Lay the water over a finished picture. As a decoration it casts no shadow, unlike a part of the model."""
    def add(kind, size, place, turn, rgba):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.asarray(size, float), np.asarray(place, float), np.ravel(turn), np.float32(rgba))
        geom.category = mujoco.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1
        return geom

    if drift is not None:
        near = np.arange(len(drift.place))
        far = np.clip(camera.distance - .6, 0, 1) if camera is not None else 1  # glints are only good from a distance
        if camera is not None:
            near = near[np.linalg.norm(drift.place - camera.lookat[:2], axis=1) < 1.2 + 1.3 * camera.distance]
        for n in near:
            (x, y), a = drift.place[n], drift.turn[n]
            turn = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
            if drift.glint[n]:
                light = .5 * np.sin(np.pi * min(drift.age[n] / drift.life[n], 1)) * min(drift.speed[n] / .06, 1) * far
                size, color = (.02 + .5 * drift.speed[n], .0022, .0004), (.93, .96, .97, light)
            elif drift.foam[n]:
                size, color = (.004, .003, .0008), (.93, .93, .88, .8)
            else:
                size, color = (.013, .0055, .0007), (.62, .46, .2, 1)
            add(mujoco.mjtGeom.mjGEOM_ELLIPSOID, size, (x, y, WATER_LEVEL + .004), turn, color)
    if camera is not None and camera.lookat[2] - camera.distance * np.sin(np.radians(camera.elevation)) < WATER_LEVEL + .01:
        return  # the camera is under water
    # Looking down you see the bottom, looking across you see the sky in the water.
    across = 1 - abs(np.sin(np.radians(camera.elevation))) if camera is not None else .6
    veil = np.clip(.30 + .95 * across**2.5, 0, .95)
    if camera is not None:
        veil *= np.clip(.3 + .6 * camera.distance, .3, 1)  # close up you look through it
    for name, alpha in (("far_water", veil), ("surface", veil)):
        mesh, turn = model.mesh(name).id, np.zeros(9)
        mujoco.mju_quat2Mat(turn, model.mesh_quat[mesh])  # MuJoCo stores meshes along their main axes
        geom = add(mujoco.mjtGeom.mjGEOM_MESH, np.ones(3), model.mesh_pos[mesh] + [0, 0, WATER_LEVEL], turn, [1, 1, 1, alpha])
        geom.dataid, geom.matid = 2 * mesh, model.material({"surface": "water"}.get(name, name)).id
        geom.texcoord, geom.texrepeat[:] = 1, 1  # without this the picture is not laid on by its coordinates
        geom.specular, geom.shininess = .9, .9


def add_sky(scene, camera, light, weather):
    """Night, clouds and lightning as a tinted glass right in front of the camera, and the rain. light is 0 at night and 1 by day."""
    dusk, dark, grey = 4 * light * (1 - light), 1 - light, weather["cloud"] * light
    e, a = np.radians([camera.elevation, camera.azimuth])
    ahead = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    side = np.array([-np.sin(a), np.cos(a), 0])
    up, eye = np.cross(ahead, side), camera.lookat - camera.distance * ahead

    def add(kind, size, place, turn, rgba):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.asarray(size, float), place, np.ravel(turn), np.float32(rgba))
        geom.category, geom.emission, geom.specular = mujoco.mjtCatBit.mjCAT_DECOR, 1, 0
        scene.ngeom += 1

    if weather["rain"] > .05 and eye[2] > WATER_LEVEL:
        rng = np.random.default_rng(int(weather["time"] * 1000))
        lean = up * 0 + [.3 * weather["wind"], 0, -1]  # the wind comes from the west
        lean = lean / np.linalg.norm(lean)
        cross = np.cross(lean, ahead)
        cross /= np.linalg.norm(cross)
        drop = np.stack([cross, np.cross(lean, cross), lean], 1)
        for depth, u, v in rng.uniform((.25, -1, -1), (1.6, 1, 1), (round(420 * weather["rain"]), 3)):
            far = depth * max(camera.distance, .5)
            add(mujoco.mjtGeom.mjGEOM_BOX, (.0013 * far, .0013 * far, .035 * far), eye + far * (ahead + .8 * u * side + .45 * v * up), drop, (.78, .84, .90, .34))
        for x, y in camera.lookat[:2] + rng.uniform(-1, 1, (round(300 * weather["rain"]), 2)) * (.6 + .9 * camera.distance):
            if abs(x) < HALF[0] and abs(y) < HALF[1] and look(ground(), x, y) < WATER_LEVEL:
                wide = rng.uniform(.004, .010) * (1 + .3 * camera.distance)
                add(mujoco.mjtGeom.mjGEOM_ELLIPSOID, (wide, wide, .0004), (x, y, WATER_LEVEL + .004), np.eye(3), (.8, .86, .9, .35))
    if weather["fog"] > .05 and eye[2] > WATER_LEVEL:  # thin layers of mist, one behind the other. MuJoCo's own fog cannot change
        for far in np.geomspace(.8, 14, 22) * max(camera.distance / 5, .5):
            add(mujoco.mjtGeom.mjGEOM_BOX, (.0002, 1.2 * far, .8 * far), eye + far * ahead, np.stack([ahead, side, up], 1), (*np.array([.70, .75, .78]) * (.25 + .75 * light), .05 * weather["fog"]))
    # Close up the night is a little lighter, else small animals disappear.
    layers = [((.44 if camera.distance > 1 else .2) * dark**1.3 + .06 * dusk, np.array([.02, .045, .12]) * dark + np.array([.34, .17, .05]) * dusk),
              (.34 * grey, (.13, .16, .20)), (.45 * weather["flash"], (.93, .95, 1))]
    for n, (alpha, color) in enumerate(layers):
        if alpha > .01:  # MuJoCo draws nothing that is closer than 2 cm
            add(mujoco.mjtGeom.mjGEOM_BOX, (.0002, .05, .05), eye + (.026 - .001 * n) * ahead, np.stack([ahead, side, up], 1), (*color, alpha))
