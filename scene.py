"""What the camera sees of the swamp: only what is in view, what floats on the water, and the rain."""
import numpy as np

from body import WATER_LEVEL
from landscape import COARSE, HALF, current, grid, look, river
from renderer import look_at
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
        self.there = np.ones(model.ngeom, bool)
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
        if camera.distance > 9:  # seen from high above, a single crown near the camera would fill the picture
            aside |= radius > .30 / margin * np.maximum(depth, .1)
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
        here = ~stays & (far >= start) & (far < end)
        self.there[self.ids] = here  # also what only casts a shadow into the picture or shows in the water
        self.model.geom_group[self.ids] = np.where(seen & here, 0, HIDDEN)


class Drift:
    """Leaves and flakes of foam that float with the current and show where the water runs."""

    LEAVES = 170

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        maps, (x, y) = river(), grid(COARSE)
        fast = np.hypot(maps["flow_x"], maps["flow_y"])
        self.wet = np.stack([x[fast > .004], y[fast > .004]], 1)
        self.foam = np.arange(self.LEAVES) % 3 == 0
        self.turn, self.size = self.rng.uniform(0, 7, self.LEAVES), self.rng.uniform(.7, 1.3, (self.LEAVES, 1))
        self.color = np.array([.40, .22, .06]) * self.rng.uniform(.5, 1.3, (self.LEAVES, 1)) * self.rng.uniform(.8, 1.2, (self.LEAVES, 3))
        self.place = self.anywhere(self.wet, self.LEAVES)

    def anywhere(self, places, number):
        return places[self.rng.integers(len(places), size=number)] + self.rng.uniform(-COARSE / 2, COARSE / 2, (number, 2))

    def step(self, dt):
        flow = np.stack(current(*self.place.T, np.full(len(self.place), WATER_LEVEL)), 1)
        new = self.place + dt * flow + self.rng.normal(0, .004 * np.sqrt(dt), self.place.shape)
        floats = look(ground(), *new.T) < WATER_LEVEL - .004
        self.place = np.where(floats[:, None], new, self.place)
        gone = self.place[:, 0] > HALF[0] - .1
        self.place[gone] = self.anywhere(self.wet[self.wet[:, 0] < -HALF[0] + .5], gone.sum())
        self.turn += dt * self.rng.normal(0, .3, len(self.turn))

    def pieces(self):
        c, s, o = np.cos(self.turn), np.sin(self.turn), 0 * self.turn
        turn = np.stack([c, -s, o, s, c, o, o, o, o + 1], 1).reshape(-1, 3, 3)
        size = np.where(self.foam[:, None], (.0016, .0012, .0006), (.013, .0055, .0007) * self.size)
        place = np.column_stack([self.place, np.full(len(turn), WATER_LEVEL + .001)])
        return pieces(turn, size, place, np.column_stack([np.where(self.foam[:, None], .75, self.color), o + 1]))


def pieces(turn, size, place, color):
    """Rows as the renderer wants them: the 3 x 4 matrix of every piece, then its colour."""
    n = len(place)
    table = np.zeros((n, 16), np.float32)
    table[:, :12] = np.concatenate([turn * np.broadcast_to(size, (n, 3))[:, None], place[:, :, None]], 2).reshape(n, 12)
    table[:, 12:] = color
    return table


def rain(camera, weather):
    """Drops in front of the camera. The rings they leave on the water are made by the shader."""
    if weather["rain"] <= .05:
        return None
    eye, ahead, side, up = look_at(camera)
    rng = np.random.default_rng(int(weather["time"] * 1000))
    lean = np.array([.3 * weather["wind"], 0, -1])  # the wind comes from the west
    lean = lean / np.linalg.norm(lean)
    cross = np.cross(lean, ahead)
    cross /= np.linalg.norm(cross)
    depth, u, v = rng.uniform((.25, -1, -1), (1.6, 1, 1), (round(1500 * weather["rain"]), 3)).T[..., None]
    far = depth * max(camera.distance, .5)
    turn = np.broadcast_to(np.stack([cross, np.cross(lean, cross), lean], 1), (len(far), 3, 3))
    return pieces(turn, [.0007, .0007, .07], eye + far * (ahead + .8 * u * side + .45 * v * up), (.85, .9, .95, .30))
