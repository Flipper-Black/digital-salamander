"""How the other eight species look. Lengths in mm, x forward, y left, z up.

Every animal is a skin on joints, like the visible salamander, but without muscles or weight: puppets.py moves
the joints. Shapes and colours follow descriptions of the species (sources in ECOSYSTEM.md); where none was found
they are drawn from general knowledge. Parts that turn as a whole are given in the frame of their own joint.
"""
import numpy as np


import anatomy
from keep import kept
from sculpt import ball, cone, curve, grains, noise, normals, rod, sculpt, skn, tube

# Neighbours in this list can melt into each other on a skin.
COLORS = {
    "blood": [(74, 8, 12), (142, 22, 22), (204, 84, 64)], "capsule": [(50, 20, 8), (128, 66, 24), (196, 128, 60)],
    "slug": [(38, 24, 24), (88, 56, 52), (150, 104, 94)], "shell": [(58, 32, 16), (134, 84, 44), (206, 160, 104)],
    "algae": [(34, 50, 14), (74, 98, 32), (128, 148, 62)],
    "gut": [(86, 70, 62), (150, 128, 112), (206, 188, 166)], "pale": [(150, 146, 120), (212, 208, 182), (248, 246, 232)],
    "tadpole": [(40, 36, 20), (98, 88, 48), (178, 160, 92)],
    "cream": [(150, 146, 128), (222, 218, 200), (252, 250, 240)], "frog": [(46, 62, 22), (92, 122, 46), (176, 196, 104)],
    "spot": [(24, 24, 12), (52, 50, 26), (92, 84, 44)], "bronze": [(84, 62, 26), (146, 114, 52), (198, 168, 92)],
    "sac": [(70, 72, 70), (112, 114, 110), (160, 160, 154)],
    "gold": [(120, 78, 18), (214, 160, 44), (255, 228, 130)], "black": [(5, 5, 6), (18, 18, 20), (96, 98, 104)],
    "sky": [(20, 86, 150), (52, 156, 222), (160, 224, 252)], "teal": [(20, 70, 66), (62, 142, 124), (150, 208, 180)],
    "clear": [(120, 116, 96), (190, 192, 180), (240, 244, 240)],
    "larva": [(52, 48, 22), (112, 104, 50), (176, 164, 94)], "bark": [(26, 22, 12), (60, 50, 26), (104, 88, 48)],
    "ivory": [(150, 138, 92), (214, 200, 146), (246, 238, 200)], "snake": [(66, 56, 32), (130, 114, 70), (186, 168, 114)],
    "zigzag": [(20, 16, 10), (44, 36, 22), (80, 66, 40)],
    "white": [(158, 162, 168), (226, 228, 230), (255, 255, 255)], "grey": [(78, 86, 98), (136, 146, 158), (192, 200, 210)],
    "slate": [(14, 16, 20), (38, 42, 50), (84, 92, 104)],
    "leg": [(70, 60, 42), (128, 112, 78), (180, 162, 122)], "beak": [(142, 88, 28), (220, 160, 62), (248, 208, 124)],
    "lore": [(96, 104, 52), (164, 168, 92), (214, 212, 150)], "tongue": [(50, 10, 14), (96, 20, 24), (160, 60, 60)],
}
ROW = {name: n for n, name in enumerate(COLORS)}


def palette():
    """One picture for all: shades from left to right, colours from top to bottom, with soft borders."""
    t, rows = np.linspace(0, 2, 128), np.linspace(-.5, len(COLORS) - .5, 12 * len(COLORS))
    table = np.array(list(COLORS.values()), float)
    shades = np.stack([[np.interp(t, range(3), row[:, k]) for k in range(3)] for row in table])  # (colours, 3, 128)
    return np.stack([np.stack([np.interp(rows, range(len(table)), shades[:, k, n]) for n in range(128)], 1) for k in range(3)], -1)


def mix(a, b, t):
    """A place between two neighbouring colours."""
    return ROW[a] + (ROW[b] - ROW[a]) * np.clip(t, 0, 1)


def soft(value, low, high):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


class Beast:
    """One animal at rest: surfaces that hold on to its joints."""

    def __init__(self, **joints):
        self.names, self.joints = list(joints), np.array(list(joints.values()), float).reshape(-1, 3)
        self.layers = {}

    def add(self, vertices, faces, color, shade=.5, hold=None, layer="creatures", uv=None):
        """hold: name of a joint, or weights for all of them. color: a name, or a place from mix() for every point."""
        vertices = np.asarray(vertices, float)
        if callable(hold):
            weights = hold(vertices)
        else:
            weights = np.zeros((len(vertices), len(self.names)))
            weights[:, self.names.index(hold) if hold else 0] = 1
        if uv is None:
            row = np.broadcast_to(ROW[color] if isinstance(color, str) else color, len(vertices))
            uv = np.stack([np.clip(np.broadcast_to(shade, len(vertices)), .01, .99), (row + .5) / len(COLORS)], 1)
        parts = self.layers.setdefault(layer, [])
        parts.append((vertices, faces, uv, weights))
        return self

    def clay(self, parts, color, shade=.5, hold=None, cell=.3, cut=(), **more):
        """Colour and shade may be functions of the points."""
        v, f = sculpt(parts, cut, cell)
        return self.add(v, f, color(v) if callable(color) else color, shade(v) if callable(shade) else shade, hold, **more)

    def line(self, points, radii, color, shade=.5, hold=None, step=1.0, sides=6, flat=1.0, across=None, **more):
        center, place = curve(points, step)
        radii = np.interp(place, np.arange(len(points)), np.broadcast_to(np.asarray(radii, float), len(points)))
        v, f, uv = tube(center, radii, radii * flat, across=across, sides=sides)
        return self.add(v, f, color, shade(uv) if callable(shade) else shade, hold, **more)

    def eye(self, place, size, out, hold=None, pupil=(.62, .3), iris="gold", light=.5, rings=15, around=22):
        """Eyes on both sides, looking outwards, with an iris and a pupil of the given half width and height."""
        for side in (1, -1):
            way = np.array(out, float) * [1, side, 1]
            way /= np.linalg.norm(way)
            flat = np.cross([0, 0, 1], way)
            flat /= np.linalg.norm(flat)
            high = np.cross(way, flat)
            t, a = np.meshgrid(np.radians(125) * np.linspace(0, 1, rings) ** .9, np.linspace(0, 2 * np.pi, around, endpoint=False), indexing="ij")
            u, w = np.sin(t) * np.cos(a), np.sin(t) * np.sin(a)
            v = np.array(place) * [1, side, 1] + size * (np.cos(t)[..., None] * way + u[..., None] * flat + w[..., None] * high)
            k = (np.arange(rings - 1)[:, None] * around + np.arange(around)).ravel()
            right = (np.arange(rings - 1)[:, None] * around + (np.arange(around) + 1) % around).ravel()
            f = np.concatenate([np.stack([k, k + around, right], 1), np.stack([right, k + around, right + around], 1)])
            r = np.hypot(u / pupil[0], w / pupil[1])
            dark = soft(-r, -1.25, -.95) + soft(t, 1.35, 1.5)
            shade = light + .3 * np.exp(-((r - 1.4) / .3) ** 2) + .12 * np.sin(23 * a) * np.sin(3 * t)
            self.add(v.reshape(-1, 3), f, (ROW[iris] + (ROW["black"] - ROW[iris]) * np.clip(dark, 0, 1)).ravel(), np.where(dark > .5, .25, shade).ravel(), hold)
        return self

    def along(self, names, at):
        """Weights that blend along a row of joints. at: x of the middle of every part, at rest."""
        order, index = np.argsort(at), [self.names.index(n) for n in names]

        def weights(points):
            place = np.interp(points[:, 0], np.array(at, float)[order], np.arange(len(at)))
            out = np.zeros((len(points), len(self.names)))
            for k, n in enumerate(order):
                out[:, index[n]] = np.clip(1 - np.abs(place - k), 0, 1)
            return out
        return weights

    def pack(self, name):
        """{layer: skin file}, with @@ in place of the number of the animal."""
        out = {}
        for layer, parts in self.layers.items():
            count = np.cumsum([0] + [len(p[0]) for p in parts])
            faces = np.concatenate([p[1] + n for p, n in zip(parts, count)])
            v, uv, weights = (np.concatenate([p[k] for p in parts]) for k in (0, 2, 3))
            out[layer] = skn(v, faces, uv, weights, [f"{name}@@_{joint}" for joint in self.names], self.joints), len(v)
        return out


def feather(b, base, way, up, long, wide, color, shade, hold, bend=.1, blunt=.75, layer="creatures"):
    """A single feather, seen from the side that up points to."""
    way, up = np.asarray(way, float) / np.linalg.norm(way), np.asarray(up, float)
    up = up - (up @ way) * way
    up /= np.linalg.norm(up)
    side = np.cross(up, way)
    t = np.array([0, .25, .55, .82, 1])
    half = wide * np.array([.4, .85, 1, blunt, .12])
    middle = np.asarray(base) + long * (np.outer(t, way) - np.outer(bend * t**2, up))
    v = np.concatenate([middle + half[:, None] * side - .16 * half[:, None] * up, middle, middle - half[:, None] * side - .16 * half[:, None] * up])
    k = np.arange(4)
    f = np.concatenate([np.stack([k + 5, k + 6, k], 1), np.stack([k + 6, k + 1, k], 1), np.stack([k + 10, k + 11, k + 5], 1), np.stack([k + 11, k + 6, k + 5], 1)])
    light = shade + np.concatenate([.10 + .06 * t, -.14 + 0 * t, .03 + .1 * t])
    return b.add(v, f, color, light, hold, layer)


def spread_out(v, gap, seed=0):
    """Numbers of points that are at least gap apart."""
    near, out = {}, []
    for n in np.random.default_rng(seed).permutation(len(v)):
        cell = tuple((v[n] // gap).astype(int))
        around = [m for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) for m in near.get((cell[0] + i, cell[1] + j, cell[2] + k), ())]
        if not around or ((v[around] - v[n]) ** 2).sum(1).min() > gap**2:
            near.setdefault(cell, []).append(n)
            out.append(n)
    return np.array(out)


def plates(v, seeds, width):
    """(number of the nearest seed, 1 in the groove between two plates). Horn plates on a head."""
    far = np.sort(np.linalg.norm(v[:, None] - np.array(seeds, float), axis=2), axis=1)
    return soft(-(far[:, 1] - far[:, 0]), -width, -.25 * width)


# ---------------------------------------------------------------- midge larva, Chironomus

MIDGE = 13  # head and twelve segments


def midge():
    step = 1.12
    at = [0] + [-.05 - step * n for n in range(MIDGE - 1)]
    b = Beast(**{f"j{n}": (x, 0, 0) for n, x in enumerate(at)}, tube=(0, 0, 0))
    middles = [.45] + [x - step / 2 for x in at[1:]]
    chain = b.along(b.names[:-1], middles)
    # Its home: a tube of mud and spit that sticks out of the ground.
    b.clay([cone((0, 0, -4), (0, 0, 1.7), 1.5, 1.12, .3), ball((.5, .3, -.1), (1.9, 1.7, .5), .5)], "bark",
           lambda v: .50 + .35 * noise(v, .35, 5) + .06 * v[:, 2], "tube", .15, cut=[cone((0, 0, -.6), (0, 0, 3), .74, .80, .08)])
    radius = [.60, .68, .72, .62, .60, .60, .60, .59, .58, .56, .52, .42]
    rings = [cone((x - .16, 0, 0), (x - step + .16, 0, 0), r, .97 * r, .16) for x, r in zip(at[1:], radius)]

    def flesh(v):  # the gut shines through the red blood
        gut = np.exp(-((v[:, 1] / .17) ** 2)) * (v[:, 2] > .15) * (.6 + .4 * np.sin(v[:, 0] * 5))
        return .55 + .12 * noise(v, .5, 1) - .4 * gut + .1 * v[:, 2]
    b.clay(rings, "blood", flesh, chain, .125)
    b.clay([ball((.38, 0, 0), (.62, .43, .40), .1), cone((.8, 0, -.08), (1.05, 0, -.14), .26, .2, .1)], "capsule", lambda v: .6 - .25 * v[:, 0], "j0", .07)
    for side in (1, -1):
        for x, z in ((.62, .12), (.5, .02)):  # two eye spots on each side
            b.clay([ball((x, .36 * side, z), .085)], "black", .2, "j0", .04)
        b.line([(.95, .16 * side, .1), (1.2, .22 * side, .16), (1.42, .24 * side, .14)], [.045, .035, .012], "capsule", .6, "j0", .1, 4)  # antennae
        b.line([(1.0, .14 * side, -.2), (1.2, .1 * side, -.26), (1.22, .02 * side, -.27)], [.07, .05, .01], "capsule", .1, "j0", .08, 4)  # jaws
        # Two pairs of stumpy legs with a crown of hooks: one behind the head, one at the tail.
        for joint, foot, way in (("j1", (-1.05, .3 * side, -.42), np.array([.5, .22 * side, -.85])), ("j12", (at[12] - .85, .24 * side, -.12), np.array([-.75, .25 * side, -.62]))):
            foot = np.array(foot)
            b.clay([cone(foot, foot + .62 * way, .2, .13, .1)], "blood", .6, joint, .07)
            for a in np.arange(7) * .9:
                out = np.array([np.cos(a), np.sin(a), 0]) * .1
                b.line([foot + .7 * way + .5 * out, foot + .85 * way + out, foot + .84 * way + 1.8 * out], [.022, .016, .004], "capsule", .15, joint, .1, 3)
        for x in (-.35, -.8):  # tubules, thin-walled tubes on the 11th segment
            line = [(at[11] + x, .4 * side, -.3), (at[11] + x + .15, .75 * side, -.9), (at[11] + x - .35, .8 * side, -1.5), (at[11] + x - 1.0, .7 * side, -1.75)]
            b.line(line, [.12, .11, .1, .05], "blood", .8, "j11", .16, 6)
        for y in (.12, .3):
            b.line([(at[12] - .95, y * side, .12), (at[12] - 1.35, 1.6 * y * side, .1), (at[12] - 1.6, 1.8 * y * side, -.05)], [.1, .1, .03], "blood", .85, "j12", .12, 6)
        for n in range(6):  # tufts of bristles
            a = -.5 + .2 * n
            b.line([(at[12] - .8, .17 * side, .3), (at[12] - 1.5, (.17 + .3 * a) * side, .75 + .1 * n)], [.018, .004], "bark", .4, "j12", .3, 3)
    return b


# ---------------------------------------------------------------- ramshorn snail, Planorbarius

def snail():
    b = Beast(shell=(0, 0, 0), left=(12.6, 1.9, 4.4), right=(12.6, -1.9, 4.4), head=(8, 0, 2))
    turns = np.linspace(0, 3.2 * 2 * np.pi, 230)
    t = turns / turns[-1]
    radius, wide = .35 + 8.4 * t**1.5, .6 + 3.6 * t**1.45
    line = np.stack([-radius * np.cos(turns), .10 * turns - .6 * t**6, -radius * np.sin(turns)], 1) + [-1, -1.6, 13.2]
    growth = 1 + .012 * np.sin(turns * 9) + .02 * np.exp(-(((t - .8) / .006) ** 2)) + .09 * np.exp(-(((t - 1) / .008) ** 2))
    v, f, uv = tube(line, wide * growth, .92 * wide * growth, sides=26)
    stripes = .07 * np.sin(uv[:, 0] ** 1.6 * 420) + .12 * noise(np.stack([uv[:, 0] * 60, 0 * t[0] + uv[:, 1] * 2, 0 * uv[:, 1]], 1), 1, 3)
    green = soft(noise(v, 3.2, 8) + .35 * noise(v, .9, 9) + .04 * (v[:, 2] - 12), .12, .5) * (uv[:, 0] < .93)
    b.add(v, f, mix("shell", "algae", green), .52 + stripes - .25 * (uv[:, 0] > .985), "shell")
    v, f, _ = tube(line[-4:] + [[0, 0, 0], [.1, 0, 0], [.2, 0, 0], [.35, 0, 0]], wide[-4:] * .86, wide[-4:] * .8, sides=20)
    b.add(v, f, "slug", .2, "shell")  # the dark opening

    def body(v):
        return .42 + .3 * noise(v, .7, 2) + .02 * v[:, 2] + .25 * (grains(v, .9, 3) < .3)
    foot = [ball((1.5, 0, 1.7), (12, 3.9, 1.8), .8), cone((9, 0, 2.6), (13.2, 0, 3.4), 2.5, 2.0, 1.4), cone((1.5, 0, 2.6), (-4.2, -.2, 5.2), 2.7, 3.1, 1.6),
            ball((14.2, 1.1, 2.3), (1.7, 1.5, 1.0), 1.0), ball((14.2, -1.1, 2.3), (1.7, 1.5, 1.0), 1.0)]
    b.clay(foot, "slug", body, lambda p: b.along(("shell", "head"), (2, 11))(p), .3, cut=[ball((15.3, 0, 1.3), (.9, .8, .5), .3)])
    for side, name in ((1, "left"), (-1, "right")):
        root = np.array([12.6, 1.9 * side, 4.4])
        b.line([root - [.5, 0, .6], root + [2.4, 2.0 * side, 1.7], root + [5.2, 3.7 * side, 2.0], root + [8.6, 5.2 * side, 1.4]], [.75, .42, .28, .1], "slug", .62, name, .5, 8)
        b.clay([ball((13.2, 1.55 * side, 4.35), .42)], "black", .15, "head", .14)
        b.clay([ball((13.3, 1.65 * side, 4.5), .16)], "black", .9, "head", .07)
    return b


# ---------------------------------------------------------------- tadpole of the water frog

TAIL = 9


def tadpole():
    step = 29 / TAIL
    b = Beast(body=(0, 0, 0), **{f"t{n}": (-7.2 - step * n, 0, 0) for n in range(TAIL)})
    chain = b.along(b.names, [2, *(-7.2 - step * (n + .5) for n in range(TAIL))])

    def skin(v):
        low = soft(-v[:, 2], .6, 3.4)
        return ROW["tadpole"] + (ROW["pale"] - ROW["tadpole"]) * .5 * low - .5 * soft(low, .55, .95) * (np.hypot((v[:, 0] - .5) / 6, v[:, 1] / 4.2) < 1)

    def tone(v):
        r, a = np.hypot(v[:, 0] - .5, v[:, 1] * 1.25), np.arctan2(v[:, 1] * 1.25, v[:, 0] - .5)
        coil = .55 + .35 * np.sin(2 * np.pi * r / 1.35 - a)  # the long coiled gut shows through the belly
        back = .5 + .16 * noise(v, 1.6, 2) - .34 * soft(-grains(v, 2.1, 5), -.42, -.25) + .3 * soft(-grains(v, 1.3, 6), -.22, -.12)
        return np.where(v[:, 2] < -2.2, coil, back)
    trunk = [ball((.5, 0, 0), (8.3, 5.5, 4.7), 1), ball((5.6, 0, .1), (4.8, 4.4, 3.5), 2), cone((-5, 0, .4), (-10, 0, .4), 3, 2.3, 2, (1, .8, 1)),
             ball((10, 0, -1.5), (1.2, 2.1, 1.1), .7), cone((-1, 4.6, .6), (-4.2, 5.6, 1.5), .75, .55, .6)]  # the last one is the breathing hole, on the left only
    b.clay(trunk, skin, tone, chain, .36, cut=[ball((11.2, 0, -1.7), (.7, 1.2, .5), .3), ball((-4.9, 5.9, 1.7), .5, .2)])
    for z in (-1.35, -2.05):  # the horny beak
        b.line([(10.9, -1.1, z), (11.3, 0, z + (.2 if z > -1.7 else -.2)), (10.9, 1.1, z)], [.06, .16, .06], "black", .3, "body", .3, 5)
    for a in np.linspace(.3, 2 * np.pi - .3, 22):  # little warts around the mouth
        b.clay([ball((10.7, 1.95 * np.sin(a), -1.7 - 1.15 * np.cos(a)), .21)], "pale", .5, "body", .13)
    for side in (1, -1):
        b.clay([ball((9.4, 1.15 * side, 1.95), .2)], "black", .2, "body", .1)
        root = np.array([-6.2, 2.2 * side, -1.6])  # the hind legs begin to grow
        b.line([root, root + [-2.2, 1.7 * side, -.7], root + [-4.6, .7 * side, -1.0], root + [-6.6, 1.5 * side, -1.2]], [.85, .7, .5, .35], "tadpole", .7, "t0", .4, 7)
        for y in (-.7, 0, .7):
            b.line([root + [-6.4, 1.5 * side, -1.2], root + [-8.1, 1.5 * side + y, -1.3]], [.22, .1], "tadpole", .75, "t0", .5, 5)
    b.eye((6.6, 3.25, 2.55), 1.15, (.25, 1, .55), "body", (.5, .5), light=.55, rings=11, around=16)
    x = np.linspace(-6, -36.2, 40)
    muscle = np.interp(x, [-36.2, -30, -18, -6], [.18, .7, 1.6, 2.6])
    v, f, uv = tube(np.stack([x, 0 * x, .3 + 0 * x], 1), .62 * muscle, muscle, across=[0, 1, 0], sides=16)
    chevron = np.sin((v[:, 0] - 1.1 * np.abs(v[:, 2])) * 2 * np.pi / 1.5)  # muscle blocks
    b.add(v, f, "tadpole", .5 + .13 * chevron - .3 * soft(-grains(v, 2.4, 7), -.4, -.25), chain)
    # Clear fins above and below, with blood vessels and spots.
    for up in (1, -1):
        edge = np.interp(x, [-36.2, -33, -26, -16, -9, -6], [.3, 2.3, 4.6, 5.2, 3.6, 1.4])
        edge = np.convolve(np.pad(edge, 3, "edge"), np.ones(7) / 7, "valid") * (1 if up > 0 else .86)
        rows = np.linspace(0, 1, 7)
        for face in (1, -1):
            v = np.stack([np.repeat(x, 7), np.tile(face * .22 * (1 - rows), len(x)), .3 + up * (np.repeat(.8 * muscle, 7) + np.repeat(np.maximum(edge - .8 * muscle, .02), 7) * np.tile(rows, len(x)))], 1)
            k = (np.arange(len(x) - 1)[:, None] * 7 + np.arange(6)).ravel()
            f = np.concatenate([np.stack([k, k + 1, k + 7], 1), np.stack([k + 1, k + 8, k + 7], 1)])
            f = f[:, ::-1] if up * face > 0 else f
            vessel = np.exp(-((np.sin((v[:, 0] + 1.6 * np.abs(v[:, 2])) * 2 * np.pi / 2.4 + noise(v, 2, 3)) / .25) ** 2))
            b.add(v, f, mix("clear", "larva", .0 + 0 * vessel), .62 - .25 * vessel - .6 * soft(-grains(v * [1, 0, 1], 2.0, 9), -.33, -.2), chain, "glass")
    return b


# ---------------------------------------------------------------- damselfly, Ischnura graellsii (male)

def damselfly():
    b = Beast(thorax=(0, 0, 0), head=(6.6, 0, .5), abdomen=(-1.2, 0, -.2), tail=(-11.5, 0, -.5), wing0=(3.0, .55, 1.75), wing1=(1.5, .5, 1.6),
              wing2=(3.0, -.55, 1.75), wing3=(1.5, -.5, 1.6), leg0=(4.6, .7, -1.2), leg1=(3.5, .75, -1.35), leg2=(2.4, .7, -1.3),
              leg3=(4.6, -.7, -1.2), leg4=(3.5, -.75, -1.35), leg5=(2.4, -.7, -1.3))

    def coat(v):  # black above and at the shoulder, blue stripes and sides
        a = np.degrees(np.arctan2(np.abs(v[:, 1]), v[:, 2] - .1))
        blue = soft(a, 20, 24) * soft(-a, -36, -32) + soft(a, 62, 68) - .9 * soft(a, 92, 95) * soft(-a, -102, -99)
        return mix("sky", "black", 1) + (ROW["sky"] - ROW["black"]) * np.clip(blue, 0, 1)
    b.clay([ball((2.6, 0, .25), (2.9, 1.35, 1.75), .4), ball((3.9, 0, -.4), (1.6, 1.2, 1.35), .5), cone((5.2, 0, .3), (6.1, 0, .4), .72, .5, .4)],
           coat, lambda v: .45 + .2 * noise(v, .5, 1), "thorax", .13)
    b.clay([ball((7.1, 0, .5), (.72, 1.55, .78), .2), ball((7.65, 0, .1), (.45, .8, .5), .2)],
           lambda v: mix("sky", "black", soft(v[:, 2], .25, .4) + soft(-v[:, 0], -7.0, -6.8)), .5, "head", .1)
    for side in (1, -1):  # compound eyes, dark above
        v, f = sculpt([ball((7.15, 1.78 * side, .5), (.92, .82, 1.0))], cell=.1)
        facets = .1 * np.sign(np.sin(v[:, 0] * 28) * np.sin(v[:, 2] * 28))
        b.add(v, f, mix("sky", "teal", .4 * soft(-v[:, 2], -.6, .2)), .5 + facets - .5 * soft(v[:, 2], .6, 1.0), "head")
        b.line([(7.7, .45 * side, .75), (8.2, .75 * side, 1.1), (8.9, 1.2 * side, 1.35)], [.09, .06, .015], "black", .2, "head", .3, 5)
        b.clay([ball((7.45, .28 * side, 1.18), .1)], "clear", .9, "head", .06)
    b.clay([ball((7.6, 0, 1.12), .11)], "clear", .9, "head", .06)
    # Ten segments: long and thin, black above. The 8th and part of the 9th are blue.
    ends = np.array([.6, -.6, -2.6, -5.8, -9.1, -12.4, -15.4, -17.6, -19.1, -20.2, -21.0])
    thick = [.72, .74, .5, .44, .44, .46, .52, .6, .62, .58]

    def bands(v):
        n = np.clip(np.searchsorted(-ends, -v[:, 0]) - 1, 0, 9)
        blue = np.isin(n, (7,)) | (n == 8) & (v[:, 0] > -19.6) | (n < 2) & (v[:, 2] < .25)
        side = .5 * soft(-v[:, 2], .3, .6)
        return ROW["black"] + (ROW["sky"] - ROW["black"]) * np.where(blue, 1, 0) + (ROW["teal"] - ROW["black"]) * np.where(blue, 0, side)
    rings = [cone((a - .12, 0, -.2 - .012 * abs(a)), (c + .12, 0, -.2 - .012 * abs(c)), r, r, .1) for a, c, r in zip(ends, ends[1:], thick)]
    tail = [cone((-20.9, .22 * s, -.35), (-21.7, .3 * s, -.3), .13, .06, .1) for s in (1, -1)] + [cone((-20.3, 0, .1), (-20.6, 0, .35), .2, .14, .15)]
    b.clay(rings + tail, bands, lambda v: .45 + .15 * noise(v, .6, 4) - .25 * np.exp(-((np.abs(v[:, 0][:, None] - ends).min(1) / .12) ** 2)), b.along(("abdomen", "tail"), (-6, -16)), .13)
    for n, (x, side) in enumerate([(4.6, 1), (3.5, 1), (2.4, 1), (4.6, -1), (3.5, -1), (2.4, -1)]):
        root, reach = np.array([x, .72 * side, -1.25]), (x - 3.2) * .9
        line = [root, root + [.5 * reach, 1.9 * side, -.5], root + [reach, 2.4 * side, -3.0], root + [1.25 * reach, 2.9 * side, -4.1]]
        b.line(line, [.17, .13, .09, .04], "black", .3, f"leg{n}", .35, 5)
        for t in np.linspace(.2, .95, 7):  # two rows of long spines: legs like a basket to catch flies
            p = np.array(line[1]) * (1 - t) + np.array(line[2]) * t
            for out in (-.7, .7):
                b.line([p, p + [out, .25 * side, -.35]], [.03, .006], "black", .3, f"leg{n}", .5, 3)
    for n in range(4):  # wings on thin stalks: a clear skin on a net of veins
        side, x = (1, -1)[n // 2], 3.0 if n % 2 == 0 else 1.5
        long = 15.6 if n % 2 == 0 else 14.6
        base, name = np.array([x, .55 * side, 1.75]), f"wing{n}"
        t = np.linspace(0, 1, 26)
        front = .28 + .35 * np.sin(np.pi * t**.8)
        back = -.25 - 2.75 * soft(t, .1, .62) * np.sqrt(np.clip(1 - ((t - .6) / .4).clip(0) ** 2.4, 0, 1))
        front, back = front * np.sqrt(np.clip(1 - ((t - .9) / .1).clip(0) ** 2, .02, 1)), back

        def at(s, u):  # s along the wing, u from the back edge (0) to the front edge (1)
            f_, b_ = np.interp(s, t, front), np.interp(s, t, back)
            return base + np.stack([b_ + (f_ - b_) * u, side * long * np.asarray(s), .06 * np.sin(np.pi * np.asarray(s)) + .05 * np.cos(u * 14)], -1)
        s, u = np.meshgrid(t, np.linspace(0, 1, 7), indexing="ij")
        v = at(s.ravel(), u.ravel())
        k = (np.arange(25)[:, None] * 7 + np.arange(6)).ravel()
        f = np.concatenate([np.stack([k, k + 1, k + 7], 1), np.stack([k + 1, k + 8, k + 7], 1)])
        b.add(v, f, "clear", .85, name, "glass").add(v, f[:, ::-1], "clear", .85, name, "glass")
        for u0, u1, start, end in ((1, 1, 0, 1), (.9, .93, 0, .98), (.62, .8, .02, .97), (.45, .55, .08, .95), (.3, .3, .12, .9), (.12, .1, .2, .8), (0, 0, 0, 1)):
            s = np.linspace(start, end, 14)
            b.line(at(s, u0 + (u1 - u0) * s), .035 if u0 < 1 else .055, "black", .25, name, .9, 3)
        for s in np.linspace(.16, .97, 23):
            low, high = np.random.default_rng(int(s * 1e4) + n).choice([0, .12, .3, .5], 1)[0], .92
            b.line(at(np.full(2, s), np.array([low, high])), .02, "black", .4, name, 3, 3)
        for s0, s1, color, light in ((.86, .885, "black", .1), (.885, .91, "clear", .95)):  # wing spot in two colours
            for way in (1, -1):
                q = at(np.array([s0, s1, s1, s0]), np.array([.9, .9, 1, 1])) + [0, 0, .05 * way]
                b.add(q, np.array([[0, 1, 2], [0, 2, 3]])[:, ::way * side], color, light, name)
    return b


# ---------------------------------------------------------------- dragonfly larva, Anax imperator

LARVA_LEGS = [(11.6, 1), (8.4, -1), (5.0, 1), (11.6, -1), (8.4, 1), (5.0, -1)]  # x of the hip, side
LARVA_LEG = 7.0, 7.4, 4.2  # lengths of thigh, shin and foot


def dragonfly():
    legs = {f"{part}{n}": (0, 0, 0) for n in range(6) for part in ("thigh", "shin", "foot")}
    b = Beast(body=(0, 0, 0), head=(14.2, 0, .3), a0=(1, 0, 0), a1=(-7, 0, 0), a2=(-15, 0, 0), a3=(-22, 0, 0), spikes=(-28.6, 0, 0), chin=(0, 0, 0), mask=(0, 0, 0),
              **legs)

    def camouflage(v):
        line = np.exp(-((v[:, 1] / .55) ** 2)) * (v[:, 2] > 0)  # pale line along the back
        blotch = soft(noise(v, 2.6, 2) + .5 * noise(v, .9, 3), .05, .45)
        return np.clip(ROW["larva"] + blotch * (1 - line), ROW["larva"], ROW["bark"])

    def tone(v):
        return .55 + .2 * noise(v, 1.0, 5) + .3 * np.exp(-((v[:, 1] / .5) ** 2)) * (v[:, 2] > 0) - .02 * v[:, 2] + .15 * (v[:, 2] < -1.2)
    b.clay([ball((9.5, 0, .2), (3.6, 3.7, 3.0), 1), ball((5.4, 0, .4), (4.6, 4.2, 3.3), 1), cone((12.6, 0, .4), (13.6, 0, .4), 2.6, 1.9, .6)], camouflage, tone, "body", .3)
    # Ten segments, broadest at the sixth, with thorns on the sides of the 7th to 9th.
    ends = np.linspace(2.2, -28.4, 11)
    half = [3.7, 4.1, 4.6, 5.1, 5.5, 5.7, 5.5, 4.8, 3.9, 2.9]
    rings = [cone((a - .5, 0, 0), (c + .3, 0, 0), .985 * h, h, .25, (1, 1, .62)) for a, c, h in zip(ends, ends[1:], half)]
    thorns = [cone((ends[n + 1] + 1.0, .93 * half[n] * s, -.4), (ends[n + 1] - 1.0, 1.1 * half[n] * s, -.5), .5, .1, .3) for n in (6, 7, 8) for s in (1, -1)]

    def back(v):
        n = np.clip(np.searchsorted(-ends, -v[:, 0]) - 1, 0, 9)
        middle = (ends[n] + ends[n + 1]) / 2
        scar = np.exp(-(((v[:, 0] - middle) / .5) ** 2 + ((np.abs(v[:, 1]) - .42 * np.array(half)[n]) / .4) ** 2)) * (v[:, 2] > 0)
        groove = np.exp(-((np.abs(v[:, 0][:, None] - ends).min(1) / .2) ** 2))
        return tone(v) - .45 * scar - .35 * groove
    b.clay(rings + thorns, camouflage, back, b.along(("a0", "a1", "a2", "a3"), (-3, -11, -19, -25)), .33)
    for y, z, long in ((0, .5, 4.6), (1.0, -.35, 4.9), (-1.0, -.35, 4.9), (1.1, .4, 2.4), (-1.1, .4, 2.4)):  # five spikes close the gut, where the gills are
        b.clay([cone((-28.0, .8 * y, z), (-28.4 - long, 1.5 * y, .6 * z), .75, .14, .2, (1, .8, .8))], "larva", lambda v: .5 + .03 * (v[:, 0] + 30), "spikes", .18)
    for side in (1, -1):  # four wing cases with the veins of the wings to come
        for x, y, long, high in ((7.6, 2.6, 11.5, 2.9), (6.0, 1.3, 12.5, 3.3)):
            line = [(x, y * side, high), (x - .4 * long, (y + .9) * side, high + .1), (x - .8 * long, (y + 1.0) * side, high - .3), (x - long, (y + .7) * side, high - .6)]
            b.line(line, [.9, 1.7, 1.5, .3], "larva", lambda uv: .45 + .22 * np.sign(np.sin(uv[:, 1] * 38)), "body", .8, 14, .3, across=[0, 1, 0])
    b.clay([ball((17.0, 0, .3), (3.0, 4.3, 2.3), .8), ball((19.2, 0, -.2), (1.4, 2.3, 1.5), .8)], camouflage, tone, "head", .25)
    for side in (1, -1):
        v, f = sculpt([ball((18.0, 3.3 * side, .7), (2.3, 1.9, 1.9))], cell=.2)
        b.add(v, f, mix("larva", "bark", .75 + .3 * np.sin(v[:, 0] * 2.2 + v[:, 2])), .5 + .12 * np.sign(np.sin(v[:, 0] * 15) * np.sin(v[:, 2] * 15)), "head")
        line = [(20.2, 1.3 * side, .9), (21.6, 2.0 * side, 1.6), (23.4, 2.9 * side, 2.0), (25.4, 3.6 * side, 1.9)]
        b.line(line, [.26, .2, .13, .03], "larva", lambda uv: .5 + .25 * np.sign(np.sin(uv[:, 0] * 44)), "head", .35, 6)
    # The mask: a folding arm with two hooks under the head, given in its own frame.
    b.clay([cone((0, 0, 0), (8, 0, 0), 1.2, 1.5, .4, (1, 1, .5))], "larva", tone, "chin", .28)
    b.clay([cone((0, 0, 0), (7.4, 0, 0), 1.2, 2.3, .4, (1, 1, .38))] + [cone((7.4, 1.6 * s, 0), (9.3, 1.9 * s, .3), .8, .55, .3) for s in (1, -1)], "larva", tone, "mask", .26)
    for s in (1, -1):
        b.line([(9.2, 1.9 * s, .3), (10.9, 1.7 * s, .7), (11.5, .7 * s, .8)], [.4, .28, .05], "bark", .3, "mask", .3, 6)
    for n in range(6):  # legs with bands, bristles and two claws, each part in its own frame
        a, c, d = LARVA_LEG
        band = lambda uv: .55 - .35 * soft(np.sin(uv[:, 0] * 14 + 1), .3, .7)
        b.line([(0, 0, 0), (.4 * a, 0, 0), (a, 0, 0)], [.7, .72, .5], "larva", band, f"thigh{n}", .6, 8)
        b.line([(0, 0, 0), (.5 * c, 0, 0), (c, 0, 0)], [.5, .38, .32], "larva", band, f"shin{n}", .6, 7)
        b.line([(0, 0, 0), (d, 0, 0)], [.32, .24], "larva", .4, f"foot{n}", .8, 6)
        for s in (1, -1):
            b.line([(d - .1, .1 * s, 0), (d + .7, .3 * s, -.1), (d + 1.0, .3 * s, -.5)], [.12, .09, .02], "bark", .2, f"foot{n}", .3, 4)
        for x in np.linspace(.8, c - .4, 9):
            for s in (1, -1):
                b.line([(x, .3 * s, 0), (x + .5, 1.1 * s, 0)], [.04, .008], "larva", .8, f"shin{n}", .8, 3)
    return b


# ---------------------------------------------------------------- Iberian water frog, Pelophylax perezi

FROG_LEG, FROG_ARM = (30.0, 31.0, 16.0, 10.0), (13.0, 13.5)  # thigh, shin, ankle, sole; upper arm, forearm


def frog():
    legs = {f"{part}{n}": (0, 0, 0) for n in (0, 1) for part in ("thigh", "shin", "ankle", "foot", "arm", "wrist", "hand")}
    b = Beast(body=(0, 0, 0), throat=(18, 0, -4), **legs)
    folds = []
    for side in (1, -1):  # the two ridges along the back
        folds += rod([(17, 10.0 * side, 6.6), (6, 10.0 * side, 7.3), (-8, 7.8 * side, 7.9), (-22, 4.9 * side, 4.7)], [.8, .9, .8, .55], 1.8)
    trunk = [ball((-13, 0, .2), (17, 11.0, 7.8), 5), ball((2, 0, 0), (17, 13.4, 8.4), 6), ball((17, 0, 1.4), (13.5, 11.6, 6.0), 5), cone((24, 0, 1.0), (30.5, 0, .4), 6.2, 3.0, 4, (1, 1, .8)),
             cone((-22, 0, .6), (-29, 0, -.6), 5.4, 2.4, 4)] + folds + [ball((19.5, 7.0 * s, 6.6), (5.0, 4.2, 3.7), 2.2) for s in (1, -1)]
    mouth = [cone((32.5, 0, -.6), (12, 11.8 * s, -1.0), .34, .4, .3) for s in (1, -1)]
    nose = [ball((29.7, 2.3 * s, 3.4), .5, .3) for s in (1, -1)]
    warts = [ball((x, y, z), .55 + .3 * np.sin(9 * x), 1.0) for x, y, z in np.random.default_rng(1).uniform([-24, -6, 7.2], [10, 6, 9.0], (46, 3))]

    def skin(v):
        x, y, z = v.T
        low = soft(-z + .8 * noise(v, 4, 2), .8, 3.6)
        spots = soft(-grains(v * [1, 1, .6] + [0, 0, 3], 8.5, 12) + .1 * noise(v, 1.5, 3), -.34, -.26)
        fold = np.exp(-(((np.abs(y) - np.interp(x, [-22, -8, 6, 17], [5.2, 8.2, 10.6, 10.4])) / 1.0) ** 2)) * (z > 4) * (x < 18) * (x > -24)
        mask = soft(-np.abs(z - 2.4 - .1 * (x - 14)), -1.7, -1.0) * (np.abs(y) > 5) * (x > 11)  # dark band through eye and ear
        row = np.where(low > 0, ROW["frog"] - low, ROW["frog"] + np.maximum(.95 * spots, .8 * mask))
        return np.where(fold > .3, ROW["spot"] + (ROW["bronze"] - ROW["spot"]) * soft(fold, .3, .6), np.where((np.abs(y) < .75 + .2 * np.sin(x)) & (z > 5), ROW["frog"], row))

    def tone(v):
        stripe = soft(-np.abs(v[:, 1]), -1.2, -.6) * (v[:, 2] > 5)
        marbled = -.35 * soft(noise(v, 3, 8), .1, .5) * (v[:, 2] < -3)
        return .48 + .14 * noise(v, 2.2, 5) + .10 * noise(v, .8, 6) + .42 * stripe + marbled

    def hold(v):  # the throat pumps air
        out = np.zeros((len(v), len(b.names)))
        out[:, 1] = soft(-v[:, 2], .5, 5) * soft(v[:, 0], 8, 16) * soft(-v[:, 0], -29, -24)
        out[:, 0] = 1 - out[:, 1]
        return out
    b.clay(trunk + warts, skin, tone, hold, .62, cut=mouth + nose)
    b.eye((20.4, 8.0, 8.0), 3.55, (.32, 1, .42), "body", (.66, .3), light=.5, rings=20, around=30)
    for side in (1, -1):
        b.clay([ball((20.0, 7.6 * side, 9.6), (4.0, 3.3, 2.5), 1)], "frog", lambda v: .42 + .1 * noise(v, 1, 3), "body", .5,
               cut=[ball((20.8, 9.2 * side, 8.0), (3.9, 4.0, 3.2), .3)])  # lid
        v, f = sculpt([ball((12.4, 11.3 * side, 3.2), (2.7, .7, 2.7), .4)], cell=.3)
        r = np.hypot(v[:, 0] - 12.4, v[:, 2] - 3.2)
        b.add(v, f, "bronze", .5 - .35 * np.exp(-(((r - 2.3) / .3) ** 2)) + .25 * np.exp(-((r / .7) ** 2)), "body")  # ear drum
        b.clay([ball((14.5, 11.0 * side, -2.6), (3.0, 1.5, 1.7), .5)], "sac", lambda v: .5 + .3 * np.sin(v[:, 0] * 5), "body", .4)  # folded vocal sac

    def limb(points, radii, name, bars=3.0, below=True, cell=.55, extra=()):
        parts = rod(points, radii, 1.0) + list(extra)
        long = points[-1][0]

        def color(v):
            bar = soft(np.sin(v[:, 0] / long * bars * 2 * np.pi + .6 * noise(v, 3, 4)), .25, .6) * (v[:, 2] > -1)
            low = soft(-v[:, 2], .25 * max(radii), .8 * max(radii)) if below else 0
            return np.where(low > 0, ROW["frog"] - low, ROW["frog"] + .95 * bar)
        b.clay(parts, color, lambda v: .46 + .14 * noise(v, 2, 5) + .08 * noise(v, .7, 6), name, cell)
    for n, side in ((0, 1), (1, -1)):
        a, c, d, e = FROG_LEG
        limb([(0, 0, 0), (.35 * a, 0, 0), (a, 0, 0)], [6.2, 6.4, 3.5], f"thigh{n}", 2.6, extra=[ball((.35 * a, 0, -.6), (11, 6.8, 5.6), 2)])
        limb([(0, 0, 0), (.35 * c, 0, 0), (c, 0, 0)], [3.7, 4.8, 2.4], f"shin{n}", 2.6, extra=[ball((.33 * c, 0, 0), (10, 5.0, 4.4), 2)])
        limb([(0, 0, 0), (d, 0, 0)], [2.5, 1.9], f"ankle{n}", 1.6)
        toes = [(-10.5, 11), (-7.5, 17), (-2.5, 22), (3.0, 28), (7.5, 21)]  # sideways and forward: the fourth is the longest
        tips = [np.array([e + x, y * side * -1, -.2]) for y, x in toes]
        parts = [cone((0, 0, 0), (e, 0, 0), 1.9, 2.1, .6, (1, 1, .7)), cone((1.5, 2.2 * side, -.6), (3.4, 3.6 * side, -.7), .8, .6, .5)]
        for tip in tips:
            root = np.array([e - 1, tip[1] * .18, 0])
            parts += rod([root, root + .5 * (tip - root) + [0, 0, .5], tip], [1.05, .85, .6], .4) + [ball(tip, .8, .3)]
            parts += [ball(root + t * (tip - root) - [0, 0, .5], .75, .3) for t in (.35, .65)]
        b.clay(parts, "frog", lambda v: .42 + .16 * noise(v, 1.4, 3), f"foot{n}", .42)
        fan = [np.array([e - 2, 0, 0])]  # webs with curved edges between the toes
        for one, two in zip(tips, tips[1:]):
            fan += [np.array([e, 0, 0]) + .93 * (one - [e, 0, 0]), np.array([e, 0, 0]) + .62 * ((one + two) / 2 - [e, 0, 0])]
        fan += [np.array([e, 0, 0]) + .93 * (tips[-1] - [e, 0, 0])]
        k = np.arange(1, len(fan) - 1)
        f = np.stack([0 * k, k, k + 1], 1)
        for z, way in ((.12, 1), (-.12, -1)):
            b.add(np.array(fan) + [0, 0, z], f[:, ::way * (-1 if side > 0 else 1)], "frog", np.append(.3, .55 + .2 * (np.arange(len(fan) - 1) % 2)), f"foot{n}")
        limb([(0, 0, 0), (FROG_ARM[0], 0, 0)], [3.5, 2.5], f"arm{n}", 1.5, cell=.5)
        limb([(0, 0, 0), (.4 * FROG_ARM[1], 0, 0), (FROG_ARM[1], 0, 0)], [2.5, 2.9, 1.6], f"wrist{n}", 1.7, cell=.5)
        parts = [ball((1.8, 0, 0), (2.8, 2.6, 1.3), .5)]
        for y, x in ((-6.5, 5.0), (-2.4, 8.6), (2.2, 9.4), (5.6, 6.4)):
            tip = np.array([x, y * side, -.3])
            parts += rod([(2, .3 * y * side, 0), .55 * tip + [.8, 0, .5], tip], [.95, .8, .6], .4) + [ball(tip, .8, .3), ball(.6 * tip - [0, 0, .4], .8, .3)]
        b.clay(parts, "frog", lambda v: .46 + .16 * noise(v, 1.2, 3), f"hand{n}", .38)
    return b


# ---------------------------------------------------------------- viperine snake, Natrix maura

SNAKE, SNAKE_LENGTH = 34, 575.0  # joints of the body, mm without the head


def snake_radius(x):
    """Half width at a place behind the head (mm)."""
    return np.interp(x, [-5, 14, 60, 200, 330, 440, 470, 560, 575], [5.6, 5.5, 7.4, 9.6, 9.0, 6.6, 5.4, 1.7, .5])


def snake():
    step = SNAKE_LENGTH / SNAKE
    b = Beast(head=(0, 0, 0), jaw=(1, 0, -1.6), tongue=(20, 0, -1.4), **{f"b{n}": (-step * n, 0, 0) for n in range(SNAKE)})
    chain = b.along(b.names[3:], [-step * (n + .5) for n in range(SNAKE)])
    x = np.linspace(0, SNAKE_LENGTH, 210)
    r = snake_radius(x)
    v, f, uv = tube(np.stack([-x, 0 * x, 0 * x], 1), r, .9 * r, across=[0, 1, 0], sides=26)
    v[:, 2] = np.maximum(v[:, 2], -.72 * np.append(np.repeat(r, 27), [r[0], r[-1]]))  # flat below
    b.add(v, f, "snake", 0, chain, "snake", uv=np.stack([uv[:, 0], uv[:, 1]], 1))
    top = [(24.5, 0, 1.5), (21.8, 1.4, 3.2), (21.8, -1.4, 3.2), (18.4, 1.8, 4.3), (18.4, -1.8, 4.3), (12.8, 0, 5.6), (13.2, 4.3, 5.0), (13.2, -4.3, 5.0), (5.4, 3.2, 5.4), (5.4, -3.2, 5.4)]
    lips = [(s_x, s * y, .1) for s_x, y in ((23.5, 1.8), (21, 3.2), (18, 4.2), (15, 5.0), (11.5, 5.9), (7.5, 6.7), (3.0, 7.0)) for s in (1, -1)]  # seven on each side
    cheek = [(px, s * y, z) for px, y, z in ((21.5, 2.9, 2.4), (18.6, 3.8, 2.7), (15.9, 4.4, 2.2), (15.7, 4.3, 3.7), (9.8, 5.9, 2.4), (9.6, 5.6, 4.0), (5, 6.6, 3), (1, 6.9, 3)) for s in (1, -1)]
    back = [tuple(p) for p in np.random.default_rng(3).uniform([-9, -7, 1], [1.5, 7, 6], (60, 3))]
    grooves = top + lips + cheek + back

    def color(v):
        cream = soft(-v[:, 2], -1.2, -.4)
        band = soft(-np.abs(np.abs(v[:, 1]) - .5 * (12.5 - v[:, 0])), -1.4, -.7) * (v[:, 2] > 2) * (v[:, 0] < 11)  # dark V on the neck
        temple = soft(-np.abs(v[:, 2] - 1.6 - .28 * (v[:, 0] - 6)), -1.1, -.5) * (v[:, 0] < 12) * (v[:, 0] > 1) * (np.abs(v[:, 1]) > 4)
        seam = plates(v, lips, .5) * (v[:, 2] < 1.4) * (np.abs(v[:, 1]) > 1) * .9
        return np.where(cream > .5, ROW["ivory"] + (ROW["zigzag"] - ROW["ivory"]) * seam, ROW["snake"] - .7 * cream + np.maximum(band, temple))
    skull = [ball((5.5, 0, .9), (10, 7.6, 4.9), 2), cone((10, 0, 1.0), (22.2, 0, .5), 5.4, 3.0, 3, (1, 1, .82)), cone((2, 0, 0), (-9, 0, 0), 5.6, 5.4, 3, (1, 1, .9))]
    skull += [cone((16, 3.6 * s, 4.0), (10.5, 4.7 * s, 4.7), 1.0, 1.0, 1.0) for s in (1, -1)]
    b.clay(skull, color, lambda v: .55 + .12 * noise(v, 1.5, 3) - .42 * plates(v, grooves, .42), "head", .34,
           cut=[ball((14, 0, -6.4), (15, 9, 5.6), .4)] + [ball((23.3, 2.0 * s, 1.9), .42, .2) for s in (1, -1)])
    under = [ball((-1, 0, .0), (6, 6.4, 2.6), 1.5)] + [cone((3, 4.2 * s, .2), (20.0, 1.1 * s, .4), 2.2, 1.4, 1.6, (1, 1, .8)) for s in (1, -1)] + [ball((10, 0, 0), (10, 4, 1.6), 1.5)]
    below = [(1 + x_, s * y, -1) for x_, y in ((21, .8), (18, 2.4), (15, 3.4), (12, 4.2), (9, 4.9), (6, 5.4), (3, 5.8)) for s in (1, -1)] + [(15, 1, -2), (15, -1, -2), (9, 1.4, -2), (9, -1.4, -2)]
    v, f = sculpt([p for p in under], cell=.34)
    v += [1, 0, -1.6]
    b.add(v, f, "ivory", .6 - .45 * plates(v, below, .4), "jaw")
    b.eye((14.6, 4.75, 3.35), 1.75, (.3, 1, .2), "head", (.5, .5), light=.45, rings=16, around=24)
    for s in (1, -1):  # forked tongue
        b.line([(8, 0, -1.4), (18, 0, -1.4), (25, .1 * s, -1.4), (29, 1.0 * s, -1.0), (32, 2.6 * s, -.6)], [.5, .45, .35, .22, .06], "tongue", .3, "tongue", 1, 5)
    return b


def snake_png(size=(6144, 512)):
    """Scales of the body. From left to right along the snake, from top to bottom around it, starting at its left side."""
    along, around = np.meshgrid((np.arange(size[0]) + .5) / size[0], (np.arange(size[1]) + .5) / size[1])
    x, up = along * SNAKE_LENGTH, np.sin(2 * np.pi * around)  # tube(): angle 0 is to the left (+y)
    turn = (around + .25 + .5) % 1 - .5  # 0 on the back, .5 below
    belly = np.abs(turn) > .345
    rows, long = 21, 3.5  # rows of scales on the back, length of a scale (mm)
    side = (turn / .69 + .5) * rows
    row = np.floor(side)
    place = x / long + .5 * (row % 2)
    scale = np.floor(place)
    u, w = place - scale - .5, side - row - .5
    # One colour for every scale: a zigzag on the back, eyespots on the flanks.
    middle_x, middle = (scale + .5 - .5 * (row % 2)) * long, (row + .5 - rows / 2) / rows  # -.5 to .5 over the back
    wave = middle_x / 17
    zigzag = np.abs(middle - .055 * np.sign(np.sin(np.pi * wave))) < .085
    zigzag &= np.abs(np.sin(np.pi * wave)) > .18 + 2.0 * np.abs(middle)
    spot = np.hypot((np.mod(middle_x / 17 + .25, 1) - .5) * 17 / long, (np.abs(middle) - .30) * rows)
    rng = np.random.default_rng(2).uniform(-1, 1, (64, 4096))
    vary = rng[row.astype(int) % 64, scale.astype(int) % 4096]
    base = np.array([134, 118, 74]) + 13 * vary[..., None]
    base = np.where((np.abs(middle) > .4)[..., None], base * .7 + np.array([190, 160, 100]) * .3, base)
    base = np.where(zigzag[..., None], np.array([42, 34, 22]) + 7 * vary[..., None], base)
    base = np.where((spot < 2.3)[..., None], np.array([46, 38, 24]) + 7 * vary[..., None], base)
    base = np.where((spot < .95)[..., None], np.array([206, 188, 132]) + 9 * vary[..., None], base)
    keel = np.exp(-((w / .09) ** 2)) * (np.abs(u) < .42)
    edge = np.clip(np.maximum(np.abs(w) + .30 * np.abs(u + .1) ** 1.5, .92 * np.abs(u)) / .5, 0, 1.2)
    light = 1.06 - .62 * soft(edge, .78, 1.05) + .30 * keel - .12 * u
    # Wide plates below, yellowish with black.
    plate = x / 3.3
    n = np.floor(plate)
    dark = rng[(n.astype(int) // 2) % 64, (np.sign(turn) * (np.abs(turn) > .43) + 1).astype(int) + 3 * (n.astype(int) % 7)] > .1
    under = np.where(dark[..., None], np.array([44, 40, 34]), np.array([216, 190, 134]))
    light = np.where(belly, 1.02 - .5 * soft(np.abs(plate - n - .5), .4, .5), light)
    return np.clip(np.where(belly[..., None], under, base) * light[..., None], 0, 255) + 0 * up[..., None]


# ---------------------------------------------------------------- grey heron, Ardea cinerea

NECK, NECK_STEP = 12, 40.5  # joints and mm between them
THIGH, SHANK = 185.0, 212.0


def heron():
    legs = {f"{part}{n}": (0, 0, 0) for n in (0, 1) for part in ("thigh", "shank", "foot")}
    b = Beast(body=(0, 0, 0), head=(0, 0, 0), jaw=(0, 0, 0), wing0=(70, 48, 40), wing1=(70, -48, 40), tail=(-130, 0, 8), **legs,
              **{f"n{k}": (NECK_STEP * k, 0, 0) for k in range(NECK)})
    v, f = sculpt([ball((0, 0, 0), (150, 58, 68), 20), ball((72, 0, 2), (72, 48, 62), 30), cone((-80, 0, 8), (-170, 0, 4), 40, 15, 20, (1, 1, .6)), cone((95, 0, 22), (130, 0, 38), 42, 34, 20)], cell=7)
    b.add(v, f, mix("white", "grey", soft(v[:, 2], -5, 25)), .5, "body")
    out = normals(v, f)
    for n in spread_out(v, 15.5, 1):  # small feathers all over, like tiles on a roof
        p, up = v[n], out[n]
        way = np.array([-1, 0, -.35 if p[2] < 20 else 0]) - .0 * up
        if np.linalg.norm(np.cross(way, up)) < .3:
            way = np.array([-.2, 0, -1.0])
        grey = soft(p[2], 0, 30)
        dark = (abs(p[1]) > 30) and (p[0] > 85) and (-5 < p[2] < 30)  # black patch at the shoulder
        feather(b, p + 2.0 * up, way, up + .12 * np.array([1, 0, 0]), 40, 9.5, "slate" if dark else mix("white", "grey", grey), .55 + .08 * np.sin(n), "body", -.02)
    for n, side in ((0, 1), (1, -1)):  # folded wings
        name = f"wing{n}"
        v, f = sculpt([ball((-30, 50 * side, 18), (138, 19, 52), 5), ball((74, 45 * side, 30), (34, 17, 26), 14)], cell=6)
        b.add(v, f, "grey", .4, name)
        out = normals(v, f)
        outer = np.flatnonzero(out[:, 1] * side > .15)
        for m in outer[spread_out(v[outer], 13.5, 2)]:  # coverts, longer towards the back
            p, up = v[m], out[m]
            long = np.interp(p[0], [-150, -40, 60, 110], [74, 58, 34, 22])
            feather(b, p + 1.6 * up, (-1, 0, -.16), up + [.10, 0, 0], long, .24 * long, "slate" if p[0] > 92 else "grey", .55 + .1 * np.sin(5 * m), name, .03, .8)
        for k in range(11):  # secondaries
            base = np.array([-28 - 9 * k, (64 - 1.2 * k) * side, -14 + 3.6 * k])
            feather(b, base, (-1, -.06 * side, -.17 + .012 * k), (0, side, .25), 140 - 3 * k, 11, mix("grey", "slate", .45), .45 + .04 * (k % 2), name, .05, .9)
        for k in range(10):  # primaries, almost black
            base = np.array([-80 - 6 * k, (61 - 2.2 * k) * side, -24 + 3.2 * k])
            feather(b, base, (-1, -.13 * side, -.14 + .016 * k), (0, side, .15), 172 - 3 * k, 9, "slate", .4 + .12 * (k % 2), name, .06, .7)
        for k in range(15):  # long silver plumes hang over the back
            base = np.array([52 - 11 * k, (15 + 2.2 * (k % 5) * 3) * side, 68 - .22 * k - .9 * (k % 5) * 3])
            feather(b, base, (-1, .16 * side, -.16 - .02 * (k % 3)), (0, .55 * side, 1), 150 + 18 * (k % 3), 4.6, "white" if k % 3 == 0 else "grey", .85, "body", .22, .45)
    for k in range(12):  # tail
        y = k - 5.5
        feather(b, (-125, 2.4 * y, 15 - .25 * y * y), (-1, .035 * y, -.10), (0, .1 * y, 1), 105, 10, "grey", .42 + .08 * (k % 2), "tail", .05, .95)
        feather(b, (-125, 2.4 * y, 2 + .2 * y * y), (-1, .035 * y, -.08), (0, .1 * y, -1), 80, 10, "white", .5, "tail", .05, .95)

    neck = b.along([f"n{k}" for k in range(NECK)], [NECK_STEP * (k + .5) for k in range(NECK)])
    x = np.linspace(-14, NECK_STEP * NECK + 8, 64)
    r = np.interp(x, [-14, 40, 130, 300, 480], [40, 33, 22, 16.5, 15])
    v, f, uv = tube(np.stack([x, 0 * x, 0 * x], 1), .82 * r, r, across=[0, 1, 0], sides=26)
    down = noise(v * [.09, 1, 1], 2.6, 4)
    row = np.abs(np.abs(v[:, 1]) - 4.2) < 3.0
    streak = row & (v[:, 2] < 0) & (np.sin(v[:, 0] * 2 * np.pi / 34 + 1.4 * np.sign(v[:, 1])) > -.25) & (v[:, 0] < 430)  # two broken black lines in front
    grey = .55 * soft(v[:, 2] / np.append(np.repeat(r, 27), [40, 15]), .1, .8)
    b.add(v, f, np.where(streak, ROW["slate"], mix("white", "grey", grey)), .62 + .22 * down, neck)
    for k in range(420):  # fine feathers soften the outline of the neck
        rng = np.random.default_rng(k)
        px, a = rng.uniform(0, 470), rng.uniform(0, 2 * np.pi)
        up, size = np.array([0, np.cos(a), np.sin(a)]), np.interp(px, x, r)
        dark = np.sin(a) < -.75 and np.sin(px * 2 * np.pi / 34 + 1.4 * np.sign(np.cos(a))) > -.1 and abs(np.cos(a)) > .12 and px < 430
        feather(b, [px, .82 * size * up[1], size * up[2]] + 1.0 * up, (-1, 0, 0), up + [.06, 0, 0], 34, 4.6, "slate" if dark else mix("white", "grey", .55 * soft(up[2], .1, .8)), .72 + .1 * np.sin(5 * k), neck, -.03, .5)
    for k in range(26):  # long plumes on the breast
        y = (k % 9 - 4) * 5.0
        base = np.array([34 + 8.5 * (k // 9) * 2 + 2 * (k % 3), y, -np.interp(34 + 17 * (k // 9), x, r) + .04 * y * y])
        feather(b, base, (-1.0, .004 * y, -.30 - .05 * (k % 3)), (.1, 0, -1), 118 + 12 * (k % 4), 4.4, "slate" if k % 5 == 0 else "white", .8, "n0" if k < 9 else "n1", -.05, .4)

    def cap(v):  # white crown, black band from above the eye to the nape, greenish skin before the eye
        band = soft(v[:, 2] - .0 * v[:, 0], 7.5, 10) * soft(-v[:, 0], -40, -33) * soft(np.abs(v[:, 1]), 5, 7)
        lore = soft(v[:, 0], 38, 43) * soft(-np.abs(v[:, 2] - 1), -9, -5)
        return np.where(lore > .4, ROW["lore"], ROW["white"] + (ROW["slate"] - ROW["white"]) * band)
    b.clay([ball((16, 0, 2), (31, 15.0, 17), 6), ball((36, 0, 1), (22, 11.5, 12.5), 8), cone((0, 0, 0), (-14, 0, -2), 13, 14, 8)], cap, lambda v: .62 + .2 * noise(v * [.3, 1, 1], 2, 3), "head", 1.6)
    b.clay([cone((46, 0, 1.5), (172, 0, -5.5), 8.6, 1.2, 2, (1, .74, .86))], "beak", lambda v: .62 - .03 * (v[:, 2] + .056 * (v[:, 0] - 46)) - .3 * soft(v[:, 0], 120, 172), "head", 1.2,
           cut=[cone((56, 4.6 * s, 3.4), (70, 4.8 * s, 2.6), .8, .6, .5) for s in (1, -1)] + [cone((40, 0, -8), (175, 0, -9), 7, 3.2)])
    b.clay([cone((4, 0, 0), (130, 0, -1.2), 6.4, 1.0, 1.5, (1, .78, .7)), cone((-6, 0, -1), (6, 0, 0), 8, 7, 4, (1, 1, .7))], lambda v: np.where(v[:, 0] < 8, ROW["white"], ROW["beak"]), .6, "jaw", 1.2)
    b.eye((33, 11.6, 5.2), 5.4, (.22, 1, .05), "head", (.46, .46), light=.8, rings=16, around=26)
    for side in (1, -1):
        for k in range(8):  # crest
            feather(b, (30 - 7 * k, (12.5 - .4 * k) * side, 10 - .15 * k), (-1, -.08 * side, -.04), (0, side, .8), 46, 4.5, "slate", .3, "head", .03, .5)
        b.line([(-8, 8 * side, 9), (-60, 7 * side, 4), (-120, 9 * side, -18), (-168, 12 * side, -48)], [3.4, 2.8, 2.0, .5], "slate", .25, "head", 9, 6, .5)  # two long nape feathers
        n = 0 if side > 0 else 1
        v, f = sculpt([cone((-8, 0, 0), (66, 0, 0), 31, 17, 8), cone((60, 0, 0), (THIGH, 0, 0), 15, 6.5, 14)], cell=4)
        bare = soft(v[:, 0], 98, 112)
        b.add(v, f, np.where(bare > .5, ROW["leg"], ROW["white"]), .55 + .1 * np.sin(v[:, 0] * 1.6) * (bare > .5), f"thigh{n}")
        out, feathered = normals(v, f), np.flatnonzero(v[:, 0] < 96)
        for m in feathered[spread_out(v[feathered], 11.5, 4)]:
            feather(b, v[m] + out[m], (1, 0, 0), out[m] - [.12, 0, 0], 30, 6.5, "white", .66 + .1 * np.sin(m), f"thigh{n}", .0, .7)
        scutes = lambda v: .5 + .16 * np.sign(np.sin(v[:, 0] * 2 * np.pi / 8.5 + .7 * np.abs(v[:, 1]))) + .1 * noise(v, 3, 2)
        b.clay([ball((0, 0, 0), (12, 9.5, 9.5), 4), cone((0, 0, 0), (SHANK, 0, 0), 6.6, 5.4, 4), ball((SHANK, 0, 0), (10, 8, 8), 4)], "leg", scutes, f"shank{n}", 1.7)
        for a, long in ((-.52, 74), (0, 92), (.50, 80), (np.pi, 58)):  # four long toes
            way = np.array([np.cos(a), np.sin(a), 0])
            joints = [way * t * long + [0, 0, 5.2 - 2.0 * t + 1.6 * (k % 2)] for k, t in enumerate((0, .3, .55, .78, 1))]
            b.clay(rod(joints, [4.8, 3.9, 3.5, 3.0, 2.4], 1.6) + [ball(j, 4.2 - .4 * k, 1.5) for k, j in enumerate(joints)], "leg", scutes, f"foot{n}", 1.3)
            b.line([joints[-1], joints[-1] + 8 * way + [0, 0, .6], joints[-1] + 15 * way - [0, 0, 2.6]], [2.2, 1.6, .3], "slate", .2, f"foot{n}", 2, 7)
    return b


BUILD = {f.__name__: f for f in (midge, snail, tadpole, damselfly, dragonfly, frog, snake, heron)}
# So many of each can be drawn at the same time: those next to the camera.
SLOTS = {"midge": 24, "snail": 8, "tadpole": 24, "damselfly": 14, "dragonfly": 8, "frog": 7, "salamander": 2, "snake": 3, "heron": 3}
GLASS = {"tadpole": ".62", "damselfly": ".22"}


@kept("creatures", "sculpt", "anatomy", "body", "muscles", "outline")
def shapes():
    """{species: (names of its joints, {layer: (skin file, number of points)})}"""
    out = {}
    for name, build in BUILD.items():
        beast = build()
        out[name] = beast.names, beast.pack(name)
    # The other newts wear the skin of the physical one, but have nothing inside.
    layers = {}
    for layer in ("skin", "eyes"):
        skin = anatomy.build()[layer]
        data = skin["skn"]
        for joint in anatomy.BODIES:
            data = data.replace(joint.encode().ljust(40, b"\0"), f"salamander@@_{joint}".encode().ljust(40, b"\0"))
        layers[layer] = data, len(skin["vertices"])
    return out | {"salamander": (anatomy.BODIES, layers)}


@kept("creatures", "sculpt", "swamp")
def pictures():
    from swamp import png
    return {"creatures.png": png(palette()), "snake.png": png(snake_png())}


def assets():
    out = dict(pictures())
    for name, (_, layers) in shapes().items():
        for layer, (skin, _) in layers.items():
            out |= {f"{name}{n}_{layer}.skn": skin.replace(f"{name}@@".encode(), f"{name}{n:02d}".encode()) for n in range(SLOTS[name])}
    return out


def xml():
    """(materials, bodies, skins): every joint is a body without weight that is put into place from outside."""
    materials = bodies = skins = ""
    for name, shine in (("creatures", (".35", ".5")), ("snake", (".3", ".5"))):
        materials += (f'<texture name="{name}" type="2d" file="{name}.png"/><material name="{name}" texture="{name}" '
                      f'specular="{shine[0]}" shininess="{shine[1]}"/>')
    materials += '<material name="plumage" texture="creatures" specular=".04" shininess=".1"/>'
    for name, (joints, layers) in shapes().items():
        for n in range(SLOTS[name]):
            bodies += "".join(f'<body name="{name}{n:02d}_{joint}" mocap="true" pos="0 0 -3"/>' for joint in joints)
            for layer in layers:
                glass = f'rgba="1 1 1 {GLASS[name]}"' if layer == "glass" else ""
                material = {"snake": "snake", "skin": "skin", "eyes": "eye"}[layer] if layer in ("snake", "skin", "eyes") else "plumage" if name == "heron" else "creatures"
                skins += f'<skin name="{name}{n:02d}_{layer}" file="{name}{n}_{layer}.skn" material="{material}" {glass}/>'
    return materials, bodies, skins
