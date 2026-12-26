"""A swamp in the south of Spain in spring: plants, trees, dead wood, and how everything looks.

The model is the marsh of Doñana, where the ribbed newt lives (see ECOSYSTEM.md). Where plants stand follows from
depth, current and ground (landscape.py), with chance. Lengths in m. The physics needs only ground, trunks and
stones; everything else is for the eye, and only what the camera can see is drawn (Scenery).
"""
import io
import struct
from functools import cache

import numpy as np
from PIL import Image

from body import WATER_LEVEL
from keep import kept
from landscape import (COARSE, FAR, HALF, bare_land, field, grid, ground, look, pools, reeds, river, smooth, stones,
                       with_stones)
from sculpt import ball, cone, curve, noise, rod, sculpt, tube

EDGE = 0.8  # m, so far from the water animals still go
# Six parts of the swamp with deep and shallow water, land and cover. Animals start in one of them.
PLACES = [(0, 0), (-5.6, -1.4), (4.9, 3.9), (5.2, -4.6), (-3.4, 4.7), (-6.0, -5.0)]
# (kind, x, y, variant) of the trees that stand where animals live
TREES = [("willow", -2.35, -1.75, 0), ("ash", -.55, -2.9, 1), ("ash", .75, 2.15, 0), ("willow", 2.35, 1.35, 1), ("tamarisk", -5.2, 1.0, 0),
         ("willow", -7.6, .7, 1), ("ash", -8.1, 6.2, 0), ("tamarisk", -1.0, 6.7, 1), ("willow", 3.6, 5.9, 0), ("ash", 7.6, 5.9, 1),
         ("tamarisk", 8.0, 1.9, 0), ("willow", 7.7, -4.3, 0), ("ash", 6.7, -7.0, 1), ("tamarisk", 3.3, -2.2, 1), ("willow", .3, -6.6, 1),
         ("ash", -4.1, -6.3, 0), ("tamarisk", -8.2, -3.2, 1), ("snag", 4.0, 1.7, 0), ("snag", -4.7, -2.6, 0), ("snag", 5.8, -3.2, 0)]
TRUNK = {"willow": .16, "ash": .15, "tamarisk": .09, "snag": .13}  # m, radius near the ground
LOGS = [(-.75, 1.15, -.5), (1.95, -1.25, .9), (-5.2, 3.35, 1.2), (-3.1, -2.75, .35), (4.75, -3.3, -1.0), (5.9, 3.9, .25)]  # x, y, angle
LOG_LENGTH = 2.1


# ---------------------------------------------------------------- where things stand

def scatter(out, rng, x, y, kind, number, where, gap, turn=None):
    """Random places that suit a plant, at least gap apart."""
    near, count = {}, 0
    for n in np.flatnonzero(where):
        if count == number:
            break
        cell = int(x[n] // gap), int(y[n] // gap)
        if all((x[n] - a) ** 2 + (y[n] - b) ** 2 > gap**2 for i in (-1, 0, 1) for j in (-1, 0, 1) for a, b in near.get((cell[0] + i, cell[1] + j), ())):
            near.setdefault(cell, []).append((x[n], y[n]))
            out.append((kind, x[n], y[n], rng.uniform(0, 360) if turn is None else turn[n], int(rng.integers(4))))
            count += 1


@kept("swamp", "landscape", "sculpt", "body")
def plants():
    """(kind, x, y, turn, variant) of every plant, and of pebbles, leaves and sticks on the ground, where animals live."""
    rng, out = np.random.default_rng(4), []
    x, y = rng.uniform(-1, 1, (2, 700_000)) * (HALF * .995)[:, None]
    land = river()
    deep = WATER_LEVEL - look(land["ground"], x, y)
    away, vx, vy, sand, silt, stand, side = (look(land[n], x, y) for n in ("shore", "flow_x", "flow_y", "sand", "silt", "reeds", "channel"))
    speed, middle = np.hypot(vx, vy), pools(x, y)[0]
    trees = np.min([np.hypot(x - tx, y - ty) for _, tx, ty, _ in TREES], 0)
    chance, free = rng.uniform(0, 1, len(x)), trees > .3

    def patch(size, seed, least=.1):
        return field(x, y, size, seed) > least

    still = speed < .008
    put = [("reed", 620, (stand > .55) & (deep > -.07) & (deep < .2) & free, .27),
           ("reedmace", 95, (np.abs(middle - 1) < .22) & (deep > .03) & (deep < .24) & still & patch(1.1, 41), .24),
           ("bulrush", 85, (side > 1.0) & (side < 1.9) & (deep > .03) & (deep < .2) & (stand < .5) & patch(1.3, 42), .25),
           ("tussock", 150, (deep > -.03) & (deep < .07) & (stand < .6) & (side > 1.5) & (middle > 1.05) & free, .42),
           ("rush", 260, (deep > -.05) & (deep < .05) & (stand < .6) & patch(1.0, 43), .2),
           ("iris", 130, (deep > -.03) & (deep < .07) & (side > 1.0) & (side < 2.6) & patch(.9, 44), .24),
           ("sedge", 260, (deep < .0) & (deep > -.12) & free & patch(.9, 45, 0), .24),
           ("waterlily", 36, (middle < .85) & (deep > .13) & (speed < .012), .62),
           ("crowfoot", 60, (deep > .11) & (deep < .31) & (speed < .05) & (speed > .001) & (sand < .03), .3),
           ("stonewort", 110, (deep > .1) & still & (sand < .015) & patch(.7, 46, 0), .16),
           ("streamer", 120, (deep > .1) & (speed > .04) & (side < .8) & patch(1.2, 47, -.2), .3),
           ("duckweed", 230, (deep > .012) & (speed < .002) & patch(1.0, 48, .05), .2),
           ("litter", 260, (deep > -.1) & (speed < .004) & ((trees < 1.6) | (stand > .4) & (chance < .3)), .2),
           ("pebbles", 420, (speed > .05) & (deep > .03), .1),
           ("cobbles", 300, (speed > .035) & (deep > .03) & (side < 1), .15),
           ("sticks", 80, ((np.abs(away) < .1) | (trees < 1.5)) & (side > .8) & (chance < .5), .5),
           ("grass", 4200, (deep < -.008) & free & (stand < .8), .062),
           ("daisy", 90, (deep < -.05) & free & patch(.8, 49), .18),
           ("rockrose", 9, (deep < -.17) & (trees > .7), .8)]
    for kind, number, where, gap in put:
        turn = np.degrees(np.arctan2(vy, vx)) if kind == "streamer" else None
        scatter(out, rng, x, y, kind, number, where & (np.hypot(vx, vy) < 1), gap, turn)
    return out


@kept("swamp", "landscape", "sculpt", "body")
def far_plants():
    """The same swamp further out, only to look at: simpler plants, bigger and wider apart with distance."""
    rng, out = np.random.default_rng(6), []
    x, y = rng.uniform(-1, 1, (2, 260_000)) * (FAR - 1)
    outside = (np.abs(x) > HALF[0]) | (np.abs(y) > HALF[1])
    x, y = x[outside], y[outside]
    z, side = bare_land(x, y)
    deep, stand, far = WATER_LEVEL - z, reeds(x, y, side), np.maximum(np.abs(x) - HALF[0], np.abs(y) - HALF[1])
    free = side > 1.4
    for near, end, number, gap in ((-1, 3, 330, .42), (3, 12, 700, .75), (12, 60, 900, 1.35)):
        ring = (far >= near) & (far < end) & free
        scatter(out, rng, x, y, "far_reed", number, ring & (stand > .5) & (deep < .25), gap)
        scatter(out, rng, x, y, "tussock" if near < 0 else "far_tussock", number // 2, ring & (stand < .5) & (deep < .08) & (deep > -.06), 1.2 * gap)
    for kind, number, gap in (("far_ash", 60, 3.2), ("far_willow", 60, 3.2), ("far_tamarisk", 90, 2.2)):
        scatter(out, rng, x, y, kind, number, (far > 1.2) & (deep < .05) & free & (field(x, y, 9, 51) > -.35), gap)
    return out


def log_ends(n):
    """Both ends of a fallen trunk, lying on the ground."""
    x, y, a = LOGS[n]
    ends = np.array([[x, y], [x, y]]) + np.outer([-.5, .5], [np.cos(a), np.sin(a)]) * LOG_LENGTH
    return np.array([[ex, ey, max(float(look(ground(), np.array(ex), np.array(ey))), WATER_LEVEL - .14) + r] for (ex, ey), r in zip(ends, (.06, .035))])


COVER_RADIUS = {"reed": .15, "reedmace": .1, "bulrush": .12, "rush": .1, "iris": .09, "tussock": .17, "crowfoot": .15, "stonewort": .09,
                "duckweed": .11, "litter": .08, "waterlily": .2, "streamer": .12}


@kept("swamp", "landscape", "sculpt", "body")
def maps():
    """What the animals can feel: ground with stones, water, current, cover and the way to it, trunks that block the way."""
    x, y = grid(COARSE)
    spots = [(px, py, COVER_RADIUS[kind]) for kind, px, py, _, _ in plants() if kind in COVER_RADIUS]
    for n in range(len(LOGS)):
        a, b = log_ends(n)
        spots += [(*(a + t * (b - a))[:2], .1) for t in np.linspace(0, 1, 9)]
    spots += [(px, py, max(half[:2]) + .03) for px, py, half in stones()]  # animals hide beside and under them
    cover, nearest, way = np.zeros(x.shape), np.full(x.shape, 9.0), np.zeros((2, *x.shape))
    size, reach = x[0, 1] - x[0, 0], 14  # cells
    for px, py, radius in spots:
        i, j = round((py + HALF[1]) / size), round((px + HALF[0]) / size)
        box = slice(max(i - reach, 0), i + reach + 1), slice(max(j - reach, 0), j + reach + 1)
        far = np.hypot(x[box] - px, y[box] - py)
        cover[box] = np.maximum(cover[box], far < radius)
        closer = far < nearest[box]
        nearest[box] = np.where(closer, far, nearest[box])
        way[0][box], way[1][box] = np.where(closer, px - x[box], way[0][box]), np.where(closer, py - y[box], way[1][box])
    way = np.where(nearest < 9, way, 5)  # nothing near
    trunks = np.max([np.hypot(x - tx, y - ty) < TRUNK[kind] + .06 for kind, tx, ty, _ in TREES], 0)
    found = {"ground": with_stones(ground(), *grid()), "cover": cover, "cover_x": way[0], "cover_y": way[1], "trunks": trunks * 1.0}
    found |= {name: river()[name] for name in ("flow_x", "flow_y", "shore", "sand", "silt")}
    return {name: values.astype(np.float32) for name, values in found.items()}


def sun_way(hour):
    """Direction from the ground to the sun, 1 m upwards. It goes from east to west."""
    return np.array([.55 * np.cos(2 * np.pi * (hour / 24 - .25)) - .1, -.25, 1])


SHADE_GRID, SHADE_HOURS = .1, (5, 19)  # m, and the first and the last full hour with light


@kept("swamp", "landscape", "sculpt", "body")
def shades():
    """How much sunlight trees and reeds take away, 0 to 1, for every full hour: (hours, places along y, places along x).

    The shadow of a tree is calculated from the leaves that you see.
    """
    x, y = grid(SHADE_GRID)
    reed = .7 * look(river()["reeds"], x, y)
    out = []
    crowns = {}
    for kind, _, _, seed in TREES:
        if kind != "snag" and (kind, seed) not in crowns:
            crowns[kind, seed] = np.array([line.split()[1:] for line in tree(kind, seed)[1].decode().splitlines() if line.startswith("v ")], float) / 1000
    for hour in range(SHADE_HOURS[0], SHADE_HOURS[1] + 1):
        way, light = sun_way(hour), 1 - reed
        for n, (kind, tx, ty, seed) in enumerate(TREES):
            if kind == "snag":
                continue
            v, turn = crowns[kind, seed], np.radians(47 * n)
            px = tx + v[:, 0] * np.cos(turn) - v[:, 1] * np.sin(turn) - v[:, 2] * way[0]
            py = ty + v[:, 0] * np.sin(turn) + v[:, 1] * np.cos(turn) - v[:, 2] * way[1]
            leaves = np.histogram2d(py, px, [np.append(y[:, 0], y[-1, 0] + SHADE_GRID) - SHADE_GRID / 2, np.append(x[0], x[0, -1] + SHADE_GRID) - SHADE_GRID / 2])[0]
            for _ in range(2):  # the edge of a shadow is soft
                p = np.pad(leaves, 1, "edge")
                leaves = .5 * leaves + .125 * (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1])
            if leaves.any():
                light = light * np.exp(-1.6 * leaves / np.quantile(leaves[leaves > 0], .7))
        out.append(1 - light)
    return np.array(out, np.float32)


PERCH_GRID = .1  # m
PERCHES = ("bulrush", "rush", "iris", "reedmace", "tussock")  # damselflies sit on the tips of their leaves


@kept("swamp", "landscape")
def perches():
    """(tips, nearest): places where a damselfly can sit, and for every cell of a coarse map the number of the nearest one."""
    tops, tips = {}, []
    for kind in PERCHES:
        for n in range(4):
            v = 1e-3 * np.array([line.split()[1:4] for line in grow(kind, n).splitlines() if line[:2] in ("v ", b"v ")], float)
            order, chosen = np.argsort(-v[:, 2]), []
            for p in v[order[:400]]:  # the highest points that are not next to each other
                if len(chosen) < 6 and all(np.hypot(*(p - q)[:2]) > .05 for q in chosen):
                    chosen.append(p)
            tops[kind, n] = np.array(chosen)
    for kind, px, py, turn, variant in plants():
        if kind in PERCHES:
            a, z = np.radians(turn), height(px, py)
            for x, y, up in tops[kind, variant]:
                tips.append((px + x * np.cos(a) - y * np.sin(a), py + x * np.sin(a) + y * np.cos(a), z + up))
    tips = np.array(tips, np.float32)
    above = tips[:, 2] - np.maximum(look(ground(), *tips[:, :2].T), WATER_LEVEL)
    near_water = (look(maps()["shore"], *tips[:, :2].T) < .5) & (look(maps()["trunks"], *tips[:, :2].T) < .3)  # elsewhere it could not fly off again
    tips = tips[(above > .08) & (above < .6) & (np.abs(tips[:, :2]) < HALF - .4).all(1) & near_water]
    y, x = np.mgrid[-HALF[1]:HALF[1] + PERCH_GRID / 2:PERCH_GRID, -HALF[0]:HALF[0] + PERCH_GRID / 2:PERCH_GRID]
    nearest = np.array([[((tips[:, 0] - a) ** 2 + (tips[:, 1] - b) ** 2).argmin() for a, b in zip(*row)] for row in zip(x, y)])
    return tips, nearest


# ---------------------------------------------------------------- how things look

ROWS = {name: (n, colors) for n, (name, colors) in enumerate({
    "grass": [(52, 74, 26), (104, 138, 48), (164, 186, 88)], "straw": [(120, 100, 55), (188, 168, 104), (222, 206, 150)],
    "rush": [(34, 58, 28), (62, 100, 44), (110, 146, 72)], "water": [(30, 64, 30), (58, 116, 50), (120, 170, 80)],
    "white": [(190, 194, 180), (240, 242, 236), (255, 255, 252)], "yellow": [(200, 140, 10), (244, 196, 30), (255, 226, 90)],
    "brown": [(56, 34, 18), (98, 62, 34), (140, 96, 58)], "bark": [(48, 42, 36), (92, 82, 70), (136, 126, 110)],
    "oak": [(26, 40, 22), (52, 74, 40), (98, 118, 76)], "granite": [(82, 80, 76), (142, 138, 130), (190, 186, 176)],
    "chara": [(38, 52, 28), (76, 98, 48), (124, 142, 82)], "dead": [(66, 48, 30), (122, 90, 56), (166, 130, 88)],
    "moss": [(30, 44, 18), (70, 96, 34), (124, 148, 62)], "willow": [(58, 82, 44), (112, 142, 78), (170, 190, 128)],
    "duckweed": [(70, 104, 30), (118, 160, 50), (170, 204, 86)], "pebble": [(84, 76, 66), (146, 134, 116), (206, 198, 184)],
    "reed": [(70, 84, 36), (128, 142, 66), (188, 186, 112)], "plume": [(92, 70, 54), (150, 122, 92), (204, 180, 146)],
    "lily": [(32, 58, 26), (66, 104, 44), (128, 158, 74)], "ash": [(28, 48, 18), (62, 94, 34), (132, 160, 72)],
    "tamarisk": [(48, 66, 48), (96, 118, 88), (164, 172, 136)], "driftwood": [(84, 76, 66), (138, 126, 110), (186, 176, 160)],
}.items())}


def palette_png(table=ROWS):
    rows = []
    for _, colors in table.values():
        t = np.linspace(0, len(colors) - 1, 128)
        row = np.stack([np.interp(t, range(len(colors)), [c[k] for c in colors]) for k in range(3)], -1)
        rows.append(np.repeat(row[None], 8, axis=0))
    return png(np.concatenate(rows))


def png(pixels):
    out = io.BytesIO()
    Image.fromarray(np.uint8(np.clip(pixels, 0, 255))).save(out, "png")
    return out.getvalue()


class Shape:
    """Collects surfaces (in mm) and writes them as one mesh. Every point has a shade from 0 to 1."""

    def __init__(self, rows=ROWS):
        self.rows, self.parts, self.number = rows, [], 0

    def add(self, vertices, faces, color, shade):
        v = 1 - (self.rows[color][0] + 0.5) / len(self.rows)
        shade = np.clip(np.broadcast_to(shade, len(vertices)), 0.01, 0.99)
        self.parts.append((vertices, faces + self.number, np.stack([shade, np.full(len(vertices), v)], 1)))
        self.number += len(vertices)
        return self

    def blade(self, base, height, lean, width, color, shade, droop=0.4, sides=3, joints=5, flat=.35):
        """A leaf or stalk that leans in a direction and droops towards its tip."""
        t = np.linspace(0, 1, joints)[:, None]
        path = np.asarray(base) + height * (t * [0, 0, 1] + (t + droop * t**3) * np.append(lean, 0) - droop * t**3 * [0, 0, .5 * np.hypot(*lean)])
        wide = width * (1.02 - t[:, 0] ** 2.5)
        vertices, faces, _ = tube(path, wide, wide * flat, sides=sides)
        bright = shade + .35 * np.append(np.repeat(t[:, 0], sides + 1), [0, 1])
        return self.add(vertices, faces, color, bright)

    def disc(self, middle, radius, color, shade, sides=6):
        """A small flat leaf on the water, seen from above and below."""
        angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        k = np.arange(1, sides - 1)
        top = np.stack([0 * k, k, k + 1], 1)
        edge = np.asarray(middle) + radius * np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
        return self.add(edge, np.vstack([top, top[:, ::-1]]), color, shade)

    def obj(self):
        text = io.StringIO()
        for vertices, _, uv in self.parts:
            np.savetxt(text, vertices, "v %.3f %.3f %.3f")
            np.savetxt(text, uv, "vt %.4f %.4f")
        for _, faces, _ in self.parts:
            np.savetxt(text, np.repeat(faces + 1, 2, axis=1), "f %d/%d %d/%d %d/%d")
        return text.getvalue().encode()


def petals(shape, center, size, number, tilt=.25):
    """A small flower: white petals around a yellow middle."""
    for n in range(number):
        a = 2 * np.pi * n / number
        way = np.array([np.cos(a), np.sin(a), tilt])
        line = np.asarray(center) + size * np.array([0, .45, .8, 1])[:, None] * way
        vertices, faces, _ = tube(line, size * np.array([.12, .36, .34, .08]), size * .04, across=[-np.sin(a), np.cos(a), 0], sides=3)
        shape.add(vertices, faces, "white", .7)
    vertices, faces, _ = tube(np.asarray(center) + [[0, 0, -.05 * size], [0, 0, .12 * size], [0, 0, .2 * size]], size * np.array([.26, .24, .08]), sides=6)
    shape.add(vertices, faces, "yellow", .6)


def grow(kind, seed):
    rng, s = np.random.default_rng(seed + 10), Shape()

    def spot(radius):
        a, r = rng.uniform(0, 2 * np.pi), radius * np.sqrt(rng.uniform())
        return np.array([r * np.cos(a), r * np.sin(a), -6])

    def lean(most):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, most)
        return np.array([r * np.cos(a), r * np.sin(a)])

    if kind in ("reed", "far_reed"):  # Phragmites australis, taller than anything else in the marsh
        near = kind == "reed"
        for n in range(12):
            old = rng.uniform() < .35
            base, slope, high = spot(150 if near else 420), lean(.16), rng.uniform(1150, 2150)
            green = "straw" if old else "reed"
            s.blade(base, high, slope, 3.4 if near else 6, green, rng.uniform(.15, .45), .25, 3 if near else 2, 5 if near else 3, 1)
            for t in np.linspace(.22, .9, 5 if near else 3) + rng.uniform(-.05, .05):
                a = rng.uniform(0, 7)
                foot = base + high * np.array([*(slope * (t + .25 * t**3)), t])
                s.blade(foot, rng.uniform(200, 380), rng.uniform(.3, .7) * np.array([np.cos(a), np.sin(a)]), 9 if near else 19, green,
                        rng.uniform(.2, .6), rng.uniform(.2, .8), 2, 4 if near else 3, .1)
            if rng.uniform() < .6:
                top = base + high * np.array([*(slope * 1.2), .96])
                for _ in range(8 if near else 2):
                    s.blade(top, rng.uniform(110, 210), .3 * slope + lean(.45) + .15, 9 if near else 26, "plume", rng.uniform(.2, .7), 1.2, 2, 3, .3)
    elif kind == "bulrush":  # Schoenoplectus lacustris, stems without leaves
        for _ in range(26):
            base, slope, high = spot(110), lean(.14), rng.uniform(600, 1300)
            s.blade(base, high, slope, rng.uniform(3.4, 5), "rush", rng.uniform(.15, .5), .2, 4, 5, 1)
            if rng.uniform() < .5:
                top = base + high * np.array([*(slope * 1.15), .97])
                for _ in range(7):
                    s.blade(top, rng.uniform(18, 46), lean(1.1), 3.4, "brown", rng.uniform(.3, .8), .8, 3, 3, 1)
    elif kind == "tussock":  # an old sedge that has built its own little island
        high = 45 + 28 * seed
        v, f = sculpt([cone((0, 0, -60), (0, 0, high * .6), 165, 105, 60), ball((40, 30, high * .4), 90, 60)], cell=24)
        s.add(v * (1 + .1 * noise(v, 60, 5))[:, None], f, "dead", .3 + .4 * noise(v * [1, 1, .2], 14, seed))
        for n in range(105):
            a = rng.uniform(0, 7)
            out = np.array([np.cos(a), np.sin(a)])
            if n % 4 == 0:  # dead leaves hang down like a skirt
                s.blade([*(105 * out), high + 6], rng.uniform(150, 260), 1.1 * out, rng.uniform(3, 5), "straw", rng.uniform(.05, .5), 3, 2, 4, .3)
            else:
                r = 105 * np.sqrt(rng.uniform())
                s.blade([*(r * out), high * (1.1 - .3 * r / 105)], rng.uniform(220, 520), (.25 + .8 * r / 105) * out + lean(.2), rng.uniform(2.8, 4.2),
                        "grass", rng.uniform(.05, .45), rng.uniform(.6, 1.2), 2, 5, .3)
    elif kind == "waterlily":  # Nymphaea alba
        for n in range(11):
            a, middle, size = rng.uniform(0, 7), spot(330) * [1, 1, 0] + [0, 0, rng.uniform(1, 4)], rng.uniform(48, 92)
            angle = np.linspace(a + .22, a + 2 * np.pi - .22, 22)  # a round leaf with a notch
            edge = middle + np.stack([size * np.cos(angle), size * np.sin(angle), 2.5 * np.sin(3 * angle + n)], 1)
            k = np.arange(21)
            top = np.stack([k + 1, k + 2, 0 * k], 1)
            shade = np.append(.75, .35 + .12 * np.cos(9 * angle)) + rng.uniform(-.12, .12)
            s.add(np.vstack([middle, edge]), np.vstack([top, top[:, ::-1]]), "lily", shade)
            foot = middle * [.35, .35, 0] - [0, 0, 260]
            v, f, _ = tube(curve([middle, .7 * middle - [0, 0, 120], foot], 60)[0], 2.6, sides=4)
            s.add(v, f, "brown", .4)
        for _ in range(2):
            middle = spot(260) * [1, 1, 0] + [0, 0, 8]
            petals(s, middle, 52, 9, .35)
            petals(s, middle + [0, 0, 6], 40, 8, .8)
    elif kind == "streamer":  # pondweed that trails with the current, along +x
        top = 1000 * CROWFOOT_HEIGHT[seed]
        for _ in range(17):
            foot, long, side = spot(70) + [0, 0, 0], rng.uniform(350, 820), rng.uniform(-90, 90)
            line = [foot, foot + [.16 * long, .2 * side, .55 * top], foot + [.5 * long, .6 * side + 22, .92 * top], foot + [long, side - 14, .97 * top]]
            line, place = curve(line, 75)
            v, f, _ = tube(line, 1.6, sides=3)
            s.add(v, f, "water", .3)
            for p in line[3:]:
                for turn in (1, -1):
                    way = np.array([1, turn * rng.uniform(.2, .6), 0])
                    v, f, _ = tube(p + np.outer([0, 34, 74], way), [1.5, 5.5, 1], 1, across=[0, 1, .3], sides=2)
                    s.add(v, f, "water", rng.uniform(.25, .75))
    elif kind == "grass":
        for _ in range(20):
            dry = rng.uniform() < .22
            s.blade(spot(42), rng.uniform(35, 120), lean(.6), rng.uniform(1.5, 2.8), "straw" if dry else "grass", rng.uniform(.15, .6), sides=2, joints=3)
    elif kind == "rush":
        for n in range(40):
            base, slope, high = spot(55), lean(.28), rng.uniform(260, 620)
            s.blade(base, high, slope, rng.uniform(1.6, 2.4), "rush", rng.uniform(.1, .5), .15, 3, 3, 1)
            if n % 6 == 0:  # the brown flower tuft sits on the side of the stalk
                middle = base + high * .82 * np.append(slope * 1.06, .97)
                s.add(*sculpt([ball(middle + rng.normal(0, 4, 3), 5, 2) for _ in range(3)], cell=4.5), "brown", rng.uniform(.4, .8))
    elif kind == "reedmace":
        for _ in range(11):
            s.blade(spot(45), rng.uniform(700, 1250), lean(.22), rng.uniform(6, 9), "rush", rng.uniform(.3, .6), .5, 4, 8, .25)
        for _ in range(3):
            base, slope, high = spot(35), lean(.06), rng.uniform(900, 1150)
            s.blade(base, high, slope, 3.5, "rush", .5, 0, 5, 4, 1)
            line = base + high * np.array([.78, .8, .92, .94])[:, None] * np.append(slope, 1)
            v, f, _ = tube(line, [4, 11, 11, 4], sides=9)
            s.add(v, f, "brown", rng.uniform(.4, .6))
    elif kind == "crowfoot":  # feathery under water, round leaves and white flowers on the surface
        top = 1000 * CROWFOOT_HEIGHT[seed]
        for n in range(12):
            foot, head = spot(50), spot(170)
            line, _ = curve([foot, foot * .6 + head * .3 + [0, 0, top * .4], head * .9 + [0, 0, top * .8], [*head[:2], top]], 24)
            v, f, _ = tube(line, 1.3, sides=4)
            s.add(v, f, "water", .4)
            for p in line[2:-1]:
                for _ in range(4):
                    s.blade(p, rng.uniform(14, 28), lean(1.6), .7, "water", rng.uniform(.2, .6), .2, 2, 2, 1)
            for _ in range(3):
                spread = np.append(rng.normal(0, 22, 2), 0)
                s.disc(line[-1] + spread + [0, 0, rng.uniform(0, 1)], 11, "water", rng.uniform(.5, .9), 8)
            if n % 2:
                petals(s, line[-1] + [*rng.normal(0, 12, 2), 9], 10, 5)
    elif kind == "stonewort":
        for _ in range(20):
            base, slope, high = spot(75), lean(.7), rng.uniform(40, 110)
            s.blade(base, high, slope, .9, "chara", rng.uniform(.2, .5), .3, 3, 5, 1)
            for t in (.3, .5, .7, .9):
                p = base + high * t * np.append(slope, 1)
                for a in rng.uniform(0, 2 * np.pi, 4):
                    s.blade(p, 11, 1.4 * np.array([np.cos(a), np.sin(a)]), .8, "chara", rng.uniform(.4, .7), 0, 2, 2, 1)
    elif kind == "iris":  # Iris pseudacorus, sword-shaped leaves and yellow flowers
        for _ in range(16):
            s.blade(spot(38), rng.uniform(330, 680), lean(.3), rng.uniform(8, 12), "water", rng.uniform(.35, .7), .25, 4, 6, .16)
        for _ in range(2):
            base, slope, high = spot(25), lean(.1), rng.uniform(560, 720)
            s.blade(base, high, slope, 3, "water", .4, 0, 4, 4, 1)
            top = base + high * np.append(slope, 1)
            for a in np.arange(3) * 2.1 + rng.uniform(0, 2):
                out = np.array([np.cos(a), np.sin(a), 0])
                line = top + np.outer([4, 24, 44, 52], out) + np.outer([0, 14, 4, -16], [0, 0, 1])
                v, f, _ = tube(line, [3, 11, 14, 5], 1, across=[-out[1], out[0], 0], sides=6)
                s.add(v, f, "yellow", .55)
                s.blade(top, 34, .5 * out[:2], 5, "yellow", .5, 0, 4, 3, .3)
    elif kind == "sedge":  # Carex, a tussock with hanging leaves
        for _ in range(42):
            old = rng.uniform() < .25
            s.blade(spot(48), rng.uniform(120, 300), lean(.95), rng.uniform(1.6, 2.6), "straw" if old else "grass",
                    rng.uniform(.1, .5), .75, 2, 4)
    elif kind == "duckweed":
        for _ in range(110):
            s.disc(spot(125) * [1, 1, 0] + [0, 0, rng.uniform(0, .8)], rng.uniform(2.4, 4.1), "duckweed", rng.uniform(.3, .8))
    elif kind == "litter":  # dead leaves of oak and willow
        for _ in range(26):
            a, tilt, size = rng.uniform(0, 7), rng.uniform(-.25, .25), rng.uniform(9, 17)
            way, middle = np.array([np.cos(a), np.sin(a), tilt]), spot(95) * [1, 1, 0] + [0, 0, rng.uniform(1.5, 5)]
            v, f, _ = tube(middle + np.outer([-1, -.3, .4, 1], way) * size, np.array([.1, .42, .36, .05]) * size, .4,
                           across=[-way[1], way[0], rng.uniform(-.4, .4)], sides=5)
            s.add(v, f, rng.choice(["dead", "brown", "straw"], p=[.6, .25, .15]), rng.uniform(.15, .7))
    elif kind == "pebbles":
        for _ in range(17):
            size = np.sort(rng.gamma(4, 2.1, 3))[::-1] * [1, .85, .6] + 2
            v, f = sculpt([ball((0, 0, 0), size, 1)], cell=size[0] / 1.6)
            a = rng.uniform(0, 7)
            v = v @ [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]] + spot(55) * [1, 1, 0] + [0, 0, .2 * size[2]]
            s.add(v, f, rng.choice(["pebble", "granite", "dead"], p=[.6, .3, .1]), rng.uniform(.15, .8) + .05 * noise(v, 4, seed))
    elif kind == "cobbles":
        for _ in range(8):
            size = np.sort(rng.gamma(5, 5.5, 3))[::-1] * [1, .85, .6] + 9
            v, f = sculpt([ball((0, 0, 0), size, 3)], cell=size[0] / 4)
            v = v * (1 + .10 * noise(v, size[0], int(size[0] * 97)))[:, None]
            a = rng.uniform(0, 7)
            v = v @ [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]] + spot(95) * [1, 1, 0] + [0, 0, .25 * size[2]]
            s.add(v, f, rng.choice(["pebble", "granite", "moss"], p=[.5, .4, .1]), rng.uniform(.05, .55) + .12 * noise(v, 9, seed))
    elif kind == "sticks":
        for _ in range(4):
            a, long = rng.uniform(0, 7), rng.uniform(60, 190)
            way = np.array([np.cos(a), np.sin(a), 0])
            line = spot(60) * [1, 1, 0] + np.outer(np.linspace(-long, long, 6), way) + rng.normal(0, 5, (6, 3)) + [0, 0, 7]
            v, f, _ = tube(line, np.linspace(5, 2, 6) * rng.uniform(.7, 1.4), sides=6)
            s.add(v, f, "driftwood", rng.uniform(.25, .7))
    elif kind == "daisy":
        for _ in range(4):
            base, slope, high = spot(30), lean(.4), rng.uniform(40, 80)
            s.blade(base, high, slope, .8, "grass", .4, 0, 3, 3, 1)
            petals(s, base + high * np.append(slope, 1), 9, 11, .1)
    elif kind == "rockrose":  # Cistus, a grey-green shrub with large white flowers
        for _ in range(18):
            line, _ = curve([[0, 0, -20], *(np.cumsum(rng.normal(0, 55, (3, 3)) + [0, 0, 120], axis=0) * [1.4, 1.4, 1])], 45)
            v, f, _ = tube(line, np.linspace(5, 1.5, len(line)), sides=4)
            s.add(v, f, "bark", .3)
            for p in line[3:]:
                for _ in range(5):
                    s.blade(p, rng.uniform(25, 45), lean(1.4), 6, "oak", rng.uniform(.3, .8), .3, 2, 3, .2)
            if rng.uniform() < .5:
                petals(s, line[-1] + [0, 0, 12], 26, 5)
    return s.obj()


CROWFOOT_HEIGHT = (.14, .19, .24, .29)  # m from the bottom to the surface, for the four variants


ROCKS = 9  # different shapes. Every boulder is one of them, stretched to its size


def boulder(n):
    half = np.array([100.0, 100, 100])
    v, f = sculpt([ball((0, 0, 0), half, 5), ball(half * [.4, -.3, .1], half * [.7, .7, .8], 30)], cell=max(half) / 16)
    rng = np.random.default_rng(n)
    for way in rng.normal(0, 1, (11, 3)):  # broken faces with worn edges
        way = way / np.linalg.norm(way)
        v = v - .9 * np.maximum(v @ way - rng.uniform(58, 88), 0)[:, None] * way
    v = v * (1 + .07 * noise(v, half.max() * .7, n) + .05 * noise(v, half.max() * .25, n) + .02 * noise(v, half.max() * .08, n))[:, None]
    speck = .27 + .2 * noise(v, 16, 3) + .16 * noise(v, 5, 4) + .16 * v[:, 2] / half[2]
    damp = v[f].mean(1)
    mossy = (noise(damp, half.max() * .5, n + 7) + 1.1 * damp[:, 2] / half[2] > .75) if n % 3 else np.zeros(len(f), bool)
    return Shape().add(v, f[~mossy], "granite", speck).add(v, f[mossy], "moss", speck + .1 * noise(v, 4, 2)).obj()


def stone_meshes():
    return "".join(f'<mesh name="stone{n}" file="rock{n % ROCKS}.obj" scale="{" ".join(f"{h / 100:.5f}" for h in half)}" inertia="shell"/>'
                   for n, (_, _, half) in enumerate(stones()))


def branch(wood, tips, rng, start, way, long, thick, level, droop=0.0):
    """A limb with smaller limbs. tips collects (place, direction, level) where leaves can grow."""
    way = way / np.linalg.norm(way)
    bend = rng.normal(0, .18, (2, 3)) + [0, 0, .12 - droop]
    line, place = curve([start, start + .5 * long * (way + .5 * bend[0]), start + long * (way + bend[0] + .5 * bend[1])], long / 5)
    v, f, _ = tube(line, thick * (1 - .5 * place / place[-1]), sides=max(8 - 2 * level, 3))
    wood.add(v, f, "bark", np.clip(.45 + .4 * noise(v * [1, 1, .3], 40, level), 0, 1))
    if level >= 2:
        tips += [(p, way, level) for p in line[1:]]
    if level < 3:
        for n in range(4 if level else 5):
            t = rng.uniform(.4, 1) if level else rng.uniform(.55, 1)
            p = line[min(int(t * (len(line) - 1)) + 1, len(line) - 1)]
            side = rng.normal(0, 1, 3) * [1, 1, .5]
            branch(wood, tips, rng, p, way + 1.1 * side / np.linalg.norm(side), long * rng.uniform(.45, .7), thick * .48, level + 1, droop)


@kept("swamp", "sculpt")
def tree(kind, seed):
    """(wood, leaves) of a tree that stands in wet ground."""
    rng, wood, crown, tips = np.random.default_rng(3 + seed), Shape(), Shape(), []
    radius, high = 1000 * TRUNK[kind], {"willow": 1500, "ash": 2000, "tamarisk": 250, "snag": 1900}[kind] * (1 + .2 * seed)
    lean = rng.normal(0, .09, 2) * high
    top = np.array([*lean, high])
    trunk = rod([(0, 0, -160), (*(.1 * lean), .15 * high), (*(.45 * lean + rng.normal(0, 25, 2)), .55 * high), top],
                [1.5 * radius, radius, .8 * radius, .62 * radius], .6 * radius)
    for a in np.arange(7) * .9 + rng.uniform(0, .4, 7):  # roots that hold on to the mud
        out = np.array([np.cos(a), np.sin(a), 0])
        far = rng.uniform(2.6, 4.2) * radius
        trunk += rod([.5 * radius * out + [0, 0, 1.1 * radius], .55 * far * out + [0, 0, .25 * radius], far * out - [0, 0, .75 * radius]],
                     [.5 * radius, .3 * radius, .14 * radius], .5 * radius)
    v, f = sculpt(trunk, cell=radius / 9)
    groove = noise(v * [1, 1, .22], .17 * radius, 5)
    out = (v - np.outer(v[:, 2] / high, [*lean, 0])) * [1, 1, 0]
    v = v + .06 * radius * groove[:, None] * out / (np.linalg.norm(out, axis=1)[:, None] + 1)
    low = v[f].mean(1)
    mossy = (noise(low, .9 * radius, 6) + .4 * noise(low, .2 * radius, 7) + .9 * np.clip(1 - low[:, 2] / (4 * radius), 0, 1)) > .62
    shade = .45 + .45 * groove
    wood.add(v, f[~mossy], "driftwood" if kind == "snag" else "bark", shade).add(v, f[mossy], "moss", shade)
    if kind == "snag":  # a dead tree
        for t in (.45, .6, .72, .85, .95):
            a = rng.uniform(0, 7)
            line, _ = curve([top * t, top * t + [170 * np.cos(a), 170 * np.sin(a), 120], top * t + [rng.uniform(250, 520) * np.cos(a), 330 * np.sin(a), 330]], 60)
            v, f, _ = tube(line, np.linspace(.3 * radius, 8, len(line)), sides=7)
            wood.add(v, f, "driftwood", .5)
        return wood.obj(), None
    for n in range({"willow": 5, "ash": 5, "tamarisk": 8}[kind]):
        a = 2 * np.pi * n / {"willow": 5, "ash": 5, "tamarisk": 8}[kind] + rng.uniform(-.3, .3)
        up = {"willow": .9, "ash": 1.3, "tamarisk": 1.6}[kind]
        branch(wood, tips, rng, top - [0, 0, 40 + 60 * (n % 3)], np.array([np.cos(a), np.sin(a), up]), {"willow": 1050, "ash": 1100, "tamarisk": 800}[kind],
               .5 * radius, 1)
    choice = rng.permutation(len(tips))
    if kind == "ash":  # leaves of several leaflets
        for n in choice[:750]:
            p, way, _ = tips[n]
            for _ in range(2):
                a = rng.uniform(0, 7)
                out = np.array([np.cos(a), np.sin(a), rng.uniform(-.5, .4)])
                side, bright = np.array([-out[1], out[0], 0]), rng.uniform(.15, .8)
                for k, turn in ((60, 1), (60, -1), (120, 1), (120, -1), (165, 0)):
                    foot = p + k * out
                    v, f, _ = tube(foot + np.outer([0, 40, 85], side * turn * .8 + out * (1 if turn == 0 else .45) - [0, 0, .25]), [3, 17, 2], 1, across=out + .1, sides=2)
                    crown.add(v, f, "ash", bright)
    elif kind == "willow":  # hanging twigs with narrow leaves
        for n in choice[:170]:
            p, way, _ = tips[n]
            out, long = rng.normal(0, 1, 2) + .8 * way[:2], rng.uniform(500, 1300)
            line, _ = curve(p + np.array([[0, 0, 0], [*(120 * out), 60], [*(230 * out), -.35 * long], [*(260 * out), -long]]), 80)
            v, f, _ = tube(line, np.linspace(5, 1.5, len(line)), sides=3)
            crown.add(v, f, "willow", .2)
            for q in line[1:]:
                for _ in range(2):
                    a = rng.uniform(0, 7)
                    v, f, _ = tube(q + np.outer([0, .5, 1], np.array([np.cos(a), np.sin(a), -1.1]) * rng.uniform(60, 100)), [2, 10, 1], 1, sides=2)
                    crown.add(v, f, "willow", rng.uniform(.25, .9))
    else:  # Tamarix: feathery twigs with scales for leaves
        for n in choice[:750]:
            p, way, _ = tips[n]
            for _ in range(3):
                s = way + rng.normal(0, .6, 3)
                v, f, _ = tube(p + np.outer([0, 70, 150, 210], s) - np.outer([0, 4, 22, 55], [0, 0, 1]), [4, 13, 10, 2], 4, sides=3)
                crown.add(v, f, "tamarisk", rng.uniform(.15, .8))
    return wood.obj(), crown.obj()


@kept("swamp", "sculpt")
def far_tree(kind):
    """A simple tree for the distance."""
    rng, s = np.random.default_rng(8), Shape()
    high, wide, color = {"ash": (3300, 1500, "ash"), "willow": (2500, 1500, "willow"), "tamarisk": (1100, 850, "tamarisk")}[kind]
    v, f, _ = tube([[0, 0, -200], [60, 0, .4 * high], [0, 60, high]], [170, 120, 60], sides=7)
    s.add(v, f, "bark", .4)
    for n in range(560):
        way = rng.normal(0, 1, 3)
        way *= rng.uniform(.35, 1) ** .5 / np.linalg.norm(way)
        middle = way * [wide, wide, .5 * high] + [0, 0, 1.05 * high] + 260 * noise(way[None] * 3, 1, 5)[0]
        light = .4 + .33 * way[2] - rng.uniform(0, .25)
        if kind == "willow" and rng.uniform() < .6:
            v, f, _ = tube(middle + np.array([[0, 0, 0], [30, 20, -300], [30, 30, -750]]), [50, 70, 10], 8, sides=2)
            s.add(v, f, color, light)
        else:
            s.blade(middle, rng.uniform(150, 330), rng.normal(0, 1, 2), 80, color, light, .3, 2, 3, .3)
    return s.obj()


@kept("swamp", "sculpt")
def fallen_trunk():
    """Dead wood gives shelter. It lies along the x axis."""
    rng, half = np.random.default_rng(2), 500 * LOG_LENGTH
    wood = rod([(-half, 0, 0), (-.4 * half, 25, 6), (.3 * half, -20, 0), (half, 10, 0)], [92, 84, 66, 44], 20)
    for a in np.linspace(0, 5.4, 8):
        side = np.array([0, np.cos(a), np.sin(a)])
        wood += rod([(-half, 0, 0), np.array([-half - 60, 0, 0]) + 120 * side, np.array([-half - 110, 0, 0]) + rng.uniform(170, 260) * side], [44, 26, 9], 30)
    for x, a, long in ((-.1, .9, 420), (.25, 2.2, 360), (.55, 1.4, 460), (.8, -.2, 300)):
        out = np.array([.55, np.cos(a), np.sin(a)])
        wood += rod([(x * half, 0, 0), np.array([x * half, 0, 0]) + .5 * long * out, np.array([x * half, 0, 0]) + long * (out + [.1, .1, -.12])], [28, 17, 6], 14)
    v, f = sculpt(wood, cell=8.5)
    groove = noise(v * [.22, 1, 1], 17, 5)
    v = v + 4 * groove[:, None] * v * [0, 1, 1] / (np.linalg.norm(v[:, 1:], axis=1)[:, None] + 1)
    up = v[f].mean(1)
    mossy = (noise(up, 80, 6) + .4 * noise(up, 20, 7) + up[:, 2] / 130 > .35) & (up[:, 2] > -8)
    shade = .5 + .4 * groove
    return Shape().add(v, f[~mossy], "driftwood", shade).add(v, f[mossy], "moss", shade).obj()


def far_tussock():
    s, rng = Shape(), np.random.default_rng(5)
    for _ in range(46):
        a, old = rng.uniform(0, 7), rng.uniform() < .3
        s.blade([60 * np.cos(a), 60 * np.sin(a), 40], rng.uniform(300, 560), rng.uniform(.3, 1.3) * np.array([np.cos(a), np.sin(a)]), 9,
                "straw" if old else "grass", rng.uniform(.05, .45), 1.2, 2, 3, .3)
    return s.obj()


def clouds(shape, size, seed):
    """Smooth random picture with values around -1 to 1; size is the width of a spot in pixels."""
    small = np.random.default_rng(seed).normal(0, .6, [int(n / size) + 3 for n in shape]).astype(np.float32)
    return np.asarray(Image.fromarray(small).resize((shape[1], shape[0]), Image.BICUBIC))


def ground_png(half, width, deep, away, slope, sand=0, silt=0, speed=0, stand=0):
    """The ground from above. All maps are pictures of the same size; the result is `width` pixels wide."""
    shape = (round(width * half[1] / half[0]), width)

    def big(values):
        values = np.broadcast_to(np.float32(values), np.shape(deep))
        return np.asarray(Image.fromarray(values).resize(shape[::-1], Image.BICUBIC))[..., None]

    px = 2 * half[0] / width  # m per pixel

    def spots(size, seed):
        return clouds(shape, max(size / px, 1.01), seed)[..., None]

    def paint(color, over, where):
        return color + (np.asarray(over, np.float32) - color) * np.clip(where, 0, 1)

    deep, away, slope, sand, silt, speed, stand = (big(v) for v in (deep, away, slope, sand, silt, speed, stand))
    fine = .45 * spots(.012, 1) + .35 * spots(.005, 2) + .3 * spots(.05, 3)
    # Moist ground is lush, only the tops of the islands get dry.
    dry = smooth(1.0 * smooth((-deep - .06) / .14) - .25 + .4 * spots(.6, 4) + .25 * spots(.15, 5))
    color = np.array([66, 86, 34], np.float32) * (1 - dry) + np.array([132, 124, 70], np.float32) * dry
    color = paint(color, [54, 78, 30], .7 * smooth(spots(.35, 7)))
    color = paint(color, np.array([88, 68, 46]) + 12 * spots(.03, 9), smooth((slope - .5) / .3) + .8 * smooth((spots(.35, 8) - .85) / .3))
    color = paint(color, np.array([116, 100, 60]) + 26 * spots(.02, 22), .75 * smooth(stand + .5 * spots(.2, 23) - .3))  # old reed on the ground
    lower = deep + .010 * spots(.09, 10) + .004 * spots(.03, 24)  # nothing in nature has a straight edge
    wet = np.array([56, 46, 32]) + 8 * spots(.02, 11)
    color = paint(color, wet, smooth((lower + .022) / .02))

    stone = spots(.016, 12)
    gravel = np.where(stone > .35, [150, 140, 120], np.where(stone < -.5, [84, 74, 60], [116, 104, 84])) + 10 * spots(.006, 13)
    grit = np.array([176, 156, 114]) + 9 * spots(.02, 14) + 10 * spots(.005, 15)
    clay = np.array([124, 110, 78]) + 9 * spots(.1, 25) + 6 * spots(.01, 26)
    mud = np.array([70, 62, 40]) + 9 * spots(.12, 16)
    mud = paint(mud, [62, 78, 32], .75 * smooth(.35 + spots(.25, 6)))  # algae
    bed = paint(mud, np.array([44, 36, 25]) + 9 * spots(.03, 17), .8 * smooth((spots(.3, 18) + 6 * (deep - .2)) / .8))
    bed = paint(bed, clay, smooth((speed + .006 * spots(.1, 19) - .012) / .02))
    bed = paint(bed, gravel, .85 * smooth((speed + .02 * spots(.3, 27) - .085) / .02))
    bed = paint(bed, grit, smooth((sand + .006 * spots(.07, 20) - .007) / .014))
    bed = paint(bed, np.array([104, 92, 62]) + 6 * spots(.05, 28), .6 * smooth((silt - .008) / .02))
    color = paint(color, bed, smooth((lower - .002) / .02))
    color = color * (1 + .17 * fine)
    # Water swallows light. Swamp water is brown like tea, so blue goes first.
    left = np.exp(-np.clip(deep, 0, None) * np.array([2.0, 2.4, 4.2], np.float32))
    return png((color * left + np.array([30, 28, 14]) * (1 - left))[::-1])


@cache
def far_grid():
    """Lines of a grid that is fine near the animals and coarse at the horizon."""
    def lines(half):
        steps = np.append(0, np.cumsum(.12 * 1.036 ** np.arange(200)))
        steps = steps[half + steps < FAR]
        out = np.append(half + steps, FAR)
        return np.concatenate([-out[::-1], np.linspace(-half, half, 40)[1:-1], out])
    return np.meshgrid(lines(HALF[0]), lines(HALF[1]))


def outside(x, y, margin):
    """Which cells of the far grid lie outside the land of the animals."""
    inside = (np.abs(x) < HALF[0] - margin) & (np.abs(y) < HALF[1] - margin)
    return ~(inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:])


def far_png(width=4096):
    x, y = np.meshgrid(*[np.linspace(-FAR, FAR, 1200)] * 2)
    z, side = bare_land(x, y)
    slope = np.hypot(*np.gradient(z, 2 * FAR / 1199))
    return ground_png((FAR, FAR), width, WATER_LEVEL - z, 0, .5 * slope, speed=.05 * smooth(1.5 - side), stand=reeds(x, y, side))


def sheet_obj(x, y, z, keep, uv, up=None):
    """A surface over a grid as a mesh in mm. keep tells which cells are part of it, up are its normals if known."""
    n, k = x.shape[1], np.arange(x.size).reshape(x.shape)[:-1, :-1][keep]
    faces = np.concatenate([np.stack([k, k + 1, k + n], 1), np.stack([k + 1, k + n + 1, k + n], 1)])
    used, faces = np.unique(faces, return_inverse=True)
    faces = faces.reshape(-1, 3) + 1
    text = io.StringIO()
    np.savetxt(text, np.stack([x.ravel(), y.ravel(), z.ravel()], 1)[used] * 1000, "v %.1f %.1f %.2f")
    np.savetxt(text, np.reshape(uv, (2, -1)).T[used], "vt %.5f %.5f")
    if up is None:
        np.savetxt(text, np.repeat(faces, 2, axis=1), "f %d/%d %d/%d %d/%d")
    else:
        np.savetxt(text, up.reshape(-1, 3)[used], "vn %.3f %.3f %.3f")
        np.savetxt(text, np.repeat(faces, 3, axis=1), "f %d/%d/%d %d/%d/%d %d/%d/%d")
    return text.getvalue().encode()


TILES = 6, 5


def ground_tiles():
    """The ground in pieces, so that only those in the picture must be drawn. The normals fit across their edges."""
    x, y = grid()
    z, out = ground(), {}
    dy, dx = np.gradient(z, y[1, 0] - y[0, 0], x[0, 1] - x[0, 0])
    up = np.stack([-dx, -dy, np.ones(z.shape)], -1)
    up /= np.linalg.norm(up, axis=-1)[..., None]
    columns, rows = (np.linspace(0, n - 1, k + 1).astype(int) for n, k in zip(z.shape[::-1], TILES))
    for i in range(TILES[0]):
        for j in range(TILES[1]):
            box = slice(rows[j], rows[j + 1] + 1), slice(columns[i], columns[i + 1] + 1)
            uv = .5 + x[box] / HALF[0] / 2, .5 + y[box] / HALF[1] / 2
            out[f"tile{i}_{j}.obj"] = sheet_obj(x[box], y[box], z[box], np.ones(np.subtract(x[box].shape, 1), bool), uv, up[box])
    return out


def far_obj():
    x, y = far_grid()
    border = (np.abs(x) < HALF[0] + .02) & (np.abs(y) < HALF[1] + .02)
    return sheet_obj(x, y, bare_land(x, y)[0] - .03 * border, outside(x, y, .3), (.5 + x / FAR / 2, .5 + y / FAR / 2))


def surface_obj():
    """The water surface with small waves, higher where it runs. It has no underside, so it does not shade the water."""
    x, y = grid(COARSE)
    maps = river()
    speed = np.hypot(maps["flow_x"], maps["flow_y"])
    low = look(maps["ground"], x, y) < WATER_LEVEL + .012
    keep = low[:-1, :-1] | low[1:, :-1] | low[:-1, 1:] | low[1:, 1:]
    z = .0009 * field(x, y, .16, 8) + np.clip(speed, 0, .1) * (.035 * field(x, y, .13, 9) + .02 * field(x, y, .24, 10))
    return sheet_obj(x, y, z, keep, (.5 + x / HALF[0] / 2, .5 + y / HALF[1] / 2))


def far_water_obj():
    x, y = (a[::3, ::3] for a in far_grid())
    z = .004 * noise(np.stack([x, y, 0 * x], -1).reshape(-1, 3), 1.1, 3).reshape(x.shape)
    return sheet_obj(x, y, z - .002, outside(x, y, 0), (.5 + x / FAR / 2, .5 + y / FAR / 2))


def water_png(width=2400):
    """Brown water, cloudy where the rivers bring silt, some sky in it, and bright streaks along the current."""
    shape = (round(width * HALF[1] / HALF[0]), width)
    maps = river()
    cloudy, vx, vy = (np.asarray(Image.fromarray(np.float32(maps[n])).resize(shape[::-1], Image.BICUBIC))
                      for n in ("cloudy", "flow_x", "flow_y"))
    speed = np.hypot(vx, vy)
    # Smear out random spots along the way of the water.
    spots, (row, column), streaks = clouds(shape, 2.0, 2), np.indices(shape), 0
    for step in np.arange(-14, 15):
        at = [np.clip(np.round(p + step * v / (speed + .004)).astype(int), 0, n - 1) for p, v, n in ((row, vy, shape[0]), (column, vx, shape[1]))]
        streaks = streaks + spots[at[0], at[1]] / 29
    shine = np.clip(2.2 * streaks * smooth(speed / .06), 0, 1)[..., None]
    cloudy = np.clip(cloudy, 0, 1)[..., None] * (1 + .3 * clouds(shape, 40, 1)[..., None])
    sky = np.array([128, 142, 140]) + 26 * clouds(shape, 60, 4)[..., None] + 9 * clouds(shape, 9, 5)[..., None]
    color = sky * (1 - .55 * cloudy) + np.array([118, 104, 68]) * .55 * cloudy
    color = color + (np.array([214, 224, 226]) - color) * shine
    return png(np.concatenate([color, 120 + 135 * shine], -1)[::-1])


def far_water_png(width=1024):
    shine = smooth(.35 + .6 * clouds((width, width), 14, 4) + .3 * clouds((width, width), 3, 5))[..., None]
    color = np.array([118, 130, 126]) + 60 * shine
    return png(np.concatenate([color, 130 + 40 * shine], -1))


# ---------------------------------------------------------------- the MuJoCo parts

def height(x, y):
    return float(look(ground(), np.array(x), np.array(y)))


def solid():
    """(materials, things, files) that the physics needs: ground, stones, trunks."""
    land = ground()
    low, high = land.min(), land.max()
    files = {"ground.hf": struct.pack("<2i", *land.shape) + np.float32(land).tobytes()} | {f"rock{n}.obj": boulder(n) for n in range(ROCKS)}
    materials = f'<hfield name="ground" file="ground.hf" content_type="image/vnd.mujoco.hfield" size="{HALF[0]} {HALF[1]} {high - low} .3"/>'
    materials += stone_meshes()
    things = f'<geom name="ground" class="ground" type="hfield" hfield="ground" pos="0 0 {low}"/>'
    for n, (x, y, half) in enumerate(stones()):
        things += f'<geom class="ground" type="mesh" mesh="stone{n}" pos="{x} {y} {height(x, y) - .35 * half[2]}"/>'
    for kind, x, y, _ in TREES:
        z = height(x, y)
        things += f'<geom class="ground" type="capsule" size="{TRUNK[kind]}" fromto="{x} {y} {z - .1} {x} {y} {z + .5}"/>'
    for n in range(len(LOGS)):
        things += f'<geom class="ground" type="capsule" size=".06" fromto="{" ".join(f"{v:.3f}" for v in log_ends(n).ravel())}"/>'
    return materials, things, files


# How far away (m) small things are still drawn, and the radius (m) of each.
SIGHT = {"grass": (6.5, .12), "daisy": (6, .1), "pebbles": (6, .1), "cobbles": (9, .15), "sticks": (8, .2), "litter": (6.5, .15), "duckweed": (9, .15), "stonewort": (6, .15),
         "crowfoot": (9, .25), "streamer": (9, .8), "waterlily": (18, .4), "rush": (15, .5), "sedge": (11, .3), "iris": (15, .6), "bulrush": (25, 1),
         "reedmace": (30, 1.1), "rockrose": (30, .5), "tussock": (16, .5), "far_tussock": (45, .6), "far_reed": (99, 1.6)}
CLOSE = 7.0  # m, reeds further away than this are drawn in a simpler way


@kept("swamp", "landscape", "sculpt", "body", "keep")
def scenery():
    """(materials, things, files, table) of everything that is only there to be seen.

    table has a row for every movable piece: x, y, z, radius, drawn from this distance, up to this one.
    """
    land, (x, y), maps = ground(), grid(COARSE), river()
    deep = WATER_LEVEL - look(land, x, y)
    slope = np.hypot(*np.gradient(deep, COARSE))
    files = {"plants.png": palette_png(), "water.png": water_png(), "far_water.png": far_water_png(), "far.png": far_png(), "far.obj": far_obj(),
             "ground.png": ground_png(HALF, 5200, deep, maps["shore"], slope, maps["sand"], maps["silt"], np.hypot(maps["flow_x"], maps["flow_y"]), maps["reeds"]),
             "surface.obj": surface_obj(), "far_water.obj": far_water_obj(), "log.obj": fallen_trunk(), "far_tussock0.obj": far_tussock()} | ground_tiles()
    files |= {f"far_{kind}0.obj": far_tree(kind) for kind in ("ash", "willow", "tamarisk")}
    for kind, seed in sorted({(kind, seed) for kind, _, _, seed in TREES}):
        files[f"{kind}_wood{seed}.obj"], crown = tree(kind, seed)
        if crown:
            files[f"{kind}_crown{seed}.obj"] = crown
    near, far = plants(), far_plants()
    for kind in sorted({p[0] for p in near + far} | {"far_reed"}):
        if f"{kind}0.obj" not in files:
            files |= {f"{kind}{n}.obj": grow(kind, n) for n in range(4)}
    materials = "".join(f'<mesh name="{name[:-4]}" file="{name}" scale=".001 .001 .001" inertia="shell"/>' for name in files if name.endswith(".obj"))
    files |= {f"rock{n}.obj": boulder(n) for n in range(ROCKS)}
    materials += stone_meshes()
    for name, shine in (("plants", ".12"), ("ground", ".05"), ("far", ".02"), ("water", ".9"), ("far_water", ".5")):
        materials += (f'<texture name="{name}" type="2d" file="{name}.png" nchannel="{4 if "water" in name else 3}"/>'
                      f'<material name="{name}" texture="{name}" specular="{shine}" shininess="{.9 if "water" in name else .3}"/>')
    things, table = '<geom class="look" type="mesh" mesh="far" material="far"/>', []

    def add(mesh, place, turn, radius, start=0.0, end=99.0, material="plants"):
        nonlocal things
        euler = turn if isinstance(turn, str) else f"0 0 {turn:.0f}"
        things += (f'<geom name="s{len(table)}" class="look" type="mesh" mesh="{mesh}" pos="{place[0]:.3f} {place[1]:.3f} {place[2]:.4f}" '
                   f'euler="{euler}" material="{material}"/>')
        table.append((*place, radius, start, end))

    for i in range(TILES[0]):
        for j in range(TILES[1]):
            things += f'<geom name="s{len(table)}" class="look" type="mesh" mesh="tile{i}_{j}" material="ground"/>'
            table.append((*((np.array([i, j]) + .5) / TILES * 2 - 1) * HALF, 0, 2.2, 0, 99))
    for n, (sx, sy, half) in enumerate(stones()):
        add(f"stone{n}", (sx, sy, float(look(ground(), np.array(sx), np.array(sy))) - .35 * half[2]), 0, .3)
    for n, (kind, tx, ty, seed) in enumerate(TREES):
        place = tx, ty, height(tx, ty)
        add(f"{kind}_wood{seed}", place, 47 * n, 3.5)
        if kind != "snag":
            add(f"{kind}_crown{seed}", place, 47 * n, 3.5)
    for n in range(len(LOGS)):
        a, b = log_ends(n)
        pitch = np.degrees(np.arctan2(b[2] - a[2], np.hypot(*(b - a)[:2])))
        # MuJoCo turns around x first, then around the turned y and z axes.
        yaw, pitch = np.radians(np.degrees(LOGS[n][2])), np.radians(-pitch)
        quat = np.array([np.cos(yaw / 2) * np.cos(pitch / 2), -np.sin(yaw / 2) * np.sin(pitch / 2), np.cos(yaw / 2) * np.sin(pitch / 2), np.sin(yaw / 2) * np.cos(pitch / 2)])
        middle = (a + b) / 2
        things += (f'<geom name="s{len(table)}" class="look" type="mesh" mesh="log" pos="{middle[0]:.3f} {middle[1]:.3f} {middle[2]:.3f}" '
                   f'quat="{" ".join(f"{q:.4f}" for q in quat)}" material="plants"/>')
        table.append((*middle, 1.4, 0, 99))
    for kind, px, py, turn, variant in near:
        z = height(px, py)
        if kind in ("crowfoot", "streamer"):
            variant = int(np.argmin(np.abs(np.array(CROWFOOT_HEIGHT) - (WATER_LEVEL - z))))
            z = WATER_LEVEL - CROWFOOT_HEIGHT[variant]
        elif kind in ("duckweed", "waterlily"):
            z = WATER_LEVEL + .001
        if kind == "reed":
            add(f"reed{variant}", (px, py, z), turn, 1.3, 0, CLOSE)
            add(f"far_reed{variant}", (px, py, z), turn, 1.3, CLOSE)
        else:
            add(f"{kind}{variant}", (px, py, z), turn, SIGHT[kind][1], 0, SIGHT[kind][0])
    x, y = np.array([p[1:3] for p in far]).T
    for (kind, px, py, turn, variant), z in zip(far, bare_land(x, y)[0]):
        end, radius = SIGHT.get(kind, (99, 3))
        add(f"{kind}{variant if f'{kind}{variant}.obj' in files else 0}", (px, py, z), turn, radius, 0, end)
    return materials, things, files, np.array(table)
