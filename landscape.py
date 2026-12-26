"""The land: a wide swamp with pools, islands and small rivers, and the sediment they leave behind. Lengths in m.

The model is the marsh of Doñana in the south of Spain. It is almost flat, and a few centimetres decide what
lives where: channels (caños) wind through it, the lowest places are open pools (lucios), and low islands
(vetas) stay dry. Where the channels, pools and islands lie is invented. The rest follows from them:

1. Water enters through the channels in the west and leaves in the east. It follows the slope of its
   surface, faster where it is deep, slower between reeds.
2. In a flood the water stands higher and runs over the banks. It carries sand and silt, which settle where
   it slows down: sand near the channels and at their mouths, silt further out.
3. The new ground changes the flow. This repeats until banks and deltas have grown.

Discharge, flood strength and the amount of sediment are chosen. The flow has no inertia, so there are no eddies.
"""
from functools import cache

import numpy as np

from body import WATER_LEVEL
from keep import kept
from sculpt import curve, noise

HALF = np.array([9.0, 7.5])  # the land where animals live reaches this far from the middle
FAR = 48.0  # m, the swamp you can see reaches this far
CELL, COARSE = 0.03, 0.06  # grids for the ground and for the water
DISCHARGE = 0.024  # m3/s in spring, all channels together
FLOOD, RISE = 5.0, 0.05  # a flood carries this many times more water and stands this much higher (m)
SAND_STOPS, SILT_STOPS = 0.22, 0.06  # m/s, slower water lets them settle
SAND_SINKS, SILT_SINKS = 0.03, 0.003  # m/s
SAND, SILT = 0.80, 1.10  # m3 that arrive in total
ROUNDS = 12

# (half width, depth, course) of every channel. They branch off and join again.
CHANNELS = [
    (.40, .33, [(-52, 15), (-40, 9), (-31, 13), (-22, 6.5), (-15, 7.5), (-11, 3.2), (-8.6, 3.9), (-6.9, 2.2), (-5.0, 2.7), (-3.5, 1.2),
                (-1.7, .9), (0, 0), (1.6, -.7), (3.1, -.2), (4.6, -1.5), (6.3, -1.2), (7.8, -2.6), (9.6, -2.1), (13, -5), (18, -3.2),
                (25, -8), (34, -6), (52, -13)]),
    (.26, .24, [(-6.9, 2.2), (-6.1, 3.9), (-4.5, 4.5), (-3.3, 5.6), (-1.6, 5.0), (-.2, 3.6), (1.5, 3.9), (2.8, 2.5), (3.3, 1.2), (3.1, -.2)]),
    (.30, .27, [(-52, -12), (-38, -17), (-27, -9), (-18, -11), (-12.5, -5.2), (-9.2, -5.9), (-7.3, -4.2), (-5.6, -4.7), (-4.0, -3.2), (-2.2, -4.1),
                (-.4, -5.4), (1.6, -4.6), (3.0, -5.3), (4.5, -3.9), (4.9, -2.6), (6.3, -1.2)]),
    (.24, .22, [(1.5, 3.9), (2.6, 5.1), (4.4, 4.7), (5.6, 3.2), (7.2, 3.7), (8.6, 5.2), (11, 5.0), (15, 9), (22, 8), (31, 15), (52, 19)]),
    (.20, .18, [(-4.0, -3.2), (-4.6, -1.7), (-3.4, -.6), (-2.6, .7), (-1.7, .9)]),
]
# (x, y, half axes, turn, depth) of the open pools
POOLS = [(0, 0, 1.75, 1.2, .3, .42), (-5.9, -1.3, 1.6, 1.0, -.4, .34), (5.0, 4.5, 1.5, 1.0, .5, .34), (5.7, -5.4, 1.6, 1.0, .2, .32),
         (-3.3, 5.7, 1.3, .8, .1, .30), (-6.6, -5.6, 1.2, .9, .6, .28), (7.0, .9, 1.1, .8, -.5, .26), (1.3, -5.0, 1.0, .7, .2, .28)]


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def field(x, y, size, seed):
    """Smooth random values over the land, in a grid that is turned differently for every seed."""
    c, s = np.cos(1.7 * seed + .5), np.sin(1.7 * seed + .5)
    return noise(np.stack([c * x - s * y, s * x + c * y, 0 * x + .37 * seed], -1).reshape(-1, 3), size, seed).reshape(np.shape(x))


@cache
def course(n):
    """Middle line of a channel, its direction and how much it bends to the left (1/m)."""
    line = curve([(x, y, 0) for x, y in CHANNELS[n][2]], .06)[0][:, :2]
    ahead = np.gradient(line, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1)[:, None]
    turn = np.gradient(np.unwrap(np.arctan2(ahead[:, 1], ahead[:, 0]))) / .06
    wide = np.hanning(19)
    return line, ahead, np.convolve(turn, wide / wide.sum(), "same")


def beside(n, x, y):
    """(distance to the left of the middle line, bend there) of channel n. Far away the distance is only rough."""
    line, ahead, bend = (a.astype(np.float32) for a in course(n))
    places = np.stack([np.ravel(x), np.ravel(y)], 1).astype(np.float32)
    off, bends = np.full(len(places), 9.0), np.zeros(len(places))
    rough = np.concatenate([((some[:, None] - line[::12]) ** 2).sum(-1).min(1) for some in np.array_split(places, len(places) // 40000 + 1)])
    for some in np.array_split(np.flatnonzero(rough < 4), (rough < 4).sum() // 10000 + 1):
        way = places[some, None] - line
        near = (way**2).sum(-1).argmin(1)
        way = way[np.arange(len(near)), near]
        side = ahead[near, 0] * way[:, 1] - ahead[near, 1] * way[:, 0]
        off[some], bends[some] = np.hypot(*way.T) * np.where(side < 0, -1, 1), bend[near]
    return off.reshape(np.shape(x)), bends.reshape(np.shape(x))


@cache
def riffles(n):
    """Shallow, stony places of channel n, every one or two metres: (index on the middle line, side of its gravel bar)."""
    inside = np.flatnonzero((np.abs(course(n)[0]) < HALF - .5).all(1))
    rng, middle, out = np.random.default_rng(210 + n), inside[0] + 15, []
    while middle < inside[-1]:
        out.append((int(middle), int(rng.choice([-1, 1]))))
        middle += rng.integers(20, 36)  # steps of 6 cm
    return out


def with_bars(ground, n, x, y):
    """Gravel bars in channel n: they reach almost up to the surface on one side, the other side stays deep."""
    (half, _, _), (line, ahead, _) = CHANNELS[n], course(n)
    for at, side in riffles(n):
        (px, py), (ax, ay) = line[at] + side * .4 * half * np.array([-ahead[at, 1], ahead[at, 0]]), ahead[at]
        along, across = ((x - px) * ax + (y - py) * ay) / .5, ((y - py) * ax - (x - px) * ay) / (.62 * half)
        bar = smooth(1.5 * (1 - along**2 - across**2))
        ground = ground + bar * np.maximum(WATER_LEVEL - .045 - ground, 0)
    return ground


def pools(x, y):
    """(distance from the middle of the nearest pool in pool radii, its depth). The shore is close to 1."""
    nearest, depth = np.full(np.shape(x), 9.0), np.zeros(np.shape(x))
    for n, (px, py, a, b, turn, deep) in enumerate(POOLS):
        u, v = (x - px) * np.cos(turn) + (y - py) * np.sin(turn), (y - py) * np.cos(turn) - (x - px) * np.sin(turn)
        r = np.hypot(u / a, v / b) * (1 + .16 * field(x, y, .9, 40 + n) + .06 * field(x, y, .3, 60))
        depth = np.where(r < nearest, deep, depth)
        nearest = np.minimum(nearest, r)
    return nearest, depth


def bare_land(x, y):
    """(height without sediment, distance from the nearest channel in its half widths), for any place near or far."""
    low = .050 * field(x, y, 1.5, 11) + .036 * field(x, y, .62, 12) + .016 * field(x, y, .21, 13) + .003 * field(x, y, .06, 14)
    island = smooth((field(x, y, 3.6, 15) + .55 * field(x, y, 1.5, 16) + .2 * field(x, y, .6, 19) - .22) / .6)
    ground = WATER_LEVEL - .030 + low + .25 * island
    r, deep = pools(x, y)
    basin = smooth((1.08 - r) / .8)
    ground = ground * (1 - basin) + (WATER_LEVEL - deep * (1 + .12 * field(x, y, .8, 17)) + .3 * low) * basin
    # More pools further out, where nobody has placed any.
    wild = smooth((np.maximum(np.abs(x) - HALF[0], np.abs(y) - HALF[1]) + .5) / 2) * smooth((field(x, y, 6.0, 18) - .22) / .3)
    ground = ground * (1 - wild) + (WATER_LEVEL - .3 + low) * wild
    nearest = np.full(np.shape(x), 9.0)
    for n, (half, depth, _) in enumerate(CHANNELS):
        off, bend = beside(n, x, y)
        t = np.abs(off) / half
        # In a bend the water digs at the outer bank, which gets steep, and leaves a flat bar on the inner one.
        outside = np.clip(-bend * np.sign(off), -1.2, 1.2) / 1.2
        bed = WATER_LEVEL - depth * (1 - np.minimum(t, 1) ** 2.4) * (1 + .7 * outside * np.minimum(t, 1)) * (1 + .3 * field(x, y, .8, 20 + n))
        bank = WATER_LEVEL + (t - 1) * half * np.where(outside > 0, .3 + .8 * outside, .28 + .18 * outside)
        ground = np.minimum(ground, np.where(t < 1, bed, bank) + .3 * low)
        nearest = np.minimum(nearest, t)
    for n in range(len(CHANNELS)):  # after all of them are dug
        ground = with_bars(ground, n, x, y)
    return ground, nearest


def reeds(x, y, beside_channel=None):
    """How densely reeds may grow, 0 to 1: in wide stands, but not in the channels nor in the middle of the pools."""
    beside_channel = bare_land(x, y)[1] if beside_channel is None else beside_channel
    stand = smooth((field(x, y, 2.6, 31) + .4 * field(x, y, .8, 32) + .12) / .4)
    return stand * smooth((beside_channel - 1.1) / .5) * smooth((pools(x, y)[0] - .72) / .3)


def grid(cell=CELL):
    return np.meshgrid(*(np.linspace(-h, h, round(2 * h / cell) + 1) for h in HALF))


def look(values, x, y):
    """Value of a map at any place, between its grid points."""
    size = 2 * HALF[0] / (values.shape[1] - 1)
    u = np.clip((x + HALF[0]) / size, 0, values.shape[1] - 1.001)
    v = np.clip((y + HALF[1]) / size, 0, values.shape[0] - 1.001)
    i, j = u.astype(int), v.astype(int)
    u, v = u - i, v - j
    return ((1 - v) * ((1 - u) * values[j, i] + u * values[j, i + 1])
            + v * ((1 - u) * values[j + 1, i] + u * values[j + 1, i + 1]))


@cache
def stones():
    """(x, y, half axes) of the boulders. Those in a channel part the water.

    Twenty were placed by hand. The others lie in riffles, where the flood has left a group of them: large ones on the
    gravel bar and at the banks, where they reach out of the water, and smaller ones all over the bed.
    """
    placed = [(-7.0, 2.05, (.10, .08, .10)), (-3.95, 1.75, (.09, .11, .11)), (.55, -.62, (.13, .10, .08)), (-.9, .45, (.08, .07, .06)),
            (3.05, 2.2, (.08, .07, .08)), (4.75, -1.65, (.10, .12, .12)), (-4.1, -3.3, (.09, .08, .09)), (1.35, 1.5, (.19, .15, .12)),
            (-1.9, -1.2, (.16, .20, .12)), (6.0, 2.95, (.08, .09, .08)), (7.9, -2.75, (.11, .09, .12)), (-5.7, -.6, (.12, .09, .08)),
            # along the shore of the pool in the middle
            (.17, -.9, (.15, .12, .17)), (-1.08, -.33, (.12, .15, .15)), (.62, .83, (.13, .10, .14)), (1.02, .46, (.16, .20, .22)),
            (1.25, .35, (.07, .06, .08)), (1.44, -1.02, (.17, .14, .20)), (1.30, -.80, (.07, .08, .07)), (2.41, .01, (.11, .13, .13))]
    rng = np.random.default_rng(21)
    for n, (half, _, _) in enumerate(CHANNELS):
        line, ahead, _ = course(n)
        for middle, side in riffles(n):
            for k in range(rng.integers(10, 15)):
                if k < 3:  # on the gravel bar
                    size, off, away = rng.uniform(.10, .19) * (half / .4) ** .5, side * rng.uniform(.15, .8) * half, 4
                elif k == 3:  # at the other bank
                    size, off, away = rng.uniform(.32, .62) * half, -side * rng.uniform(.85, 1.05) * half, 8
                else:
                    size, off, away = rng.uniform(.03, .085), rng.uniform(-.8, .8) * half, 8
                at = np.clip(round(middle + rng.normal(0, away)), 0, len(line) - 1)
                x, y = line[at] + off * np.array([-ahead[at, 1], ahead[at, 0]])
                # Water and animals need a gap to pass.
                if all(np.hypot(x - px, y - py) > 1.05 * (size + max(axes[:2])) + .03 for px, py, axes in placed):
                    placed.append((round(float(x), 3), round(float(y), 3), tuple(np.round(size * rng.uniform((.8, .8, .8), (1.15, 1.15, 1.25)), 3).tolist())))
    return placed


def with_stones(ground, x, y):
    for sx, sy, (a, b, c) in stones():
        inside = np.clip(1 - ((x - sx) / a) ** 2 - ((y - sy) / b) ** 2, 0, None)
        foot = look(ground, np.array(sx), np.array(sy))
        ground = np.maximum(ground, np.where(inside > 0, foot + c * (np.sqrt(inside) - .35), -9))
    return ground


# ---------------------------------------------------------------- water and what it carries

def flow(ground, rough=0, level=None, rise=0.0):
    """Water (m3/s) through the sides of all cells to the right and upwards, and the height of its surface.

    Slow water follows the slope of its surface. Deep water has less friction, reeds (rough) add some.
    The surface comes from conjugate gradients: what flows into a cell must flow out again.
    """
    deep = np.clip(WATER_LEVEL + rise - ground, 0, None)
    ease = np.where(deep > .004, deep, 0) ** 2.5 / (1 + 7 * rough)
    right = 2 * ease[:, 1:] * ease[:, :-1] / (ease[:, 1:] + ease[:, :-1] + 1e-12)
    up = 2 * ease[1:] * ease[:-1] / (ease[1:] + ease[:-1] + 1e-12)
    source, drain = np.zeros(ground.shape), np.zeros(ground.shape)
    source[:, 0] = DISCHARGE * ease[:, 0] / ease[:, 0].sum()
    drain[:, -1] = ease[:, -1] * 4
    total = drain + 1e-9
    total[:, 1:] += right
    total[:, :-1] += right
    total[1:] += up
    total[:-1] += up

    def apply(s):
        out = total * s
        out[:, 1:] -= right * s[:, :-1]
        out[:, :-1] -= right * s[:, 1:]
        out[1:] -= up * s[:-1]
        out[:-1] -= up * s[1:]
        return out

    s = np.zeros(ground.shape) if level is None else level.copy()
    rest = source - apply(s)
    step = z = rest / total
    power = (rest * z).sum()
    for _ in range(6000):
        pushed = apply(step)
        far = power / (step * pushed).sum()
        s += far * step
        rest = rest - far * pushed
        if np.abs(rest).max() < 1e-6 * DISCHARGE:
            break
        z = rest / total
        power, old = (rest * z).sum(), power
        step = z + power / old * step
    return right * (s[:, :-1] - s[:, 1:]), up * (s[:-1] - s[1:]), s


def speeds(ground, right, up, rise=0.0):
    """Speed of the water (m/s) in the middle of every cell."""
    deep = np.maximum(WATER_LEVEL + rise - ground, .03) * COARSE
    x = np.pad(right, ((0, 0), (1, 1)), "edge")
    y = np.pad(up, ((1, 1), (0, 0)))
    return (x[:, 1:] + x[:, :-1]) / 2 / deep, (y[1:] + y[:-1]) / 2 / deep


def settle(right, up, speed, stops, sinks, amount=None):
    """Where grains settle and how many are still in the water: the flood brings them in, slower water lets them go."""
    right, up = FLOOD * right, FLOOD * up
    falls = sinks * COARSE**2 * np.clip(1 - (FLOOD * speed / stops) ** 2, 0, 1)
    leaving = falls + 1e-12
    leaving[:, :-1] += np.maximum(right, 0)
    leaving[:, 1:] += np.maximum(-right, 0)
    leaving[:-1] += np.maximum(up, 0)
    leaving[1:] += np.maximum(-up, 0)
    leaving[:, -1] += np.maximum(right[:, -1], 0)
    inlet, first = np.abs(right[:, 0]), amount is None
    amount = np.zeros(speed.shape) if first else amount
    for _ in range(800 if first else 200):  # one cell further each time
        coming = np.zeros(speed.shape)
        coming[:, 1:] += np.maximum(right, 0) * amount[:, :-1]
        coming[:, :-1] += np.maximum(-right, 0) * amount[:, 1:]
        coming[1:] += np.maximum(up, 0) * amount[:-1]
        coming[:-1] += np.maximum(-up, 0) * amount[1:]
        coming[:, 0] += inlet
        amount = coming / leaving
    return falls * amount, amount


def spread(heap):
    """Loose sediment slides down a little."""
    p = np.pad(heap, 1, "edge")
    return .5 * heap + .125 * (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1])


@kept("landscape", "sculpt", "body")
def river():
    """The finished ground and everything that depends on the water, as maps."""
    x, y = grid(COARSE)
    start, channel = bare_land(x, y)
    rough = reeds(x, y, channel)
    sand, silt, level, clouds = np.zeros(x.shape), np.zeros(x.shape), None, [None, None]
    calm = smooth((HALF[0] - .3 - np.abs(x)) / .5)  # no steps at the edge of the world
    for _ in range(ROUNDS):
        ground = start + sand + silt
        solid = with_stones(ground, x, y)
        right, up, level = flow(solid, rough, level, RISE)
        speed = np.hypot(*speeds(solid, right, up, RISE))
        room = np.clip((WATER_LEVEL + RISE - .012 - ground) / .03, 0, 1) * calm
        for n, (heap, stops, sinks, supply) in enumerate(((sand, SAND_STOPS, SAND_SINKS, SAND), (silt, SILT_STOPS, SILT_SINKS, SILT))):
            new, clouds[n] = settle(right, up, speed, stops, sinks, clouds[n])
            heap += supply / ROUNDS * new / new.sum() / COARSE**2 * room
        sand, silt = spread(sand), spread(silt)
    ground = start + sand + silt
    solid = with_stones(ground, x, y)
    right, up, level = flow(solid, rough, level)
    vx, vy = speeds(solid, right, up)

    fx, fy = grid()
    fine = bare_land(fx, fy)[0] + look(sand + silt, fx, fy)
    sandy = smooth(look(sand, fx, fy) / .012)
    # The current draws ripples into the sand, across its own direction.
    across = .8 * fx - .6 * fy + .035 * field(fx, fy, .3, 21)
    wet = smooth((WATER_LEVEL - fine) / .03)
    fine = fine + .0022 * sandy * wet * np.sin(2 * np.pi * across / .09)
    return {"ground": fine, "sand": sand, "silt": silt, "flow_x": vx, "flow_y": vy, "cloudy": clouds[1],
            "shore": shore(look(fine, x, y)), "reeds": rough, "channel": channel}


def shore(ground, most=1.8):
    """Distance to the edge of the water (m), at the most 1.8: positive on land, negative in the water."""
    wet = ground < WATER_LEVEL

    def far_from(there):
        reach = int(most / COARSE)
        line = np.where(there, 0.0, reach)
        for _ in range(reach):  # along the rows
            line[:, 1:] = np.minimum(line[:, 1:], line[:, :-1] + 1)
            line[:, :-1] = np.minimum(line[:, :-1], line[:, 1:] + 1)
            if _ > 2 and _ % 8 == 0 and (np.diff(line, axis=1) <= 1).all():
                break
        wide = np.pad(line, ((reach, reach), (0, 0)), constant_values=reach)
        out = np.full(line.shape, float(reach * reach))
        for k in range(-reach, reach + 1):  # then across them
            out = np.minimum(out, wide[reach + k:reach + k + len(line)] ** 2 + k * k)
        return np.sqrt(out) * COARSE
    return np.where(wet, -far_from(~wet), far_from(wet))


def ground():
    return river()["ground"]


def current(x, y, z):
    """Speed of the water (m/s) at a place under water. It is slower close to the ground."""
    maps = river()
    floor = look(maps["ground"], x, y)
    part = np.clip((z - floor) / (.3 * np.maximum(WATER_LEVEL - floor, .02)), .25, 1) * (floor < WATER_LEVEL)
    return look(maps["flow_x"], x, y) * part, look(maps["flow_y"], x, y) * part
