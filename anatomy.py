"""The visible animal: skin, skeleton, muscles, vessels, organs and nerves as surfaces that bend.

Nothing here has mass. The physics is in body.py; these surfaces follow its moving parts.
Lengths in mm in the resting animal: x forward from the snout (so the tail tip is at -200),
y to the left, z up. Bones, muscles, vessels and nerves are arranged after Francis (1934), outline and
colours after the ribbed newt. Exact sizes and curves are drawn by eye. See ANATOMY.md.
"""
import io
from functools import cache

import numpy as np
from PIL import Image

from body import LEGS
from muscles import both_sides
from outline import LINK, LINKS, outline
from sculpt import ball, cone, curve, grains, noise, normals, rod, sculpt, skn, slab, tube

L = LINK * 1000
BODIES = [f"link{i}" for i in range(LINKS)] + ["jaw", "hyoid"]
ORIGIN = {f"link{i}": np.array([-i * L, 0, 0]) for i in range(LINKS)}
ORIGIN |= {"jaw": np.array([-17, 0, -1.5]), "hyoid": np.array([-14, 0, -4])}
for _leg in LEGS:
    _side = 1 if _leg.endswith("left") else -1
    _root = np.array([-34.2, 8 * _side, -2]) if _leg.startswith("front") else np.array([-4 * L - 8, 8 * _side, -2])
    ORIGIN |= {_leg: _root, f"{_leg}_lower": _root + [0, 13 * _side, 1],
               f"{_leg}_foot": _root + [0, 18 * _side, -11]}
    BODIES += [_leg, f"{_leg}_lower", f"{_leg}_foot"]
NUMBER = {name: k for k, name in enumerate(BODIES)}
SIDES = (("left", 1), ("right", -1))
HIP = 4 * L + 8


def flip(points, side):
    return np.asarray(points, float) * [1, side, 1]


def wide(x):
    return outline(-np.asarray(x, float))


# ---------------------------------------------------------------- how surfaces hold on to the body

def on_spine(points):
    """Weights that blend between the two nearest links."""
    weights = np.zeros((len(points), len(BODIES)))
    place = np.clip(-points[:, 0] / L - 0.5, 0, LINKS - 1)
    for i in range(LINKS):
        weights[:, i] = np.clip(1 - np.abs(place - i), 0, 1)
    return weights


def on(body):
    def weights(points):
        out = np.zeros((len(points), len(BODIES)))
        out[:, NUMBER[body]] = 1
        return out
    return weights


class Layer:
    """One skin: everything in it shares a colour and a material."""

    def __init__(self, group, rgba=(1, 1, 1, 1), material="wet"):
        self.group, self.rgba, self.material = group, rgba, material
        self.parts, self.count = [], 0

    def add(self, vertices, faces, weights=on_spine, uv=None):
        weights = weights(vertices) if callable(weights) else weights
        uv = np.zeros((len(vertices), 2)) if uv is None else uv
        self.parts.append((vertices, faces + self.count, uv, weights.astype(np.float32)))
        self.count += len(vertices)
        return self

    def clay(self, add, cut=(), weights=on_spine, cell=0.3, mirror=False):
        vertices, faces = sculpt(add, cut, cell)
        self.add(vertices, faces, weights)
        if mirror:
            self.add(vertices * [1, -1, 1], faces[:, ::-1], weights)
        return self

    def line(self, points, radii, step=1.2, sides=7, bodies=None, side=1):
        """A tube through the points. bodies names the body part that holds each point."""
        center, place = curve(flip(points, side), step)
        radii = np.broadcast_to(np.asarray(radii, float), len(points))
        vertices, faces, uv = tube(center, np.interp(place, np.arange(len(points)), radii), sides=sides)
        ring = np.append(np.repeat(np.arange(len(center)), sides + 1), [0, len(center) - 1])
        self.add(vertices, faces, held(center, place, bodies)[ring], uv)
        return self

    def pack(self):
        vertices, faces, uv, weights = (np.concatenate(p) for p in zip(*self.parts))
        if self.group:
            vertices = tuck_in(vertices, .4 if self.group == 1 else 0)
        origins = np.array([ORIGIN[b] for b in BODIES])
        return {"skn": skn(vertices, faces, uv, weights, BODIES, origins), "group": self.group,
                "rgba": self.rgba, "material": self.material, "vertices": vertices, "faces": faces}


def held(center, place, bodies):
    spine = on_spine(center)
    if bodies is None:
        return spine
    weights = np.zeros_like(spine)
    for n, body in enumerate(bodies):
        near = np.clip(1 - np.abs(place - n), 0, 1)[:, None]
        weights += near * (spine if body is None else on(body)(center))
    return weights


# ---------------------------------------------------------------- limbs

# Angle of each digit (0 points away from the body, 90 forward), its length and its number of phalanges.
# The scan of Francis reads 1.2.3.2 for the hand and "?.2.3.3.2" for the foot; the first toe is assumed to have 1.
DIGITS = {"front": [(60, 5.4, 1), (24, 7.9, 2), (-9, 8.8, 3), (-44, 6.6, 2)],
          "hind": [(68, 5.0, 1), (36, 7.6, 2), (9, 9.4, 3), (-18, 9.2, 3), (-50, 6.6, 2)]}


def digit(leg, n):
    """Points along a finger, from the wrist to the tip, slightly arched."""
    kind, side = leg.split("_")
    angle, length, _ = DIGITS[kind][n]
    out = np.array([np.sin(np.radians(angle)), np.cos(np.radians(angle)), 0])
    t = np.linspace(0, 1, 5)[:, None]
    path = [0, 1.2, 0.3] + out * (0.8 + t * length) + [0, 0, 1] * (0.5 * np.sin(np.pi * t) - 0.9 * t)
    return flip(path, 1 if side == "left" else -1) + ORIGIN[f"{leg}_foot"]


def leg_points(leg):
    return ORIGIN[leg], ORIGIN[f"{leg}_lower"], ORIGIN[f"{leg}_foot"]


def in_leg(leg, points):
    """Points given in the frame of the upper leg, for the left side."""
    return flip(points, 1 if leg.endswith("left") else -1) + ORIGIN[leg]


def on_leg(leg):
    """Weights along the limb that blend at elbow or knee and at the ankle."""
    root, knee, ankle = leg_points(leg)

    def weights(points):
        def beyond(joint, before, after, soft):
            a, b = (joint - before) / np.linalg.norm(joint - before), (after - joint) / np.linalg.norm(after - joint)
            return np.clip(0.5 + (points - joint) @ ((a + b) / np.linalg.norm(a + b)) / (2 * soft), 0, 1)

        out = np.zeros((len(points), len(BODIES)))
        lower = beyond(knee, root, ankle, 1.8)
        foot = beyond(ankle, knee, ankle + [0, 3 * np.sign(root[1]), 0], 0.9) * (lower > 0.99)
        out[:, NUMBER[leg]] = 1 - lower
        out[:, NUMBER[f"{leg}_lower"]] = lower * (1 - foot)
        out[:, NUMBER[f"{leg}_foot"]] = lower * foot
        return out
    return weights


# ---------------------------------------------------------------- spine: 1 neck, 14 trunk, 1 hip, 24 tail vertebrae

def _vertebrae():
    trunk = np.linspace(-23.2, -HIP, 16)
    lengths = np.linspace(4.9, 2.7, 24)
    lengths *= (194 - HIP - 2.4) / lengths.sum()
    tail = -HIP - 2.4 - np.cumsum(lengths) + lengths / 2
    return np.concatenate([trunk, tail]), np.concatenate([np.full(16, (HIP - 23.2) / 15), lengths])


VERTEBRAE, VERTEBRA_LENGTH = _vertebrae()


def cord_height(x):
    return np.interp(-np.asarray(x, float), [0, 18, 30, 95, 150, 200], [2.0, 2.2, 3.8, 3.8, 1.6, 0.3])


def rib(n):
    """From the vertebra out, back and down to the flank. The tip lies under an orange wart."""
    x, z = VERTEBRAE[n], cord_height(VERTEBRAE[n])
    w = wide(x - 4.6)[0]
    short = 0.72 if n in (1, 2) else 1 - 0.25 * max(n - 10, 0) / 4  # shoulder blades cover the first ribs
    return np.array([(x - 1.0, 2.2, z - .6), (x - 2.0, .45 * w, z - .2), (x - 3.4, .74 * w * short, z - 1.0),
                     (x - 4.8, .92 * w * short, z - 2.4)])


def skeleton():
    bone, soft = Layer(4, (.93, .89, .78, 1), "bone"), Layer(4, (.70, .80, .84, 1), "bone")
    cell = 0.2
    body = [cone((2.2, 0, -1.7), (0, 0, -1.7), 1.0, .62, .3), cone((0, 0, -1.7), (-2.2, 0, -1.7), .62, 1.0, .3)]
    arch = [cone((1.5, 0, .1), (-1.9, 0, .1), 1.25, 1.3, .3)]
    wings = [ball((x, y, z), (1.0, .62, .28), .3) for x, z in ((1.9, .2), (-1.9, .6)) for y in (-1.25, 1.25)]
    canal = [cone((4, 0, 0), (-4, 0, 0), .78, .78, .1)]
    sides = [part for y in (-1, 1) for z in (-.95, -.25)
             for part in rod([(.2, y * .9, z), (-1.0, y * 2.5, z)], (.42, .32))]
    trunk = sculpt([*body, *arch, *wings, *sides, *rod([(1.6, 0, 1.3), (-1.4, 0, 1.6)], (.3, .4))], canal, cell)
    low = [part for y in (-.55, .55) for part in rod([(-.6, y, -2.2), (-.9, 0, -3.6)], .28)]
    tail = sculpt([*body, *arch, *wings, *rod([(.2, y, -1.2) for y in (-1.6, 1.6)], .32),
                   *rod([(.8, 0, 1.2), (-1.0, 0, 2.6), (-1.6, 0, 4.4)], (.42, .34, .2)), *low,
                   *rod([(-.9, 0, -3.5), (-1.7, 0, -5.6)], (.34, .2))], canal, cell)
    for n, (x, length) in enumerate(zip(VERTEBRAE, VERTEBRA_LENGTH)):
        vertices, faces = trunk if n < 17 else tail
        height = wide(x)[1]
        thick = 1 if n < 17 else np.interp(x, [-194, -105], [.3, .95])
        tall = 1 if n < 17 else min(height / 9.0, 1.1) * np.interp(x, [-194, -110], [.65, 1])
        bone.add(vertices * [length / 4.95, thick, tall] + [x, 0, cord_height(x)], faces)
    for side in (1, -1):
        for n in range(1, 16):
            path = rib(n) if n < 15 else [(-HIP, 2.2, 3), (-HIP - .6, 3.8, 3), (-HIP - 1, 5.2, 2.8)]
            bone.line(path, (.55, .42, .36, .1) if n < 15 else (.9, .8, .7), .8, 7, side=side)
            if n < 6:  # a small spine points up and back from the bend
                bend = np.array(rib(n)[2])
                bone.line([bend, bend + [-1.4, .3, .8]], (.3, .06), .6, 6, side=side)

    skull(bone, soft)
    for leg in LEGS:
        limb_bones(bone, soft, leg)
    girdles(bone, soft)
    return {"bone": bone, "cartilage": soft}


JAW_LINE = np.array([(-1.3, 0), (-1.7, 2.4), (-3.4, 5.2), (-7, 8.0), (-11, 9.3), (-14.5, 9.8)])


def skull(bone, soft):
    head = on("link0")

    def both(*parts, cut=(), weights=head, cell=.2):
        bone.clay(parts, cut, weights, cell, mirror=True)

    arch = [(x, y, -.5) for x, y in JAW_LINE]
    arch[0] = (-1.3, .25, -.5)
    both(*rod(arch[:3], (.55, .6, .5)), *rod([(-1.5, .7, -.2), (-3, .9, 1.7), (-5.2, 1.1, 2.6)], (.45, .4, .3)))  # premaxilla
    both(*rod([(-3.7, 5.5, -.5), *arch[3:]], (.55, .6, .45, .25)), ball((-5.4, 5.7, .9), (2.2, .7, 1.4), .6))  # maxilla
    # The skull roof: plates that meet in fine seams.
    both(slab((-4.7, 2.1, 2.05), (1.75, 1.25, .32), .8), ball((-4.6, 3.3, 1.6), (1.6, .9, .5), .8))  # nasal
    both(slab((-7.6, 3.75, 2.35), (1.6, .75, .33), .6), ball((-6.6, 4.6, 1.7), (1.2, .7, .6), .8))  # prefrontal
    both(slab((-9.7, 1.5, 2.75), (3.1, 1.42, .36), .5), ball((-10, 2.9, 1.8), (3.0, .32, 1.1), .5))  # frontal, side wall
    both(slab((-16.2, 1.85, 2.85), (3.25, 1.78, .4), .6), ball((-15, 3.3, 1.9), (2.6, .5, 1.0), .6))  # parietal
    both(*rod([(-17.2, 3.8, 2.7), (-17.5, 6.6, 2.4), (-17.4, 9.3, .5)], (.6, .62, .6)),
         *rod([(-10.6, 3.3, 2.9), (-14, 5.1, 3.0), (-17.2, 5.6, 2.6)], (.35, .38, .4), .5))  # squamosal with its arch
    both(*rod([(-17.3, 8.6, .4), (-16.9, 9.7, -1.1)], (.7, .75)))  # quadrate
    both(ball((-19.3, 3.1, 1.3), (2.3, 2.4, 1.7), .5), ball((-21.0, 1.5, 1.2), (1.1, .9, .9), .5),
         cut=[cone((-26, 0, 2.2), (-15, 0, 2.2), 1.1, 1.1, .2)])  # ear capsule and occiput
    bone.clay([ball((-12.4, 0, .1), (8.2, 2.0, .32))], (), head, .2)  # parasphenoid
    both(ball((-5.6, 2.2, -.2), (2.5, 1.9, .3)), *rod([(-6.5, 2.2, -.3), (-15, 1.9, -.3)], (.35, .2)))  # vomer
    both(*rod([(-16.6, 8.2, -.4), (-14.6, 5.4, -.2), (-11.6, 6.6, -.2)], (.45, .5, .25)),
         *rod([(-14.6, 5.4, -.2), (-17.2, 3.4, .2)], (.5, .4)))  # pterygoid
    lower = [(x, y, -2.5) for x, y in JAW_LINE] + [(-17.6, 9.9, -2.0)]
    lower[0] = (-1.3, .2, -2.5)
    both(*rod(lower, (.6, .62, .7, .8, .8, .75, .6)), *rod([(-9, 7.9, -2.2), (-13.6, 8.7, -1.4), (-17, 9.4, -1.9)],
         (.4, .6, .6)), weights=on("jaw"))  # dentary and prearticular
    # Teeth: single row on both jaws, one long row on each side of the palate.
    edge, _ = curve([(*p, 0) for p in JAW_LINE], .33)
    palate, _ = curve([(-6, 2.2, 0), (-10, 2.0, 0), (-15, 1.9, 0)], .45)
    for side in (1, -1):
        for row, z, tip, part in ((edge[1:-6], -.95, -1.55, "link0"), (edge[1:-8] * [1, .97, 1], -1.95, -1.4, "jaw"),
                                  (palate, -.5, -1.0, "link0")):
            for x, y, _ in row:
                v, f, _ = tube([(x, side * y, z), (x, side * y * .985, tip)], [.15, .03], sides=5)
                bone.add(v, f, on(part))
    # Tongue skeleton: copula, two horns on each side, and the small bone in front of the heart.
    tongue = on("hyoid")
    soft.clay(rod([(-8, 0, -3.7), (-15, 0, -3.7)], (.5, .55)), (), tongue, .2)
    for horn in (rod([(-7.5, 1.6, -3.5), (-11, 4.4, -3.7), (-15, 6.6, -3.2), (-17.6, 7.8, -2)], (.75, .6, .42, .35)),
                 rod([(-13.4, .4, -3.8), (-17.5, 4, -3.8), (-22.5, 7.2, -1.6)], (.4, .42, .28)),
                 rod([(-15, .4, -3.8), (-19.3, 4.8, -3.6)], (.32, .3))):
        soft.clay(horn, (), tongue, .2, mirror=True)
    bone.clay(rod([(-19.5, -1.4, -4.6), (-19.2, 0, -4.7), (-19.5, 1.4, -4.6)], (.3, .4, .3)), (), tongue, .2)


def long_bone(a, b, thin, ends):
    """Dumb-bell: thick ends, slender shaft."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return rod([a, a + .22 * (b - a), a + .75 * (b - a), b], (ends, thin, thin, ends), .5)


def limb_bones(bone, soft, leg):
    side = 1 if leg.endswith("left") else -1
    front = leg.startswith("front")
    upper, lower, foot = on(leg), on(f"{leg}_lower"), on(f"{leg}_foot")
    crest = rod([(1.0, 2.2, -.4), (1.7, 3.6, -.9), (.7, 6, -.3)], (.5, .55, .3))
    shift = [((p[0] + ORIGIN[leg] * [1, side, 1]), p[1] + ORIGIN[leg] * [1, side, 1],
              (lambda q, f=p[2]: f(q - ORIGIN[leg] * [1, side, 1])), p[3]) for p in crest]
    root, knee, ankle = (p * [1, side, 1] for p in leg_points(leg))

    def add(layer, parts, weights, cell=.2):
        v, f = sculpt(parts, (), cell)
        layer.add(v * [1, side, 1], f if side == 1 else f[:, ::-1], weights)

    add(bone, long_bone(root + [0, .8, 0], knee - [0, .9, .1], .72, 1.25) + shift, upper)
    for x, size in ((.95, .95), (-.95, .85 if front else 1.0)):
        add(bone, long_bone(knee + [x, .3, -1.3], ankle + [x * 1.1, -.5, 1.7], .48, size * .85), lower)
    if front:
        add(bone, rod([knee + [-.9, .6, -.8], knee + [-1.0, 1.2, .1]], (.6, .5)), lower)  # elbow tip of the ulna
    for x, y, z in [(1.5, -.2, .6), (0, -.1, .8), (-1.5, -.2, .6), (1.7, 1.1, .4), (.5, 1.2, .5), (-.7, 1.2, .5), (-1.8, 1.0, .4)]:
        soft.clay([ball(ankle * [1, side, 1] + [x, side * y, z], (.72, .66, .5))], (), foot, .2)
    for n, (_, length, phalanges) in enumerate(DIGITS[leg.split("_")[0]]):
        path, _ = curve(digit(leg, n), .1)
        cuts = np.linspace(.16, 1, phalanges + 2)
        for i in range(phalanges + 1):  # one metacarpal and the phalanges
            a, b = (path[int(c * (len(path) - 1))] for c in (cuts[i] + .015, cuts[i + 1] - .015))
            size = .5 - .07 * i
            v, f, _ = tube(*[np.array([a + t * (b - a) for t in (0, .12, .3, .7, .88, 1)]),
                             size * np.array([.55, 1, .6, .55, .9, .5])], sides=8)
            bone.add(v, f, foot)


def girdles(bone, soft):
    neck, hip = on("link1"), on("link4")
    bone.clay([ball((-34.4, 7.2, -.6), (1.7, .7, 1.6), .5), *rod([(-34.3, 7.3, 0), (-34.0, 7.3, 2.4)], (.8, .9), .5)],
              (), neck, .2, mirror=True)  # scapula
    soft.clay([ball((-34, 7.0, 4.2), (2.7, .45, 2.2))], (), neck, .25, mirror=True)  # its cartilage
    soft.clay([ball((-35, 3.6, -5.6), (4.2, 3.5, .4)), ball((-30, 4.4, -5.0), (3.2, 1.4, .35), .6),
               *rod([(-34.3, 6.9, -2), (-34.6, 5.6, -5.2)], (1.1, .7), .6)], (), neck, .25, mirror=True)  # coracoid
    soft.clay([ball((-40.5, 0, -6.2), (2.4, 2.2, .35))], (), neck, .25)  # sternum
    bone.clay([*rod([(-HIP, 6.4, -1.6), (-HIP - .8, 5.8, 1.2), (-HIP - 1.4, 5.0, 3.6)], (1.0, .7, .75)),
               ball((-HIP - 2.8, 2.4, -5.2), (3.4, 2.2, .5), .5),
               *rod([(-HIP, 6.1, -2.2), (-HIP - 1.2, 3.6, -5)], (1.0, .7), .6)], (), hip, .2, mirror=True)  # ilium, ischium
    soft.clay([ball((-HIP + 3.4, 2.2, -5.4), (3.2, 2.0, .4))], (), hip, .25, mirror=True)  # pubis
    soft.clay([*rod([(-HIP + 6, 0, -5.7), (-HIP + 11, 0, -6.2)], (.5, .4)),
               *[p for y in (-1, 1) for p in rod([(-HIP + 11, 0, -6.2), (-HIP + 15, y * 2.6, -6.3)], (.4, .5))]],
              (), hip, .25)  # ypsiloid cartilage


# ---------------------------------------------------------------- muscles

# Half widths at origin, belly and insertion, half thickness (mm), and the direction in which the muscle is broad.
ALONG, ACROSS, UP = (1, 0, 0), (0, 1, 0), (0, 0, 1)
SHAPE = {
    "levator_mandibulae": (2.0, 2.0, 1.0, 1.0, ALONG), "depressor_mandibulae": (1.7, 1.6, .7, .9, UP),
    "intermandibularis": (4.5, 4.5, 4.0, .3, ALONG), "genio_hyoideus": (.8, 1.1, .7, .5, ACROSS),
    "rectus_cervicis": (1.4, 1.5, .9, .5, ACROSS),
    "procoraco_humeralis": (2.0, 1.8, .7, .8, ALONG), "dorsalis_scapulae": (2.4, 2.0, .7, .7, ALONG),
    "latissimus_dorsi": (4.6, 2.6, .6, .55, ALONG), "pectoralis": (5.0, 3.4, .9, .7, ALONG),
    "pectoralis_abdominalis": (2.4, 1.8, .6, .6, ACROSS),
    "supracoracoideus": (3.4, 2.6, .8, .8, ALONG), "coraco_brachialis": (1.0, 1.1, .5, .7, ALONG),
    "subcoracoscapularis": (1.4, 1.3, .6, .6, ALONG), "coraco_radialis": (1.2, 1.1, .4, .6, ALONG),
    "ischio_femoralis": (1.1, 1.2, .7, .6, ALONG),
    "anconaeus": (1.1, 1.7, .6, 1.0, ALONG), "humero_antibrachialis": (.9, 1.3, .5, .9, ALONG),
    "finger_flexor": (.8, 1.3, .7, .6, ALONG), "finger_extensor": (.8, 1.3, .8, .6, ALONG),
    "pifi": (1.6, 1.8, .7, .9, ALONG), "caudofemoralis": (.8, 1.4, .5, 1.0, UP),
    "iliofemoralis": (1.3, 1.2, .6, .6, ALONG), "pife": (3.6, 2.6, .9, .9, ALONG),
    "iliotibialis": (1.2, 1.6, .5, .9, ALONG), "iliofibularis": (.5, .7, .35, .5, ALONG),
    "pubo_ischio_tibialis": (2.6, 1.9, .6, .6, ALONG), "ischio_flexorius": (1.0, .9, .4, .5, ALONG),
    "toe_flexor": (.8, 1.3, .7, .6, ALONG), "toe_extensor": (.8, 1.4, .8, .6, ALONG),
    "neck_dorsal": (1.6, 2.2, 2.4, 1.6, UP), "neck_ventral": (1.2, 1.6, 1.8, .9, UP),
}


def muscles():
    """One layer for each muscle, in the order of the actuators."""
    layers = []
    for side, muscle, points in both_sides():
        sign = 1 if side == "left" else -1
        kind = muscle.name.rstrip("0123456789").rstrip("_")
        layer = Layer(1, (.5, .45, .45, 1), "fibre" if kind in SHAPE else "myomere")
        world = np.array([ORIGIN[body] + np.array([x, y, z]) for body, x, y, z in points])
        if kind in SHAPE:
            a, b, c, thick, broad = SHAPE[kind]
            thick *= 1.5 if muscle.region.endswith("limbs") else 1
            center, place = curve(world, .7)
            t = place / place[-1]
            width = np.where(t < .5, a + (b - a) * np.sin(np.pi * t), c + (b - c) * np.sin(np.pi * t))
            ends = np.clip(np.minimum(t, 1 - t) * 9 + .25, 0, 1)
            v, f, uv = tube(center, width * ends**.5, thick * (.45 + .55 * np.sin(np.pi * t)) * ends**.5, broad, 14)
            ring = np.append(np.repeat(np.arange(len(center)), 15), [0, len(center) - 1])
            links = [body if not body.startswith("link") else None for body, *_ in points]
            layer.add(v, f, held(center, place, links)[ring], uv)
        else:
            layer.add(*body_wall(kind, world, sign))
        layers.append((f"{muscle.name}_{side}", layer))
    return layers


def body_wall(kind, world, sign):
    """Long muscles fill the space between skin and spine, from one link to the next."""
    x = np.linspace(world[0, 0], world[-1, 0], 26)
    w, h = np.array([wide(v) for v in x]).T
    tail = np.clip((-x - 100) / 15, 0, 1)
    if kind in ("dorsalis", "ventral_caudal"):
        up = 1 if kind == "dorsalis" else -1
        center = np.stack([x, sign * (.40 * w + .1 * w * tail), up * (.52 * h - .04 * h * tail) + .6 * (up > 0)], 1)
        v, f, uv = tube(center, .36 * h - .02 * h * tail, .34 * w + .08 * w * tail, UP, 18)
    elif kind == "rectus":
        center = np.stack([x, sign * .24 * w, -.86 * h], 1)
        v, f, uv = tube(center, .2 * w, np.full(26, .5), ACROSS, 14)
    else:  # oblique sheets, the outer one slopes down and back, the inner one down and forward
        outer = kind == "external_oblique"
        depth = .93 if outer else .84
        rows = np.linspace(np.radians(22), np.radians(-62), 15)
        slope = -1 if outer else 1
        grid = [[(a + slope * 6 * (np.radians(22) - angle), sign * d * b * np.cos(angle), d * c * np.sin(angle))
                 for angle in rows] for d in (depth, depth - .06) for a, b, c in zip(x, w, h)]
        v = np.array(grid).reshape(-1, 3)
        u = np.tile(np.repeat(np.linspace(0, 1, 26), 15), 2)
        uv = np.stack([u, np.tile(np.linspace(0, 1, 15), 52)], 1)
        a = (np.arange(25)[:, None] * 15 + np.arange(14)).ravel()
        f = np.concatenate([np.stack([a, a + 15, a + 1], 1), np.stack([a + 1, a + 15, a + 16], 1)])
        f = f if sign == 1 else f[:, ::-1]
        f = np.concatenate([f, f[:, ::-1] + 26 * 15])
    return v, f, on_spine, uv


# ---------------------------------------------------------------- blood

def vessels():
    """One layer for each blood pool, so that its colour can show the oxygen in it."""
    pools = {}

    def vessel(pool, points, radii, bodies=None, mirror=True, sides=7):
        layer = pools.setdefault(pool, Layer(3, (.8, .1, .1, 1), "wet"))
        for _, side in SIDES[: 2 if mirror else 1]:
            named = bodies and [b and b.replace("left", "left" if side == 1 else "right") for b in bodies]
            layer.line(points, radii, 1.2, sides, named, side)

    # Four arches on each side leave the heart: head, body, a small third one, lungs.
    vessel("aorta", [(-31, .3, -4.7), (-28, 2.2, -4.0), (-24, 4.4, -1.2), (-19, 4.2, .4), (-13, 3.6, .8), (-9, 4.6, 1.6)], (.5, .5, .48, .42, .35, .25))
    vessel("aorta", [(-22, 4.4, -.6), (-17, 6.5, -2.4), (-9, 6.2, -3.0), (-4, 3, -3.2)], (.34, .3, .24, .14))
    vessel("aorta", [(-31.4, .3, -4.6), (-29.5, 3.6, -3.4), (-30, 5.8, -.6), (-33, 3.6, 1.0), (-38, .1, .5)], (.62, .6, .58, .6, .62))
    vessel("aorta", [(-31.7, .4, -4.4), (-30.7, 4.0, -3.0), (-31.2, 5.4, -.6), (-33.6, 3.2, .8)], .22)
    vessel("lung_arch", [(-32, .5, -4.3), (-32.2, 4.0, -2.6), (-33, 5.6, .2), (-37, 6.4, 1.6), (-46, 6.9, 2.4), (-60, 6.9, 2.3), (-76, 5.4, 1.8)], (.5, .5, .5, .46, .4, .3, .12))
    vessel("left_atrium", [(-76, 3.6, 1.4), (-60, 3.9, .6), (-46, 3.6, .4), (-38, 1.6, -1.6), (-34.6, 1.4, -3)], (.14, .36, .46, .52, .55))
    aorta = [(-38, 0, .5), (-60, 0, .7), (-96, 0, .5), (-112, 0, -1.2), (-150, 0, -1.6), (-190, 0, -.8)]
    vessel("aorta", aorta, (.75, .72, .62, .45, .34, .1), mirror=False)
    vessel("tail", [(-190, 0, -1.4), (-150, 0, -2.7), (-112, 0, -2.3), (-103, 0, -.8)], (.12, .38, .5, .5), mirror=False)
    vessel("tail", [(-103, 0, -.8), (-99, 2.6, .2), (-90, 3.7, .7), (-80, 3.1, .8)], (.46, .42, .34, .16))
    vessel("brain", [(-8, 5.4, 1.4), (-14, 5.4, 1.2), (-20, 5.4, .4), (-28, 5.6, -1.6), (-34, 4.6, -2.8), (-37.5, 1.4, -2.8)], (.26, .4, .5, .55, .62, .7))
    vessel("brain", [(-5, 4.4, -3.6), (-12, 5.6, -3.8), (-22, 5.6, -3.4), (-34, 4.6, -2.8)], (.16, .28, .36, .4))
    vessel("kidneys", [(-97, .7, -.3), (-80, .6, -.4), (-62, .5, -.6)], (.4, .55, .7), mirror=False)
    vessel("liver", [(-62, .5, -.6), (-52, 0, -1.6), (-43, 0, -2.4), (-38, 0, -2.8)], (.75, .85, .95, 1.0), mirror=False)
    vessel("aorta", [(-62, 0, .5), (-64, .8, -1.4), (-68, .6, -3.0), (-78, .5, -3.6)], (.5, .45, .4, .2), mirror=False)
    vessel("aorta", [(-63, .4, -.6), (-60, 2.6, -1.0), (-54, 4.4, .6)], (.36, .3, .12), mirror=False)
    vessel("gut", [(-90, -.6, -3.0), (-78, -.5, -3.0), (-66, -1.4, -2.6), (-58, -2.0, -2.8), (-50, -2.4, -3.2)], (.25, .45, .6, .66, .6), mirror=False)
    for k in range(9):  # arcade to the gut
        x = -67 - 2.8 * k
        y = 3.6 * np.sin(1.1 * k)
        vessel("aorta", [(x + 1, .5, -3.4), (x, .5 * y, -4.2), (x - .8, y, -4.6)], (.16, .13, .06), mirror=False, sides=5)
        vessel("gut", [(x, -.6, -3.0), (x - .6, .45 * y, -3.4), (x - 1.8, .9 * y, -3.6)], (.2, .16, .07), mirror=False, sides=5)
    vessel("hindlimbs", [(-HIP, 5.6, -4.2), (-94, 2.6, -6.2), (-88, .3, -6.8), (-70, 0, -7.0), (-54, -.6, -6.6), (-49, -1.6, -5)], (.42, .42, .5, .5, .5, .4))
    vessel("aorta", [(-96, .2, .5), (-97, 3.4, .2), (-HIP, 6.6, -1.2)], (.5, .48, .45))
    vessel("aorta", [(-36, .8, .7), (-34.6, 4.8, -.2), (-34, 8, -1.4)], (.48, .46, .42))
    vessel("skin", [(-34, 8.4, -2.4), (-35.4, 5, -3.2), (-37.6, 1.5, -2.9)], (.55, .6, .68))
    lateral = [(-150, 2.3, 0), (-125, 3.6, 0), (-108, 5.6, .1), (-90, 9.2, .2), (-70, 10.9, .3), (-50, 10.3, .2), (-40, 9.4, -.8), (-34.4, 8.2, -2.2)]
    vessel("skin", lateral, (.12, .3, .4, .46, .5, .52, .55, .55))

    for n in range(3, 38):  # each vertebra has its own pair of arteries and veins
        x, z = VERTEBRAE[n] - 2.2, cord_height(VERTEBRAE[n])
        w, h = wide(x)
        bottom = np.interp(-x, [38, 96, 112, 150, 190], [.5, .5, -1.2, -1.6, -.8])
        s = np.interp(-x, [90, 180], [1, .45])
        vessel("aorta", [(x + .5, .1, bottom), (x, .35 * w, z - 1.7), (x - 1, .72 * w, z - 2.2), (x - 1.4, .88 * w, -.1 * h), (x - 1.2, .72 * w, -.6 * h), (x - .6, .3 * w, -.88 * h)],
               s * np.array([.22, .2, .17, .14, .1, .04]), sides=5)
        vessel("aorta", [(x, .35 * w, z - 1.7), (x - .3, .42 * w, .6 * h), (x - .6, .3 * w, .9 * h)], s * np.array([.17, .13, .05]), sides=5)
        pool = "trunk" if n < 16 else "tail"
        vessel(pool, [(x + 1.4, .35 * w, .86 * h), (x + 1.1, .7 * w, .62 * h), (x + .8, .92 * w, .02 * h), (x + .8, .5 * w, -.74 * h)],
               s * np.array([.06, .15, .2, .06]), sides=5)

    skin_net(vessel)
    for kind, pool in (("front", "forelimbs"), ("hind", "hindlimbs")):
        leg = f"{kind}_left"
        chain = [leg, leg, f"{leg}_lower", f"{leg}_lower", f"{leg}_foot"]
        for color, x, size in (("aorta", .9, .36), (pool, -1.0, .42)):
            path = in_leg(leg, [(x, .4, .6), (x, 8, 1.1), (x * 1.2, 13.6, .2), (x * 1.3, 16, -6), (x, 18.6, -10)])
            vessel(color, path, (size, size, .9 * size, .7 * size, .55 * size), chain)
            for n in range(len(DIGITS[kind])):
                toe = digit(leg, n) + [np.sign(x) * .4, 0, .25]
                vessel(color, [path[-1], *toe[1:]], (.17, .15, .13, .1, .04), [f"{leg}_foot"] * 5, sides=5)
            for k in range(4):  # branches into the muscles
                a = in_leg(leg, [(x, 2 + 3 * k, .9), (x * 2.0, 3 + 3 * k, 1.8 - (k % 2) * 3), (x * 1.6, 5 + 3 * k, 2.0 - (k % 2) * 4)])
                vessel(color, a, (.17, .12, .04), [leg] * 3, sides=5)
    return pools


def skin_net(vessel, seed=5):
    """Fine branches under the skin, where a newt takes up much of its oxygen."""
    rng = np.random.default_rng(seed)

    def grow(x, angle, turn, size, steps):
        path = []
        for _ in range(steps):
            w, h = wide(x)
            path.append((x, .97 * w * np.cos(angle), .97 * h * np.sin(angle)))
            turn += rng.normal(0, .35)
            x += 1.5 * np.sin(turn)
            angle += 1.5 * np.cos(turn) * direction / (.5 * (w + h))
            if abs(angle) > 1.45 or not -170 < x < -24:
                break
            if size > .07 and rng.random() < .3:
                grow(x, angle, turn + rng.choice([-1, 1]) * .8, size * .7, steps - 3)
        if len(path) > 1:
            vessel("skin", path, np.linspace(size, .3 * size, len(path)), sides=5)

    for x in np.arange(-41, -150, -3.1):
        for direction in (1, -1):
            grow(x + rng.uniform(-1, 1), .05 * direction, rng.normal(0, .3), .15, 9)


# ---------------------------------------------------------------- organs

def organs():
    def layer(color, group=2):
        return Layer(group, (*color, 1), "wet")

    out = {name: layer(color) for name, color in dict(
        ventricle=(.72, .10, .12), atria=(.55, .10, .20), liver=(.36, .10, .07), gall=(.20, .42, .16),
        stomach=(.86, .60, .46), gut=(.80, .50, .44), pancreas=(.90, .76, .55), spleen=(.48, .07, .12),
        kidneys=(.56, .16, .15), testes=(.92, .84, .62), fat=(.96, .72, .22), bladder=(.86, .80, .66),
        lungs=(.90, .62, .64), windpipe=(.78, .84, .86)).items()}
    out["tongue"] = layer((.82, .42, .42), 0)
    chest = on("link1")
    out["ventricle"].clay([ball((-36.4, .3, -4.3), (2.3, 2.0, 1.6)), *rod([(-35, .4, -4.6), (-32.6, .2, -5.0), (-31, 0, -4.7)], (.95, .8, .7), .5)], (), chest, .25)
    out["atria"].clay([ball((-34.4, 1.9, -3.0), (1.8, 1.6, 1.35), .5), ball((-34.6, -1.8, -3.0), (2.0, 1.8, 1.45), .5), ball((-37.8, 0, -2.6), (1.4, 1.5, .8), .5)], (), chest, .25)
    out["liver"].clay([ball((-49, -2.8, -4.0), (10.5, 5.4, 2.3), 1), ball((-46, 2.6, -4.4), (7, 4.4, 1.9), 1), ball((-58, 4.2, -5.3), (8, 2.6, .9), 1), ball((-60, -4.2, -3.4), (6.5, 2.6, 1.7), 1), ball((-52, -1.2, -1.8), (4.5, 1.6, 1.2), .8)],
                      [cone((-61, .3, -7), (-52, .3, -7.2), 1.4, .3, .8)], cell=.35)
    out["gall"].clay([ball((-63.5, -2.6, -2.4), (2.0, 1.4, 1.3))], cell=.25)
    out["stomach"].line([(-21, 0, -1.6), (-30, .4, -1.2), (-42, 1.6, -1.2), (-50, 4.0, -1.2), (-59, 5.4, -1.3), (-67, 5.0, -1.8), (-71, 3.2, -2.6), (-70.5, .8, -3.4)], (.9, .9, 1.1, 2.2, 2.7, 2.3, 1.5, 1.0), .8, 18)
    k = np.linspace(0, 1, 34)  # half of the whole gut is coiled intestine
    coil = np.stack([-70 - 20 * k, 4.4 * np.sin(k * 21) * np.sin(np.pi * np.clip(k * 1.1 + .08, 0, 1)) - .4, -4.1 + 1.2 * np.cos(k * 10.5)], 1)
    out["gut"].line([(-70.5, .8, -3.4), *coil[1:], (-92, .3, -4.0), (-95.5, 0, -3.8), (-99.5, 0, -4.2), (-103.5, 0, -5.6)], (1.0, *np.full(33, 1.05), 1.3, 1.9, 1.5, .8), .7, 14)
    out["pancreas"].clay([ball((-66.5, 1.6, -2.7), (3.6, 1.1, .6), .5), ball((-63.5, .4, -2.6), (2.4, 1.0, .5), .5), ball((-69, 2.4, -2.8), (1.6, .8, .5), .5)], cell=.25)
    out["spleen"].clay([ball((-61, 8.4, -1.4), (4.6, .75, 1.1))], cell=.25)
    for part in (rod([(-79, 2.7, .3), (-88, 3.2, .2)], (.4, .75), .4), rod([(-88, 3.2, .2), (-97, 2.8, 0), (-101, 1.8, -.6)], (1.0, 1.35, .9), .4)):
        out["kidneys"].clay(part, cell=.25, mirror=True)
    out["testes"].clay([ball((-72.5, 5.0, .2), (2.8, 1.35, 1.3), .3), ball((-78.6, 5.0, .2), (3.2, 1.6, 1.45), .3)], cell=.25, mirror=True)
    out["fat"].clay([p for i in range(6) for p in rod([(-64 - 3 * i, 2.6, -.3), (-65.5 - 3 * i, 3.6 + .3 * (i % 2), -.7)], (.75, .5), .5)], cell=.25, mirror=True)
    out["bladder"].clay([ball((-93, 2.1, -5.5), (3.4, 1.9, 1.0), .7), ball((-93, -2.1, -5.5), (3.4, 1.9, 1.0), .7), *rod([(-95, 0, -5.4), (-101, 0, -5.6)], (.9, .5), .7)], cell=.3)
    for side in (1, -1):
        out["lungs"].line([(-39, 1.6, -.8), (-43, 4.2, 1.0), (-50, 5.6, 1.7), (-60, 5.9, 1.8), (-70, 5.3, 1.6), (-79, 4.3, 1.4), (-83, 4.0, 1.4)], (.5, 1.3, 1.9, 2.0, 1.8, 1.2, .3), .8, 18, side=side)
    out["windpipe"].line([(-20, 0, -2.6), (-30, 0, -2.2), (-38, 0, -1.4)], (.75, .5, .45), .5, 10)
    for side in (1, -1):
        out["windpipe"].line([(-37.6, 0, -1.4), (-39.5, 1.7, -.8)], (.42, .42), .5, 8, side=side)
    out["tongue"].clay([ball((-7.6, 0, -2.75), (4.6, 4.4, .65)), ball((-11.5, 0, -2.9), (3, 2.6, .6), .5)], (), on("jaw"), .3)
    return out


# ---------------------------------------------------------------- nerves

def nerves():
    """Brain, spinal cord and nerves. Segments and legs are separate, so that they can light up."""
    pale = (.98, .90, .62, 1)
    out = {"brain": Layer(5, (.93, .72, .70, 1), "wet"), "cord": Layer(5, (.96, .86, .66, 1), "wet")}
    for n in range(8):
        out |= {f"segment{n}_{side}": Layer(5, pale) for side, _ in SIDES}
    out |= {f"nerves_{leg}": Layer(5, pale) for leg in LEGS}
    head = on("link0")
    brain = out["brain"]
    brain.clay([*rod([(-7.6, .8, 1.9), (-9.4, .95, 1.8)], (.5, .75), .4), ball((-11.8, 1.1, 1.9), (2.9, 1.0, .95), .15)], (), head, .18, mirror=True)
    brain.clay([ball((-14.9, 0, 1.7), (1.5, 1.05, .95), .3), ball((-16.6, .6, 2.0), (1.3, .85, .8), .3), ball((-16.6, -.6, 2.0), (1.3, .85, .8), .3),
                *rod([(-18.0, -1.0, 2.2), (-18.1, 0, 2.3), (-18.0, 1.0, 2.2)], .3, .2), *rod([(-18, 0, 1.7), (-20, 0, 1.9), (-23, 0, 2.7)], (1.05, .95, .62), .3),
                ball((-15.2, 0, .8), (1.3, .7, .4), .3)], [ball((-19.6, 0, 2.95), (1.5, .55, .6), .1)], head, .18)
    cord = np.array([(x, 0, cord_height(x)) for x in np.linspace(-22.5, -193, 60)])
    thick = np.interp(-cord[:, 0], [22, 30, 36, 45, 88, 96, 106, 193], [.6, .74, .74, .56, .56, .72, .5, .08])
    out["cord"].line(cord, thick, 1.0, 10)
    for side, sign in SIDES:
        def nerve(name, points, radii, bodies=None, sides=6):
            out[name].line(points, 1.35 * np.asarray(radii), 1.2, sides, bodies, sign)

        nerve("brain", [(-7.6, .8, 1.9), (-5, 1.9, 1.5), (-3, 2.6, 1.3)], (.4, .3, .15))  # smell
        nerve("brain", [(-14.6, .6, 1.0), (-12, 3.4, 1.4), (-9.6, 6.6, 2.7)], (.3, .3, .32))  # sight
        nerve("brain", [(-18.6, 1.0, 1.5), (-17, 3.8, 1.1), (-13, 7.0, .4), (-7, 6.8, .4), (-3.4, 3.8, .4)], (.42, .4, .26, .2, .06))  # trigeminal, upper jaw
        nerve("brain", [(-17, 3.8, 1.1), (-16.4, 7.6, .2), (-15, 8.8, -1.4)], (.34, .26, .2))
        nerve("brain", [(-15, 8.8, -1.4), (-10, 8.3, -2.6), (-4, 5, -2.8)], (.2, .17, .05), ["jaw"] * 3)  # lower jaw
        nerve("brain", [(-19.2, 1.0, 1.4), (-20.4, 5.2, 1.2), (-19.5, 8.6, -.6), (-15, 8.6, -3.2)], (.3, .28, .22, .06))  # face
        nerve("brain", [(-20.6, .9, 1.7), (-24, 4.6, .8), (-31, 4.6, -.2), (-38, 3.2, -.4), (-50, 3.4, .6), (-64, 3.6, .4)], (.36, .36, .3, .26, .2, .05))  # vagus
        nerve("brain", [(-31, 4.6, -.2), (-33.6, 3.0, -1.6)], (.18, .06))  # to the heart
        for n in range(1, 37):
            x, z = VERTEBRAE[n] - 2.0, cord_height(VERTEBRAE[n] - 2.0)
            w, h = wide(x)
            segment = f"segment{int(np.clip(round(-x / L) - 1, 0, 7))}_{side}"
            s = np.interp(-x, [90, 180], [1, .4])
            nerve(segment, [(x + 1.2, .35, z), (x, 1.5, z - .3)], s * np.array([.2, .3]))
            nerve(segment, [(x, 1.5 * min(1, w / 5), z - .3), (x - .5, .42 * w, .66 * h), (x - 1, .34 * w, .9 * h)], s * np.array([.2, .15, .05]))
            if n not in (2, 3, 4, 14, 15, 16):
                nerve(segment, [(x, 1.5 * min(1, w / 5), z - .3), (x - 1.0, .5 * w, z - 1.2), (x - 2.0, .82 * w, .05 * h), (x - 2.0, .8 * w, -.45 * h), (x - 1.4, .36 * w, -.88 * h)],
                      s * np.array([.26, .23, .2, .15, .05]))
        for kind, roots in (("front", (2, 3, 4)), ("hind", (14, 15, 16))):  # plexus of three nerves for each leg
            leg = f"{kind}_{side}"
            left = f"{kind}_left"
            hub = in_leg(left, [(0, -2.2, 1.4)])[0]
            for n in roots:
                x = VERTEBRAE[n] - 2.0
                nerve(f"nerves_{leg}", [(x, 1.4, cord_height(x) - .3), (.5 * (x + hub[0]), 4, 1.8), hub], (.3, .36, .42))
            chain = [None, leg, leg, f"{leg}_lower", f"{leg}_lower", f"{leg}_foot"]
            for a, up, digits in ((1.2, 1.3, (0, 1)), (-1.0, -1.2, (2, 3, 4))):
                path = [hub, *in_leg(left, [(a * .4, 2, up * .5), (a, 8, up), (a * 1.3, 13.8, up * .4), (a * 1.4, 16, -6), (a, 18.6, -10.2)])]
                nerve(f"nerves_{leg}", path, (.42, .4, .36, .3, .24, .2), chain)
                for n in digits:
                    if n < len(DIGITS[kind]):
                        nerve(f"nerves_{leg}", [path[-1], *digit(left, n)[1:]], (.17, .15, .12, .09, .04), [f"{leg}_foot"] * 5)
                nerve(f"nerves_{leg}", in_leg(left, [(a, 5, up), (a * 2, 7, up * 1.5), (a * 1.8, 9.5, up * 1.9)]), (.18, .13, .04), [leg] * 3)
    return out


# ---------------------------------------------------------------- skin and eyes

EYE = np.array([-9.2, 7.6, 3.5])
GAZE = np.array([.28, .86, .42])
MOUTH = ball((-2.5, 0, -1.55), (12.4, 14, .42))


def trunk_shape(blend=1.6):
    """Outline of head, body and tail. The tail is a muscular core with a thin fin above and below."""
    line = np.linspace(-6, 206, 850)
    kernel = np.exp(-0.5 * (np.arange(-24, 25) / 8) ** 2)
    smooth = [np.convolve(np.pad(v, 24, "edge"), kernel / kernel.sum(), "valid") for v in outline(np.clip(line, 0, 200))]

    def distance(p):
        s = -p[..., 0]
        w, h = (np.maximum(np.interp(s, line, v), .4) for v in smooth)
        w = w * 1.02
        fin = np.clip((s - 104) / 22, 0, 1)
        core = h * (1 - .34 * fin)
        y, z = p[..., 1], p[..., 2]
        flat = np.clip((26 - s) / 10, 0, 1)  # the head is broad and flat
        power = 2 + .5 * flat
        k0 = (np.abs(y / w) ** power + np.abs(z / core) ** power) ** (1 / power)
        k1 = np.sqrt((y / w**2) ** 2 + (z / core**2) ** 2) / np.maximum(np.hypot(y / w, z / core), 1e-6)
        body = (k0 - 1) / np.maximum(k1, 1e-3)
        body = np.where(k0 < 1, np.maximum(body, -np.minimum(w, core)), body)
        edge = np.abs(z) - h
        blade = np.maximum(np.abs(y) - (.5 + .1 * np.clip(-edge, 0, 4)), edge)
        body = np.where(fin > 0, -np.logaddexp(-body / .45, np.where(fin > 0, -blade / .45, -99)) * .45, body)
        return np.maximum(body, np.maximum(-s - .3, s - 199.5))

    return np.array([-201, -14, -11]), np.array([1, 14, 11]), distance, blend


def limb_shape(leg):
    root, knee, ankle = leg_points(leg)
    side = np.sign(root[1])
    inner = root - [0, 3 * side, 0]
    base, middle = (4.0, 3.5) if leg.startswith("front") else (4.9, 4.1)  # thighs are fleshy
    parts = [cone(inner, root + [0, 5 * side, .2], base, middle, 3.0), cone(root + [0, 4 * side, .2], knee, middle, 2.6, 1.5),
             cone(knee, knee + .45 * (ankle - knee), 2.5, 2.5, 1.2), cone(knee + .4 * (ankle - knee), ankle + [0, 0, .8], 2.5, 1.55, 1.2),
             ball(ankle + [0, 1.0 * side, .15], (2.9, 2.7, 1.15), 1.2)]
    for n in range(len(DIGITS[leg.split("_")[0]])):
        path = digit(leg, n)
        parts += [cone(path[0], path[2], .95, .82, .55), cone(path[2], path[4], .82, .6, .3), ball(path[4], (.72, .72, .6), .3)]
    return parts


def depth_under_skin(points):
    """How far points lie below the surface (mm) in the resting animal; negative means outside."""
    nearest = trunk_shape()[2](points)
    for low, high, distance, _ in (part for leg in LEGS for part in limb_shape(leg)):
        near = np.flatnonzero(((points > low - 6) & (points < high + 6)).all(axis=1))
        nearest[near] = np.minimum(nearest[near], distance(points[near]))
    return -nearest


def tuck_in(points, keep, margin=.3):
    """Press parts that would stick out of the skin below it. keep is the share of thickness that stays."""
    points = points.copy()
    depth = depth_under_skin(points)
    if depth.min() >= margin:
        return points
    wanted = np.maximum(depth, margin + keep * (depth - depth.min()))
    for _ in range(4):
        out = np.flatnonzero(depth < wanted - .02)
        if not len(out):
            break
        p, e = points[out], .05
        slope = np.stack([depth_under_skin(p + e * axis) - depth_under_skin(p - e * axis) for axis in np.eye(3)], 1) / (2 * e)
        points[out] += slope * ((wanted - depth)[out] / np.maximum((slope**2).sum(axis=1), .25))[:, None]
        depth[out] = depth_under_skin(points[out])
    return points


def skin(cell):
    trunk = trunk_shape()
    add = [trunk]
    for side in (1, -1):
        add += [ball(flip(EYE + [0, -.3, -.2], side), (2.7, 2.1, 2.0), 1.2), ball(flip((-17.5, 9.2, .6), side), (4, 2.4, 3.2), 2)]
    add += [ball((-103.5, 0, -6.6), (4.4, 2.7, 2.2), 1.5)]  # cloaca
    for leg in LEGS:
        add += limb_shape(leg)
    cut = [MOUTH, ball((-103.5, 0, -9.0), (2.6, .35, .9), .3)]
    for side in (1, -1):
        cut += [ball(flip(EYE + 1.1 * GAZE, side), 1.7, .25), ball(flip((-1.5, 2.7, 1.5), side), (.5, .42, .42), .2)]
    vertices, faces = sculpt(add, cut, cell)

    # Who moves which part of the skin?
    trunk_gap = trunk[2](vertices)
    weights = on_spine(vertices)
    limb = np.zeros(len(vertices))
    for leg in LEGS:
        limb_gap = np.min([part[2](vertices) for part in limb_shape(leg)[1:]], axis=0)
        share = np.clip(.5 + (trunk_gap - limb_gap) / 5, 0, 1)
        share = share * share * (3 - 2 * share)
        weights = weights * (1 - share[:, None]) + on_leg(leg)(vertices) * share[:, None]
        limb = np.maximum(limb, share)
    x, y, z = vertices.T
    jaw = np.clip((x + 17.5) / 3.5, 0, 1) * np.clip((-1.5 - z) / .1 + .5, 0, 1)
    throat = .85 * np.exp(-((x + 15) / 5) ** 2 - (y / 6) ** 2) * np.clip((-z - 2.5) / 1.5, 0, 1)
    weights *= ((1 - jaw) * (1 - throat))[:, None]
    weights[:, NUMBER["jaw"]] += jaw * (1 - throat)
    weights[:, NUMBER["hyoid"]] += throat

    w, h = np.array([np.interp(-x, np.arange(201), v) for v in outline(np.arange(201))])
    up = np.where(limb > .5, np.clip((z + 6) / 9, -1, 1), np.clip(z / h, -1, 1))
    tail = np.clip((-x - 104) / 14, 0, 1) * (1 - limb)
    mouth = np.exp(-np.maximum(np.abs(MOUTH[2](vertices)) - .1, 0) / .12) * (x > -15.2) * (np.abs(z + 1.55) < .8)
    eye = np.min([np.linalg.norm(vertices - flip(EYE, side), axis=1) for side in (1, -1)], axis=0)
    calm = np.clip((eye - 2.0) / 1.2, 0, 1) * (1 - mouth) * np.where(limb > .5, .45, 1)

    # Granular skin, bigger warts on the back, and a row of orange warts over the tips of the ribs.
    grain, wart = grains(vertices, .95, 1), grains(vertices, 3.1, 2)
    bump = .17 * np.clip(1 - (grain / .5) ** 2, 0, 1)
    warty = np.clip(1 - (wart / .24) ** 2, 0, 1) * np.clip(up * 3 + .6, 0, 1) * (1 - tail)
    orange = np.zeros(len(vertices))
    for n in range(3, 13):
        for side in (1, -1):
            tip = rib(n)[-1]
            at = np.array([tip[0], side * wide(tip[0])[0], tip[2]])
            orange = np.maximum(orange, np.clip(1.25 - np.linalg.norm((vertices - at) * [1, 1, 1.1], axis=1) / 1.75, 0, 1))
    groove = sum(np.exp(-((x - VERTEBRAE[n] + 1.4) / .55) ** 2) for n in range(3, 15)) * np.clip(1 - np.abs(z + 1) / 6, 0, 1) * (1 - limb)
    gular = np.exp(-((x + 21.5 - .06 * y**2) / .6) ** 2) * np.clip(-z / 3, 0, 1)
    shift = (bump + .22 * warty) * calm + .65 * np.minimum(orange, .8) - .22 * groove - .4 * gular
    vertices = vertices + shift[:, None] * normals(vertices, faces)

    # Two numbers for each point choose its colour in the palette: how dark, and pink-cream-olive-orange.
    blotch = noise(vertices, 5.2, 3) + .6 * noise(vertices, 2.4, 4) + .25 * noise(vertices, 1.0, 5)
    dark = np.clip((blotch - .22) * 2.6, 0, 1) * np.clip(up * 2 + .9, .25, 1) * .8
    dark = np.maximum(dark, .65 * np.clip(1 - wart / .1, 0, 1) * np.clip(up * 3, 0, 1))  # black tips
    dark = np.maximum(dark + .10 * noise(vertices, .7, 6), 0) * (1 - np.clip(orange * 1.6, 0, 1))
    dark = np.maximum(dark, .96 * mouth)
    dark = np.maximum(dark, .75 * np.clip(1 - np.abs(eye - 1.95) / .4, 0, 1))
    hue = .5 - .25 * np.clip((-up - .25 + .12 * blotch) * 3.2, 0, 1) * (1 - tail)
    hue = np.maximum(hue, .5 + .42 * np.clip(orange * 1.5, 0, 1))
    hue = np.maximum(hue, .5 + .36 * tail * np.clip((-z / h - .72) * 7, 0, 1))
    hue = np.where(np.linalg.norm((vertices - [-103.5, 0, -8]) / [3.4, 2, 1.6], axis=1) < 1, .8, hue)
    layer = Layer(0, (1, 1, 1, 1), "skin")
    layer.add(vertices, faces, weights, np.stack([.02 + .96 * np.clip(dark, 0, 1), np.clip(hue, .02, .98)], 1))
    return layer


def eyes():
    """Golden iris with dark specks around a round pupil, under a clear, shiny surface."""
    layer = Layer(0, (1, 1, 1, 1), "eye")
    for side in (1, -1):
        gaze = GAZE / np.linalg.norm(GAZE)
        first = np.cross(gaze, UP) / np.linalg.norm(np.cross(gaze, UP))
        second = np.cross(gaze, first)
        polar, around = np.meshgrid(np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 49), indexing="ij")
        ring = np.cos(around)[..., None] * first + np.sin(around)[..., None] * second
        point = np.cos(polar)[..., None] * gaze + np.sin(polar)[..., None] * ring
        vertices = flip((EYE + 1.75 * point).reshape(-1, 3), side)
        a = (np.arange(39)[:, None] * 49 + np.arange(48)).ravel()
        faces = np.concatenate([np.stack([a, a + 49, a + 1], 1), np.stack([a + 1, a + 49, a + 50], 1)])
        outward = (normals(vertices, faces) * (vertices - flip(EYE, side))).sum() > 0
        uv = np.stack([around / (2 * np.pi), polar / np.pi], -1).reshape(-1, 2)
        layer.add(vertices, faces if outward else faces[:, ::-1], on("link0"), uv)
    return layer


# ---------------------------------------------------------------- everything together

@cache
def build(cell=.34):
    """All surfaces by name. Takes about two seconds."""
    layers = {"skin": skin(cell), "eyes": eyes(), **organs(), **nerves(), **skeleton()}
    layers |= {f"muscle_{name}": layer for name, layer in muscles()}
    layers |= {f"blood_{pool}": layer for pool, layer in vessels().items()}
    return {name: layer.pack() for name, layer in layers.items()}


# ---------------------------------------------------------------- colours

def png(image):
    file = io.BytesIO()
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8)).save(file, "PNG")
    return file.getvalue()


def blend_colors(values, stops, colors):
    return np.stack([np.interp(values, stops, [c[k] for c in colors]) for k in range(3)], -1)


def textures():
    rng = np.random.default_rng(1)
    # Skin palette: left to right darker, top to bottom pink, cream, olive, orange.
    hue = blend_colors(np.linspace(0, 1, 256), [0, .25, .5, .8, 1],
                       [(190, 110, 105), (203, 184, 134), (112, 113, 80), (226, 122, 38), (240, 140, 44)])
    dark = np.linspace(0, 1, 256)[None, :, None] ** .9
    skin_colors = hue[:, None] * (1 - dark) + np.array([30, 30, 24]) * dark
    # Muscle: fibres run along the muscle and end in white tendon.
    u, v = np.meshgrid(np.linspace(0, 1, 256), np.linspace(0, 1, 256))
    streak = np.repeat(rng.normal(0, 1, (256, 1)), 256, axis=1) + .5 * np.repeat(rng.normal(0, 1, (256, 32)), 8, axis=1)
    red = np.array([228, 82, 58]) * (1 + .11 * streak[..., None])
    tendon = np.clip(1.25 - np.minimum(u, 1 - u) / .09, 0, 1)[..., None]
    fibre = red * (1 - tendon) + np.array([238, 226, 205]) * tendon
    # Long muscles of the body are divided into blocks by thin zigzag sheets.
    zigzag = np.abs((u * 4.6 + .35 * np.abs(((v * 2) % 1) - .5) * 2) % 1 - .5)
    septum = np.clip(1.6 - (.5 - zigzag) / .035, 0, 1)[..., None]
    myomere = red * (1 - septum) + np.array([240, 225, 205]) * septum
    # Eye: u around, v from the pupil (top row) to the back.
    angle, polar = np.meshgrid(np.linspace(0, 360, 256), np.linspace(0, 180, 256))
    speck = np.clip(np.kron(rng.normal(0, 1, (128, 64)), np.ones((2, 4))) - .7, 0, 1) * np.clip((polar - 34) / 14, 0, 1)
    gold = blend_colors(polar, [30, 33, 40, 62, 74], [(8, 8, 8), (246, 206, 92), (208, 154, 52), (120, 84, 30), (16, 14, 10)])
    eye = gold * (1 - .75 * speck[..., None])
    return {"skin.png": png(skin_colors), "fibre.png": png(fibre), "myomere.png": png(myomere), "eye.png": png(eye)}


def assets():
    return textures() | {f"{name}.skn": layer["skn"] for name, layer in build().items()}


def xml():
    """(assets, skins) to put into the MuJoCo model."""
    shine = {"skin": (.55, .55), "fibre": (.35, .4), "myomere": (.35, .4), "eye": (1, .95)}
    materials = "".join(
        f'<texture name="{n}" type="2d" file="{n}.png"/>'
        f'<material name="{n}" texture="{n}" specular="{a}" shininess="{b}"/>' for n, (a, b) in shine.items())
    materials += ('<material name="wet" specular=".6" shininess=".7"/>'
                  '<material name="bone" specular=".15" shininess=".2"/>')
    skins = "".join(
        f'<skin name="{name}" file="{name}.skn" group="{layer["group"]}" material="{layer["material"]}" '
        f'rgba="{" ".join(map(str, layer["rgba"]))}"/>' for name, layer in build().items())
    return materials, skins
