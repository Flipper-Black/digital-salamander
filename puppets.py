"""How all animals move that have no physical body: joints that follow the path of the animal. Lengths in m here.

Their movements are drawn, not calculated from muscles: only the first salamander has a physical body.
"""
from math import sqrt

import numpy as np

import anatomy
import creatures
from body import WATER_LEVEL
from creatures import FROG_ARM, FROG_LEG, LARVA_LEG, LARVA_LEGS, MIDGE, NECK, NECK_STEP, SHANK, SNAKE, SNAKE_LENGTH, TAIL, THIGH, snake_radius
from swamp import look, maps
from wildlife import SPECIES


def frame(x_axis, up=(0, 0, 1)):
    """Turning matrix with the x axis along a direction and z as far up as possible.

    In plain numbers, because it is needed some 1500 times for every picture and numpy is slow with tiny arrays.
    """
    (a, b, c), (u, v, w) = map(float, x_axis), map(float, up)
    size = sqrt(a * a + b * b + c * c) + 1e-12
    a, b, c = a / size, b / size, c / size
    d, e, f = v * c - w * b, w * a - u * c, u * b - v * a
    size = sqrt(d * d + e * e + f * f) + 1e-12
    d, e, f = d / size, e / size, f / size
    return np.array([[a, d, b * f - c * e], [b, e, c * d - a * f], [c, f, a * e - b * d]])


def turned(yaw=0.0, pitch=0.0, roll=0.0):
    """yaw to the left, pitch nose up, roll to the right (rad)."""
    (cy, cp, cr), (sy, sp, sr) = np.cos([yaw, pitch, roll]), np.sin([yaw, pitch, roll])
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def two_bones(start, end, a, b, outward):
    """Knee of a leg with two bones of lengths a and b, bent towards outward."""
    way = end - start
    far = np.clip(np.linalg.norm(way), abs(a - b) + 1e-6, (a + b) * .999)
    way = way / (np.linalg.norm(way) + 1e-12)
    along = (a * a - b * b + far * far) / (2 * far)
    side = outward - (outward @ way) * way
    side = side / (np.linalg.norm(side) + 1e-12)
    return start + along * way + np.sqrt(max(a * a - along * along, 0)) * side


def ground(x, y):
    return float(look(maps()["ground"], np.array(x), np.array(y)))


# A sleeping snake: radius of the outer ring, how much it shrinks with every turn (m), and the angle after a length of body.
COIL_RADIUS, COIL_STEP = .070, .026
_angle = np.linspace(0, 12, 200)
COIL = np.append(0, np.cumsum(np.diff(_angle) * (COIL_RADIUS - COIL_STEP * _angle[1:] / (2 * np.pi)))), _angle


class Puppet:
    """Moves the joints of one animal so that they fit its path."""

    def __init__(self, name, seed):
        self.name, self.s = name, SPECIES[name]
        self.names, _ = creatures.shapes()[name]
        self.phase = seed * 1.7  # of the swimming or walking movement
        self.trail, self.feet, self.head, self.place, self.strike = None, None, None, None, 0.0
        self.last, self.since, self.goal = 0.0, 9.0, None  # the last strike, s since it began, and its prey
        self.calm = self.keen = self.gulp = 0.0  # 0 to 1: how much it has the pose of sleep, of waiting (or feeding), of swallowing
        self.rests = self.out = 0.0
        self.gaze = 0.0  # rad to the left, where its head points
        if name == "frog":
            self.phase = 0.0

    def pose(self, place, heading, speed, strike, target, dt, time, doing="travel", asleep=False, chewing=False, nest=None, other=None):
        """(positions, turning matrices) of all joints. strike is 0 to 1, target the prey or None.

        doing is one of wildlife.DOINGS, nest the tube or perch of the animal, other the place it looks at. Poses change softly.
        """
        if self.place is None or np.linalg.norm(place - self.place) > .3 + self.s.length:
            self.trail = self.feet = self.head = None  # it was put somewhere else
        self.place, self.doing, self.nest = place.copy(), doing, nest
        still = speed < .1 * self.s.speed
        for name, goal, rate in (("calm", asleep, 1.2), ("keen", doing in ("wait", "hunt", "graze") and still, 2), ("gulp", chewing, 4), ("rests", still, 3)):
            setattr(self, name, getattr(self, name) + (goal - getattr(self, name)) * min(rate * dt, 1))
        gaze = 0
        if other is not None and not asleep:
            way = turned(heading).T @ (other - place)
            gaze = np.clip(np.arctan2(way[1], way[0]), -.8, .8) if way[0] > -.5 * abs(way[1]) else 0  # it does not look over its back
        self.gaze += (gaze - self.gaze) * min(5 * dt, 1)
        self.mouth = place + turned(heading)[:, 0] * .3 * self.s.length  # where prey goes in
        joints = getattr(self, self.name)(place, turned(heading), speed, strike, target, dt, time)
        return np.array([joints[n][0] for n in self.names]), np.array([joints[n][1] for n in self.names])

    @staticmethod
    def chain(names, start, matrix, lengths, bends, dips=None):
        """Joints in a row behind each other; every joint bends sideways, and up or down by dips."""
        out, point, yaw, pitch = {}, start, 0.0, 0.0
        for n, (name, length, bend) in enumerate(zip(names, lengths, bends)):
            yaw, pitch = yaw + bend, pitch + (dips[n] if dips is not None else 0)
            turn = matrix @ turned(yaw, pitch)
            out[name] = point, turn
            point = point - turn[:, 0] * length / 1000
        return out

    def midge(self, place, m, speed, strike, target, dt, time):
        base = np.array([*place[:2], ground(*place[:2])])
        home = self.nest is not None and self.doing in ("sleep", "graze", "hide") and np.linalg.norm((place - self.nest)[:2]) < .004
        self.rests += (home - self.rests) * min(3 * dt, 1)
        tube = {"tube": (base - [0, 0, .006 * (1 - self.rests)], np.eye(3))}  # it comes out of the mud when the larva builds it
        if not home:
            self.phase += dt * (1.5 + 900 * speed)
            size = .05 + 24 * speed
            bends = [size * np.sin(self.phase - .55 * n) for n in range(MIDGE)]
            dips = [.05 * np.sin(.5 * self.phase - .8 * n) for n in range(MIDGE)]
            self.out = -.006
            return self.chain(self.names[:MIDGE], place + m @ [.0065, 0, .0010], m, [.05] + [1.12] * (MIDGE - 1), bends, dips) | tube
        # At home: the tail holds on inside the tube. To feed it leans out and sweeps over the mud, else it pumps water.
        self.phase += dt * 5
        self.out += ({"sleep": .0022, "graze": .0088, "hide": -.0030}[self.doing] - self.out) * min((8 if self.doing == "hide" else 1.5) * dt, 1)
        way, bow = .22 * time + 2 * np.sin(.13 * time + self.phase * .01) + 5 * self.nest[0], .0027
        s = self.out + .0008 * np.sin(1.7 * time) * (self.out > 0) - np.append(0, .00005 + .00112 * np.arange(MIDGE - 1))
        a = np.clip(s / bow, 0, 2.7)
        side, more = bow * (1 - np.cos(a)), s - a * bow
        flat, up = np.array([np.cos(way), np.sin(way), 0]), np.array([0, 0, 1.0])
        wave = .0004 * np.sin(self.phase - 900 * s) * (s < 0)
        points = base + [0, 0, .0021] + np.outer(side + np.maximum(more, 0) * np.sin(a) + wave, flat) + np.outer(bow * np.sin(a) + more * np.cos(a), up)
        return {self.names[n]: (points[n], frame(np.sin(a[n]) * flat + np.cos(a[n]) * up, np.sin(a[n]) * up - np.cos(a[n]) * flat)) for n in range(MIDGE)} | tube

    def snail(self, place, m, speed, strike, target, dt, time):
        x, y = place[:2]
        slope = [(ground(x + .01 * m[0, k], y + .01 * m[1, k]) - ground(x - .01 * m[0, k], y - .01 * m[1, k])) / .02 for k in (0, 1)]
        up = np.cross(m[:, 0] + [0, 0, slope[0]], m[:, 1] + [0, 0, slope[1]])
        turn, base = frame(m[:, 0] + [0, 0, slope[0]], up), np.array([x, y, ground(x, y)])
        self.phase += dt * (.5 + 300 * speed)
        reach = .0006 * np.sin(self.phase)  # the head goes ahead, then the shell is pulled along
        # When it is frightened it pulls back into its shell. Asleep it hangs out only a little.
        self.out += ((self.doing == "hide") + .35 * self.calm * (self.doing != "hide") - self.out) * min(4 * dt, 1)
        head = base + turn @ [.008 + reach - .0085 * self.out, 0, .002 + .0035 * self.out]
        out = {"shell": (base, turn @ turned(pitch=.03 * np.sin(self.phase - 1))), "head": (head, turn @ turned(.12 * np.sin(.37 * self.phase)))}
        fold = np.clip(2 * self.out - 1, 0, 1)  # the feelers fold back into the shell last
        for side, name in ((1, "left"), (-1, "right")):
            sway = turned(.25 * np.sin(.9 * time + side + self.phase * .1) * (1 - fold) + side * 1.15 * np.pi * fold, .2 * np.sin(1.3 * time + 2 * side) * (1 - fold) - .3 * self.calm * (1 - fold) + 1.1 * fold)
            out[name] = head + out["head"][1] @ np.array([.0046 * (1 - fold), .0019 * side * (1 - .6 * fold), .0024]), out["head"][1] @ sway
        return out

    def tadpole(self, place, m, speed, strike, target, dt, time):
        self.phase += dt * (4 + 260 * speed)
        size = .05 + 1.5 * min(speed, .14)
        wag = [size * (.45 + .11 * n) * np.sin(self.phase - .55 * n) for n in range(TAIL)]
        # Grazing it stands on its head and rasps the algae off the ground.
        nibble = self.keen * (self.doing == "graze")
        head = m @ turned(-1.1 * wag[1] + .15 * nibble * np.sin(1.9 * time), .06 * np.sin(.7 * time + self.phase * .01) - nibble * (.55 + .07 * np.sin(11 * time)))
        place = place - [0, 0, .004 * nibble]
        step = 29 / TAIL
        return {"body": (place, head)} | self.chain(self.names[1:], place + head @ [-.0072, 0, 0], head, [step] * TAIL, wag)

    def damselfly(self, place, m, speed, strike, target, dt, time):
        self.phase += dt * 2 * np.pi * 9  # slower than in nature, so that it can be seen
        sits = np.clip(2 * self.rests - .8, 0, 1) if self.doing in ("sleep", "wait") else 0.0
        self.out += (sits - self.out) * min(6 * dt, 1)
        sits = self.out  # on a stem, with the wings folded over the abdomen
        fast, flies = min(speed / .4, 1), 1 - sits
        body = m @ turned(pitch=(.30 - .22 * fast) * flies + (.62 - .25 * self.calm) * sits, roll=.08 * np.sin(1.7 * time) * flies)
        place = place + [0, 0, .0015 * np.sin(self.phase) * flies + .0045 * sits]
        out = {"thorax": (place, body), "head": (place + body @ [.0066, 0, .0005], body @ turned(.2 * np.sin(.8 * time) * (1 - .9 * self.calm) + self.gaze, -.15 - .25 * self.calm))}
        out["abdomen"] = place + body @ [-.0012, 0, -.0002], body @ turned(.04 * np.sin(2.1 * time) * flies, .10)
        bend = out["abdomen"][1] @ turned(.05 * np.sin(2.1 * time - 1) * flies, .10 + .04 * np.sin(1.3 * time) * flies)
        out["tail"] = out["abdomen"][0] + out["abdomen"][1] @ [-.0103, 0, -.0003], bend
        for n in range(4):
            side, hind = (1, -1)[n // 2], n % 2
            beat = self.phase - 1.7 * hind  # fore and hind wings do not beat together
            root = place + body @ np.array([.0015 if hind else .003, .0005 * side, .0017])
            yaw, pitch, roll = -.12 * side * (1 - 2 * hind), .35 * np.cos(beat), side * (.25 + .85 * np.sin(beat))
            out[f"wing{n}"] = root, body @ turned(yaw * flies + side * 1.47 * sits, pitch * flies + side * 1.35 * sits, roll * flies + side * .10 * sits)
        for n, (x, side) in enumerate([(4.6, 1), (3.5, 1), (2.4, 1), (4.6, -1), (3.5, -1), (2.4, -1)]):
            grab = .9 * strike if strike else 0  # the legs catch flies like a basket
            out[f"leg{n}"] = place + body @ np.array([x, .72 * side, -1.25]) / 1000, body @ turned(0, (-.75 + 1.3 * grab) * flies - .35 * sits, .25 * side * flies - .55 * side * sits)
        return out

    def dragonfly(self, place, m, speed, strike, target, dt, time):
        floor = ground(*place[:2])
        walks = place[2] < floor + .022
        base = np.array([*place[:2], max(place[2], floor + .0065)])
        stride = .0045
        self.phase += dt * np.pi * speed / (2 * stride) if walks else 0
        body = m @ turned(pitch=.05 if walks else .02)
        out = {"body": (base, body), "head": (base + body @ [.0142, 0, .0003], body @ turned(.10 * np.sin(.6 * time + self.phase * .1)))}
        breath = .5 + .5 * np.sin(2.4 * time)  # water is pumped in and out of the gut
        sway = .05 * np.sin(self.phase) if walks else .03 * np.sin(9 * time)
        out |= self.chain(("a0", "a1", "a2", "a3", "spikes"), base + body @ [.001, 0, 0], body, (8, 8, 7, 6.6, 1), [0, sway, sway, sway, 0], [0, .02, .02, .03, .10 * breath])
        shoot = np.sin(np.pi * min(strike, 1)) if strike else 0  # the mask unfolds forward
        a = np.pi * (1 - .97 * shoot)
        chin = base + body @ [.0145, 0, -.0026]
        arm = body @ [np.cos(a), 0, -.55 * np.sin(a) - .05]
        out["chin"] = chin, frame(arm, body[:, 2])
        out["mask"] = chin + .008 * arm / np.linalg.norm(arm), frame(body @ [1, 0, .12 * (1 - shoot)], body[:, 2])
        self.mouth = out["mask"][0] + .017 * out["mask"][1][:, 0]  # the claws at the tip of the mask, folded they lie at the jaws
        a, c, d = np.array(LARVA_LEG) / 1000
        for n, (x, side) in enumerate(LARVA_LEGS):
            hip = base + body @ np.array([x, 2.6 * side, -1.3]) / 1000
            ahead = (x - 8.4) / 3.2
            beat = self.phase + np.pi * (n // 3)  # three legs stand while three legs move
            if walks:
                claw = base + m @ np.array([x + 8.0 * ahead + 1000 * stride * np.cos(beat) * min(speed / .01, 1), (12.5 - 1.5 * abs(ahead)) * side, 0]) / 1000
                claw[2] = max(ground(claw[0], claw[1]), floor - .012) + .0004 + .0035 * max(-np.sin(beat), 0) * min(speed / .01, 1)
            else:  # it swims with a jet of water and trails its legs
                claw = hip + body @ np.array([-13 - 2 * ahead, 3.4 * side, -1.6 + .5 * np.sin(4 * time + n)]) / 1000
            out_way = m @ [.35 * ahead if walks else -1, side if walks else .1 * side, 0]
            ankle = claw - .8 * d * out_way / np.linalg.norm(out_way) + [0, 0, .55 * d if walks else 0]
            knee = two_bones(hip, ankle, a, c, m @ [.25 * ahead, .5 * side, 1])
            out |= {f"thigh{n}": (hip, frame(knee - hip)), f"shin{n}": (knee, frame(ankle - knee)), f"foot{n}": (ankle, frame(claw - ankle))}
        return out

    def frog(self, place, m, speed, strike, target, dt, time):
        floor = ground(*place[:2])
        swims = place[2] > floor + .03 and floor < WATER_LEVEL
        self.phase = min(self.phase % 1 + dt * 1.8, 1) if speed > .05 or 0 < self.phase < 1 else 0.0  # every hop is finished
        moving = 0 < self.phase < 1
        push = .5 - .5 * np.cos(2 * np.pi * min(self.phase / .7, 1))  # the legs stretch, then fold
        hop = 0 if swims else .07 * np.sin(np.pi * self.phase) * moving
        lunge = .012 * np.sin(np.pi * min(strike, 1)) if strike else 0
        base = place + [0, 0, hop + (0 if swims else .002 - .0035 * self.calm)] + lunge * m[:, 0]
        body = m @ turned(pitch=(.10 if swims else .40 - .24 * self.calm + .06 * self.gulp * np.sin(9 * time)) - .32 * push)
        calm = 0 if moving else np.sin(2 * np.pi * (2.1 - 1.2 * self.calm) * time) * (1 - .4 * self.calm)
        self.mouth = base + body @ [.030, 0, .001]
        out = {"body": (base, body), "throat": (base + body @ [.018, 0, -.004 - .0011 * calm], body)}
        lengths = np.array(FROG_LEG) / 1000
        folded = np.radians([42, 196, 34, 22] if not swims else [62, 158, 40, 70])
        angle = folded + (np.radians([152, 171, 176, 179]) - folded) * push
        for n, side in ((0, 1), (1, -1)):
            joint = base + body @ [-.0225, .0062 * side, -.0012]
            heights = [.013, .0035, .0030, .0028] if not swims else [-.002, -.004, -.004, -.004]
            for k, name in enumerate(("thigh", "shin", "ankle", "foot")):
                way = m @ [np.cos(angle[k]), side * np.sin(angle[k]), 0]
                end = joint + lengths[k] * way
                high = base[2] + heights[k] if swims else ground(end[0], end[1]) + heights[k] + hop * (1 - .25 * push * (k > 1))
                drop = np.clip(high - joint[2], -.45 * lengths[k], .35 * lengths[k])
                end = joint + np.sqrt(lengths[k] ** 2 - drop**2) * way + [0, 0, drop]
                out[f"{name}{n}"] = joint, frame(end - joint) if k < 3 else frame(way + [0, 0, drop / lengths[k]])
                joint = end
            shoulder = base + body @ [.0105, .0105 * side, -.0030]
            hand = base + m @ ([.0225 - .035 * push, (.0165 - .004 * push) * side, -.008] if not swims else [.016 - .034 * push, (.020 - .006 * push) * side, -.008])
            if not swims:
                hand[2] = ground(hand[0], hand[1]) + .0022 + hop
            elbow = two_bones(shoulder, hand, FROG_ARM[0] / 1000, FROG_ARM[1] / 1000, m @ [-.7, side, .1])
            wrist = elbow + (hand - elbow) / (np.linalg.norm(hand - elbow) + 1e-9) * FROG_ARM[1] / 1000
            out |= {f"arm{n}": (shoulder, frame(elbow - shoulder)), f"wrist{n}": (elbow, frame(hand - elbow)),
                    f"hand{n}": (wrist, frame(m @ [1 - 1.9 * push, -.45 * side * (1 - push), 0]))}
        return out

    def salamander(self, place, m, speed, strike, target, dt, time):
        """The trunk follows the head. Swimming, a wave runs down the body with the legs laid back, walking, the legs step crosswise."""
        links, step = anatomy.LINKS, anatomy.LINK
        if self.trail is None:
            self.trail = place - np.arange(0, .3, .004)[:, None] * m[:, 0]
        if np.linalg.norm(place - self.trail[0]) > .004:
            self.trail = np.vstack([place, self.trail])[:120]
        path = np.vstack([place, self.trail])
        along = np.append(0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        back = np.arange(links + 1) * step
        points = np.stack([np.interp(back, along, path[:, k]) for k in range(3)], 1)
        floor = look(maps()["ground"], points[:, 0], points[:, 1])
        swims = place[2] > floor[0] + .03 and floor[0] < WATER_LEVEL - .03
        self.out += (swims - self.out) * min(3 * dt, 1)
        fast = min(speed / .02, 1)
        self.phase += dt * (self.out * (3 + 90 * speed) + (1 - self.out) * speed * 2 * np.pi / .055)
        points[:, 2] = np.where(swims, np.maximum(points[:, 2], floor + .012), floor + .012 - .002 * self.calm)
        ahead = np.gradient(points, axis=0)
        side = np.stack([ahead[:, 1], -ahead[:, 0], 0 * back], 1)
        side /= np.linalg.norm(side, axis=1)[:, None] + 1e-9
        s = back / back[-1]
        wave = self.out * (.003 + .022 * s**1.5) * np.sin(self.phase - 6.5 * s) * (.3 + .7 * fast) + (1 - self.out) * .006 * fast * np.sin(self.phase - np.pi * s)
        points += wave[:, None] * side
        nod = turned(.25 * np.sin(4 * time) * self.gulp + .6 * self.gaze, .12 * self.keen + .04 * np.sin(.6 * time) * (1 - self.calm))
        lunge = np.sin(np.pi * min(strike, 1)) if strike else 0
        out, point = {}, points[0] + .012 * lunge * m[:, 0]
        for k in range(links):
            turn = frame(points[k] - points[k + 1])
            out[f"link{k}"] = point, turn @ nod if k == 0 else turn
            point = point - step * turn[:, 0]
        spot, head = out["link0"]
        self.mouth = spot + head @ [-.004, 0, -.003]
        for part, gape in (("jaw", .6 * lunge + .12 * self.gulp * (1 + np.sin(4 * time))), ("hyoid", .06 * (1 + np.sin(5 * time)) * (1 - self.out))):
            out[part] = spot + head @ (anatomy.ORIGIN[part] / 1000), head @ turned(pitch=gape)
        for leg in anatomy.LEGS:
            left, front = 1 if leg.endswith("left") else -1, leg.startswith("front")
            spot, turn = out["link1" if front else "link4"]
            beat = self.phase + np.pi * (front == (left > 0))  # front left goes with hind right
            swing = (1 - self.out) * fast * .5 * np.sin(beat) + 1.25 * self.out + .15 * (1 - fast) * (1 if front else -1)
            lift = (1 - self.out) * fast * .3 * max(-np.cos(beat), 0)  # forward through the air, back on the ground
            upper = turn @ turned(left * swing) @ turned(roll=left * (lift - .15 * self.out))
            lower = upper @ turned(pitch=-1.1 * self.out)
            joints = [anatomy.ORIGIN[leg + part] / 1000 for part in ("", "_lower", "_foot")]
            hip = spot + turn @ (joints[0] - anatomy.ORIGIN["link1" if front else "link4"] / 1000)
            knee = hip + upper @ (joints[1] - joints[0])
            out |= {leg: (hip, upper), f"{leg}_lower": (knee, lower), f"{leg}_foot": (knee + lower @ (joints[2] - joints[1]), lower)}
        return out

    def snake(self, place, m, speed, strike, target, dt, time):
        """The body follows the head along its winding path."""
        step = SNAKE_LENGTH / SNAKE / 1000
        if self.trail is None:
            back = np.arange(0, .75, .004)[:, None]
            self.trail, self.way = place - back * m[:, 0], 0.0
        # To sleep it rolls up: the head follows a spiral, the body follows the head.
        coiled = self.doing == "sleep" and speed < .02
        self.out = min(self.out + .16 * dt, .56) if coiled else 0.0
        goal = place
        if coiled:
            a = np.interp(self.out, COIL[0], COIL[1])
            r = COIL_RADIUS - COIL_STEP * a / (2 * np.pi)
            goal = place + m @ (r * np.array([np.sin(a), 1 - np.cos(a), 0]) + (COIL_RADIUS - r) * np.array([0, 1, 0]))
        if self.head is None:
            self.head = place.copy()
        way = goal - self.head
        far = np.linalg.norm(way)
        most = max((.18 + 1.2 * speed) * dt, far - .15)
        self.head = self.head + way * min(1, most / (far + 1e-9)) if far > .012 or coiled else goal.copy()
        place = self.head
        moved = np.linalg.norm(place - self.trail[0])
        if moved > .004:
            self.way += moved
            self.trail = np.vstack([place, self.trail])[:700]
        path = np.vstack([place, self.trail])
        along = np.append(0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        s = np.arange(SNAKE + 1) * step * .95
        # A snake cannot fold: round off the sharp turns of its path.
        fine = np.stack([np.interp(np.arange(-.06, .9, .01), along, path[:, k]) for k in range(3)], 1)
        soft = np.exp(-np.linspace(-1.7, 1.7, 13) ** 2)
        fine = np.stack([np.convolve(fine[:, k], soft / soft.sum(), "valid") for k in range(3)], 1)
        along = np.append(0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1)))
        points = np.stack([np.interp(s, along, fine[:, k]) for k in range(3)], 1)
        ahead = np.gradient(points, axis=0)
        side = np.stack([ahead[:, 1], -ahead[:, 0], 0 * s], 1)
        side /= np.linalg.norm(side, axis=1)[:, None] + 1e-9
        size = .020 * np.clip(s / .12, 0, 1) * (1 - self.calm) * (1 - .6 * coiled)
        points = points + (size * np.sin((s - self.way) * 2 * np.pi / .21))[:, None] * side
        thick = .72 * snake_radius(1000 * s) / 1000
        points[:, 2] = np.maximum(points[:, 2], look(maps()["ground"], points[:, 0], points[:, 1]) + thick)
        lunge = np.sin(np.pi * min(strike, 1)) if strike else 0
        points += .05 * lunge * np.exp(-np.arange(SNAKE + 1) / 5)[:, None] * m[:, 0]
        head = frame(points[0] - points[1] + .4 * step * m[:, 0] * (1 - coiled))
        head = head @ turned(.35 * np.sin(5 * time) * self.gulp + .7 * self.gaze, .30 * self.keen * (self.doing == "wait") + .12 * np.sin(4 * time) * self.gulp)
        self.mouth = points[0] + head @ [.024, 0, 0]
        out = {f"b{n}": (points[n], frame(points[n] - points[n + 1])) for n in range(SNAKE)}
        flick = max(np.sin(2 * np.pi * 3 * time), 0) * ((.35 * time + self.phase) % 1 < .35) * (self.calm < .5)
        return out | {"head": (points[0], head), "jaw": (points[0] + head @ [.001, 0, -.0016], head @ turned(pitch=-.75 * lunge - self.gulp * (.42 + .14 * np.sin(4 * time)))),
                      "tongue": (points[0] + head @ [.002 + .018 * flick, 0, -.0014], head @ turned(pitch=.25 * np.sin(19 * time) * flick))}

    def heron(self, place, m, speed, strike, target, dt, time):
        """Long legs that step, a neck that is folded like an S and shoots forward."""
        hip_height, stride = .39, .34
        base = np.array([place[0], place[1], ground(*place[:2])])
        if self.feet is None:
            self.feet = [base + m @ [0, .045 * side, 0] for side in (1, -1)]
            self.air = [0.0, 0.0]
        self.phase += dt * speed / stride * np.pi
        for k, side in enumerate((1, -1)):
            step = np.sin(self.phase + (0 if side > 0 else np.pi))
            home = base + m @ [stride * .42 * (speed > .02), .045 * side, 0]
            if step > 0 and speed > .02:  # this leg swings forward
                self.feet[k] += (home - self.feet[k]) * min(dt * 7, 1)
                self.air[k] = .11 * step
            else:
                self.air[k] *= max(1 - dt * 8, 0)
                if np.linalg.norm((self.feet[k] - base)[:2]) > .42:
                    self.feet[k] = base + m @ [0, .045 * side, 0]
            self.feet[k][2] = ground(*self.feet[k][:2])
        bob = .008 * np.sin(2 * self.phase) * (speed > .02)
        middle = base + [0, 0, hip_height + bob + .055]
        if strike > self.last:
            self.since, self.goal = 0.0, target
        self.last, self.since = strike, self.since + dt
        self.strike = np.interp(self.since, [0, .12, .28, .9], [0, 1, 1, 0])  # out like a spear, slowly back
        target = self.goal
        waits, sleeps = self.keen * (1 - self.calm), self.calm
        lean = m @ turned(pitch=.32 - .16 * waits + .22 * sleeps - .75 * self.strike)
        out = {"body": (middle, lean), "tail": (middle + lean @ [-.130, 0, .008], lean @ turned(pitch=-.08 + .05 * np.sin(1.1 * time)))}
        for k, side in enumerate((1, -1)):  # the wings open a little for balance
            out[f"wing{k}"] = middle + lean @ [.070, .048 * side, .040], lean @ turned(.10 * side * self.strike, 0, side * (.12 * self.strike + .01 * np.sin(1.6 * time)))
        start = middle + lean @ [.112, 0, .034]
        # Waiting it holds the head low over the water, asleep it draws it in between the shoulders, swallowing it lifts the bill.
        rest = start + m @ [.12 + .02 * np.sin(self.phase * 2) * (speed > .02) + .15 * waits - .07 * sleeps, 0,
                            .33 + .01 * np.sin(time * .7) * (1 - waits) - .13 * waits - .22 * sleeps + .02 * self.gulp * np.sin(5 * time)]
        reach = target if target is not None else start + m @ [.33, 0, -.45]
        way = reach - start
        goal = start + way * max(1 - .17 / (np.linalg.norm(way) + 1e-9), .2)
        goal = start + (goal - start) * min(1, .5 / (np.linalg.norm(goal - start) + 1e-9))
        head = rest + (goal - rest) * self.strike
        neck = self.neck(start, head, m, NECK * NECK_STEP / 1000)
        out |= {f"n{k}": (neck[k], frame(neck[k + 1] - neck[k], np.cross(neck[k + 1] - neck[k], m[:, 1]))) for k in range(NECK)}
        glance = .30 * np.sin(.5 * time) * (np.sin(.23 * time) > 0) * (1 - sleeps)
        look_at = m @ [1, glance + np.tan(self.gaze), -.12 - .38 * waits - .75 * sleeps + 1.0 * self.gulp] * (1 - self.strike) + (reach - head) / (np.linalg.norm(reach - head) + 1e-9) * self.strike
        skull = frame(look_at, np.cross(look_at, m[:, 1]))
        out |= {"head": (neck[-1], skull), "jaw": (neck[-1] + skull @ [.040, 0, -.0075], skull @ turned(pitch=-.30 * np.sin(np.pi * min(self.strike, 1)) ** 2))}
        self.mouth = neck[-1] + skull @ [.135, 0, -.004]
        for k, side in enumerate((1, -1)):
            hip = middle + m @ [-.03, .035 * side, -.045]
            foot = self.feet[k] + [0, 0, self.air[k] + .004]
            if k == 0:  # herons sleep on one leg
                up = sleeps * sleeps * (3 - 2 * sleeps)
                foot = foot + up * (hip + m @ [.045, -.012, -.105] - foot)
            knee = two_bones(hip, foot, THIGH / 1000, SHANK / 1000, m @ [-1, 0, 0])
            out |= {f"thigh{k}": (hip, frame(knee - hip, m[:, 0])), f"shank{k}": (knee, frame(foot - knee, m[:, 0])),
                    f"foot{k}": (foot - [0, 0, .004], m @ turned(pitch=-8 * self.air[k] - 1.1 * (sleeps if k == 0 else 0)))}
        return out

    @staticmethod
    def neck(start, end, m, length):
        """Points of an S-shaped neck of fixed length between shoulders and head."""
        t = np.linspace(0, 1, NECK + 1)[:, None]
        low, high = 0.0, .5
        for _ in range(14):  # find the bend that gives the right length
            bend = (low + high) / 2
            line = start + t * (end - start) + bend * (np.sin(2 * np.pi * t) * (m @ [1, 0, -.25]))
            if np.linalg.norm(np.diff(line, axis=0), axis=1).sum() < length:
                low = bend
            else:
                high = bend
        return line
