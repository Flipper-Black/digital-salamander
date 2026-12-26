"""The whole swamp: the physical salamander and eight other species, each with its own evolved instincts.

uv run ecosystem.py                  one day in eight swamps at once, without pictures: what did the animals do? About a minute
uv run ecosystem.py 3                the same for three days
uv run ecosystem.py --stormy         the same in one kind of weather: sunny, hazy, cloudy, foggy, rainy or stormy
uv run ecosystem.py --body           the same, but the first newt of every swamp moves with its muscles
uv run ecosystem.py --video          write ecosystem.mp4 and docs/swamp.png
uv run mjpython ecosystem.py --live  watch it (plain python on Linux and Windows)
"""
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import creatures
import instincts
import scene
import swamp
from body import DT, WATER_LEVEL
from landscape import HALF, current
from puppets import Puppet
from salamander import BITE, VIEWS, Salamander
from weather import KINDS
from wildlife import DAY, DOINGS, FLOOD, FOOD, MARGIN, REASONS, SAFETY, SHADE, SHELTER, SPECIES, SWAMP, TICK, WARMTH, Wildlife, daylight

RETURN = {"midge": 15, "snail": 40, "tadpole": 20, "damselfly": 20}  # s until a newborn takes a free place
RETURN_OTHERS = 45
PUSH = 5.0  # N per m that another body reaches into the newt's, at most 50 mN (chosen)
FOOD_ENERGY = {"midge": 30, "tadpole": 900, "snail": 300}  # J, rough estimates from their weight
NAMES = {"midge": "Midge larva", "snail": "Ramshorn snail", "tadpole": "Tadpole", "damselfly": "Damselfly",
         "dragonfly": "Dragonfly larva", "frog": "Iberian water frog", "salamander": "Ribbed newt",
         "snake": "Viperine snake", "heron": "Grey heron"}
SAYS = {"sleep": "sleeps", "wait": "waits", "search": "looks for prey", "hunt": "hunts", "graze": "grazes algae", "hide": "hides", "travel": "moves on",
        "chase": "chases a rival away"}
SPECIAL = {("midge", "sleep"): "rests in its tube", ("midge", "graze"): "leans out of its tube to feed", ("midge", "hide"): "pulls back into its tube",
           ("midge", "travel"): "looks for a new home", ("snail", "hide"): "pulls back into its shell", ("damselfly", "wait"): "sits on a stem",
           ("damselfly", "sleep"): "sleeps on a stem", ("damselfly", "graze"): "catches flies", ("dragonfly", "wait"): "lies in ambush",
           ("dragonfly", "hunt"): "stalks its prey", ("frog", "wait"): "sits and waits for flies", ("frog", "hide"): "flees into the water",
           ("salamander", "wait"): "waits on the bottom", ("salamander", "search"): "walks along the bottom", ("snake", "wait"): "lies in ambush",
           ("snake", "sleep"): "sleeps rolled up", ("heron", "sleep"): "sleeps on one leg", ("heron", "wait"): "stands still and waits",
           ("heron", "search"): "wades slowly", ("heron", "hunt"): "stalks its prey", ("heron", "travel"): "walks to another place"}

GOES = {WARMTH: "goes to a warmer place", SHADE: "goes to a cooler, darker place", FOOD: "goes to look for food elsewhere", SAFETY: "goes to a safer place",
        SHELTER: "looks for shelter"}
STAYS = {WARMTH: "warms up", SHADE: "stays where it is cool and dark", SAFETY: "stays where it feels safe", SHELTER: "waits out the bad weather"}


class Ecosystem:
    """Everything that happens, without a picture."""

    def __init__(self, seed=0, brains=None, hour=7, weather="changing"):
        self.life = Wildlife(SWAMP, seed=seed, everywhere=True, hour=hour, weather=weather)
        self.brains = brains or instincts.load()
        materials, things, files = swamp.solid()
        self.newt = Salamander(world=(materials, things), files=files)
        self.newt.floor = swamp.height
        self.me = self.life.index["salamander"][0]
        self.drive, self.flashed = (0.0, 0.0), -9.0
        self.births = 0  # of salamanders
        self.release()
        self.before = self.life.place[0].copy(), self.life.heading[0].copy()

    def release(self):
        """A new salamander starts where the rules of life have put it."""
        x, y, z = self.life.place[0, self.me]
        z = max(swamp.height(x, y) + .014, min(z, WATER_LEVEL - .05))
        self.newt.put(x, y, z, self.life.heading[0, self.me])
        self.births += 1

    def tick(self):
        """One decision of every animal, then 0.1 s of physics for the salamander."""
        life, newt, me = self.life, self.newt, self.me
        self.before = life.place[0].copy(), life.heading[0].copy()
        d = newt.data
        snout, chest = d.body("link0").xpos, d.body("link2").xpos
        life.place[0, me] = snout
        life.heading[0, me] = np.arctan2(*(snout - chest)[1::-1])
        life.speed[0, me] = np.linalg.norm(d.subtree_linvel[1, :2])
        life.air[0, me] = np.clip((newt.organs.blood.saturation("aorta") - .45) / .45, 0, 1)
        meals, pause = len(life.events), life.pause[0, me]
        wishes = life.step(self.brains, driven=[me])["salamander"][0, 0]
        if life.pause[0, me] > pause:
            newt.snap = BITE
        for *_, prey, eater in life.events[meals:]:
            if eater == me:
                newt.organs.stomach += FOOD_ENERGY[life.of[prey].name]
        life.gasping[0, me] = newt.organs.needs_air
        if newt.organs.exhausted and life.alive[0, me]:
            life.die(0, me, "exhausted")
        x, y = snout[:2]
        if x > HALF[0] - MARGIN and life.alive[0, me]:
            life.die(0, me, "swept away")
        away = [float(life.lookup("shore", x + a, y + b)) for a, b in ((0, 0), (.1, 0), (0, .1))]
        if away[0] > swamp.EDGE - .1 or max(abs(x) - HALF[0], abs(y) - HALF[1]) > -MARGIN:
            # Too far from the water. For the others the edge is like a wall.
            home = np.arctan2(away[0] - away[2], away[0] - away[1]) - life.heading[0, me]
            wishes = .6, np.sign(np.sin(home)), 0
        # Others bump into its body. They weigh little, so it is a nudge.
        d.xfrc_applied[d.body("link1").id, :2] = np.clip(life.shove[0, me] * PUSH, -.05, .05)
        self.drive = newt.obey(*wishes, swamp.height(*chest[:2])) if life.alive[0, me] else (0.0, 0.0)
        for name in SPECIES:
            if life.hatch(name, RETURN.get(name, RETURN_OTHERS))[0, 0] and name == "salamander":
                self.release()

    def step(self, count):
        # MuJoCo knows only one speed for all of the water, so it gets the one around the newt.
        x, y, z = self.newt.data.body("link2").xpos
        self.newt.model.opt.wind[:2] = np.ravel(current(np.array(x), np.array(y), z)) * (1 + FLOOD * self.life.sky.flood[0, 0]) if z < WATER_LEVEL else (0, 0)
        for _ in range(count):
            self.newt.step(*self.drive)

    def moment(self, part=1.0):
        """All that is needed to draw this moment. part runs from 0 to 1 between two decisions."""
        life, d = self.life, self.newt.data
        old, old_heading = self.before
        place = life.place[0].astype(float)
        near = np.linalg.norm(place - old, axis=1) < .3
        place[near] = old[near] + part * (place - old)[near]
        place[self.me] = d.body("link2").xpos
        turn = (life.heading[0] - old_heading + np.pi) % (2 * np.pi) - np.pi
        return {"time": life.time + part * TICK, "clock": (life.clock[0] + part * TICK) % DAY, "newt": (d.qpos.copy(), d.act.copy(), d.ctrl.copy()), "place": place, "heading": old_heading + part * turn,
                "speed": life.speed[0].copy(), "strike": np.maximum(life.strike[0] - part * TICK, 0) / .3,
                "target": life.target[0].copy(), "alive": life.alive[0].copy(), "doing": life.doing[0].copy(), "in_bed": life.in_bed[0].copy(),
                "busy": life.busy[0].copy(), "meal": life.meal[0].copy(), "fright": life.fright[0].copy(), "look": life.look[0].copy(), "nest": life.nest[0].astype(float), "gasps": life.gasping[0].copy(),
                "reason": life.reason[0].copy(), "stay": life.stay[0].copy(), "trip": life.trip[0].copy(), "weather": self.weather(part)}

    def weather(self, part=1.0):
        """The sky over the first world, for a picture. A flash of lightning lasts a fifth of a second."""
        sky, time = self.life.sky, self.life.time + part * TICK
        if sky.thunder[0, 0]:
            self.flashed = self.life.time
        return {"name": sky.names()[0] if sky.kind != "fine" else "fine", "time": time, "flash": float(max(1 - (time - self.flashed) / .2, 0)),
                **{key: float(getattr(sky, key)[0, 0]) for key in ("cloud", "fog", "rain", "wind", "flood")}}

    def pictures(self, frames):
        """One decision, then that many moments until the next one."""
        self.tick()
        steps = np.diff(np.linspace(0, round(TICK / DT), frames + 1).round().astype(int))
        for n, count in enumerate(steps, 1):
            self.step(count)
            yield self.moment(n / frames)


class Stage:
    """The swamp as you see it. Nothing happens here: it shows moments of an Ecosystem."""

    def __init__(self, life, seed=0):
        materials, things, files, _ = swamp.scenery()
        more, bodies, skins = creatures.xml()
        self.newt = Salamander(world=(materials + more, things + bodies, skins), files=files | creatures.assets(), drawn=True)
        self.model, self.data = m, _ = self.newt.model, self.newt.data
        self.scenery, self.drift, self.life, self.time = scene.Scenery(m), scene.Drift(seed), life, None
        m.light_diffuse[0], m.vis.headlight.ambient[:] = (.60, .59, .54), .42  # soft shadows, as under a light haze
        self.slots, self.actors, self.hunts, self.eaten = {}, {}, {}, set()
        for name, (joints, layers) in creatures.shapes().items():
            self.slots[name] = [(np.array([m.body(f"{name}{n:02d}_{joint}").mocapid[0] for joint in joints]),
                                 [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SKIN, f"{name}{n:02d}_{layer}") for layer in layers])
                                for n in range(creatures.SLOTS[name])]
        self.puppets = {animal: Puppet(name, n) for name in self.slots for n, animal in enumerate(life.index[name])}
        for _ in range(40):
            self.drift.step(.2)
        mujoco.mj_forward(m, self.data)  # so that everything has its place before the first picture

    def show(self, moment, camera, shape=16 / 9):
        """Put everything into place that this camera can see."""
        m, d = self.model, self.data
        dt = min(max(moment["time"] - self.time, 0), .1) if self.time is not None else 0
        self.time = moment["time"]
        self.drift.step(dt * (1 + FLOOD * moment["weather"]["flood"]))
        d.qpos[:], d.act[:], d.ctrl[:] = moment["newt"]
        place, strikes, there = moment["place"].copy(), moment["strike"], moment["alive"].copy()
        self.eaten.clear()
        for hunter in np.flatnonzero(strikes > 0):
            if hunter not in self.hunts or strikes[hunter] > self.hunts[hunter][0]:  # a new strike
                self.hunts[hunter] = strikes[hunter], moment["target"][hunter], place[moment["target"][hunter]].copy()
            self.hunts[hunter] = strikes[hunter], *self.hunts[hunter][1:]
        for hunter in np.flatnonzero(moment["busy"] > 0):  # caught: it hangs in the mouth until it is swallowed
            prey, s = moment["meal"][hunter], self.life.of[hunter]
            whole = 1 + s.chew * s.eats[self.life.of[prey].name]
            eaten = 1 - moment["busy"][hunter] / whole
            if not there[prey] and eaten < .8 and strikes[hunter] < .55:
                there[prey] = True
                spot = self.hunts[hunter][2] if hunter in self.hunts else place[prey]
                near = np.clip((.55 - strikes[hunter]) / .4, 0, 1) if s.name != "heron" else 1
                place[prey] = spot + near * (self.mouth(hunter, moment) - spot)
                self.eaten.add(prey)
        self.hunts = {hunter: hunt for hunter, hunt in self.hunts.items() if strikes[hunter] > 0}
        eye = camera.lookat - camera.distance * looks_along(camera)
        perched = []
        for name, slots in reversed(self.slots.items()):  # hunters first, so that prey can hang in their mouths
            mine = self.life.index[name]
            mine = mine[there[mine] & (mine != self.life.index["salamander"][0])]  # that one has its own body
            far = np.linalg.norm(place[mine] - .7 * camera.lookat - .3 * eye, axis=1)
            sight = 25 * SPECIES[name].length + 3 * camera.distance
            chosen = [a for a, f in sorted(zip(mine, far), key=lambda pair: pair[1])[:len(slots)] if f < sight]
            # An actor keeps its part as long as it is on the stage.
            old = self.actors.get(name, [None] * len(slots))
            cast = [a if a in chosen else None for a in old]
            for a in chosen:
                if a not in cast:
                    cast[cast.index(None)] = a
            self.actors[name] = cast
            for (joints, skins), a in zip(slots, cast):
                m.skin_group[skins] = 0 if a is not None else scene.HIDDEN
                if a is None:
                    continue
                if a in self.eaten:
                    place[a] = self.mouth(next(h for h in np.flatnonzero(moment["busy"] > 0) if moment["meal"][h] == a), moment) if not strikes[moment["meal"] == a].any() else place[a]
                doing = DOINGS[moment["doing"][a]]
                asleep = doing == "sleep" and moment["in_bed"][a]
                places, turns = self.puppets[a].pose(place[a], moment["heading"][a], float(moment["speed"][a]) * moment["alive"][a], strikes[a],
                                                     self.hunts[a][2] if a in self.hunts else None, dt, moment["time"],
                                                     doing, asleep, moment["busy"][a] > 0, moment["nest"][a],
                                                     place[moment["look"][a]] if moment["look"][a] >= 0 else None)
                if SPECIES[name].bed == "stem" and moment["in_bed"][a]:
                    perched.append(moment["nest"][a])
                d.mocap_pos[joints], d.mocap_quat[joints] = places, quaternions(turns)
        self.light(camera, moment["clock"], moment["weather"])
        self.scenery.show(camera, shape, perched)
        mujoco.mj_forward(m, d)

    def mouth(self, animal, moment):
        """Where prey goes in."""
        if animal == self.life.index["salamander"][0]:
            return self.data.body("link0").xpos + [0, 0, -.004]
        return getattr(self.puppets[animal], "mouth", moment["place"][animal])

    def light(self, camera, clock, weather):
        """Keep the sun above the place we look at. Close up the shadows are sharper but reach less far."""
        m, light = self.model, float(daylight(clock))
        m.light_diffuse[0] = np.array([.60, .59, .54]) * (.5 + .5 * light) * (1 + .25 * twilight(light), 1 - .05 * twilight(light), 1 - .45 * twilight(light))
        # Clouds and fog take the shadows away and scatter the light.
        dull = max(weather["cloud"], .8 * weather["fog"])
        m.light_diffuse[0] *= 1 - .75 * dull
        m.vis.headlight.ambient[:] = .42 + .08 * dull
        m.stat.extent = np.clip(1.1 * camera.distance, .15, 2.5)
        m.vis.map.znear, m.vis.map.zfar = .02 / m.stat.extent, 75 / m.stat.extent
        way = swamp.sun_way(clock / DAY * 24 if light > .5 else 12)
        m.light_pos[0] = camera.lookat + way * (1 + m.stat.extent)
        m.light_dir[0] = -way / np.linalg.norm(way)


def twilight(light):
    """1 at sunrise and sunset, 0 by day and at night."""
    return 4 * light * (1 - light)


def clock(moment):
    hour = moment["clock"] / DAY * 24
    return f"{int(hour):02d}:{int(hour * 6) % 6}0"


def says(life, moment, animal):
    """What an animal is doing right now, in words."""
    name, doing = life.of[animal].name, DOINGS[moment["doing"][animal]]
    if moment["busy"][animal] > 0:
        return f"eats a {NAMES[life.of[moment['meal'][animal]].name].lower()}".replace("a iberian", "an Iberian")
    if moment["gasps"][animal]:
        return "comes up for air"
    if moment["fright"][animal] > 0 and name not in ("midge", "snail", "frog"):
        return "takes fright and flees"
    if doing == "travel" and moment["trip"][animal] and moment["reason"][animal] in GOES:
        return GOES[moment["reason"][animal]]
    if doing == "wait" and moment["stay"][animal] > 0:
        return STAYS[moment["reason"][animal]]
    return SPECIAL.get((name, doing), SAYS[doing])


def quaternions(turns):
    out = np.zeros((len(turns), 4))
    for quat, turn in zip(out, np.ascontiguousarray(turns, float)):
        mujoco.mju_mat2Quat(quat, turn.ravel())
    return out


def looks_along(camera):
    e, a = np.radians([camera.elevation, camera.azimuth])
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


DIARY = ("frog", "salamander", "snake", "heron")  # one of each tells its day


def watch(seed, days, body, weather="changing"):
    """Let one swamp live and take notes: numbers for every species, who died of what, and the diary of some animals."""
    world = Ecosystem(seed=seed, weather=weather) if body else None
    life, brains = (world.life, None) if body else (Wildlife(SWAMP, seed=seed, everywhere=True, hour=7, weather=weather), instincts.load())
    did, lived = {name: np.zeros(len(DOINGS)) for name in SPECIES}, dict.fromkeys(SPECIES, 0.0)
    events = {name: np.zeros(4) for name in SPECIES}  # frights, quarrels, trips, m
    moods = {name: np.zeros(5 + len(REASONS)) for name in SPECIES}  # daylight, sunlight, degrees, strain, fear, trips for every reason
    diary, skies = {name: [] for name in DIARY}, dict.fromkeys(KINDS, 0)
    for _ in range(round(days * DAY / TICK)):
        before = life.place[0, :, :2].copy(), life.fright[0].copy(), life.anger[0].copy(), life.trip[0].copy()
        if body:
            world.tick()
            world.step(round(TICK / DT))
        else:
            life.step(brains)
            for name in SPECIES:
                life.hatch(name, RETURN.get(name, RETURN_OTHERS))
        way = np.linalg.norm(life.place[0, :, :2] - before[0], axis=1)
        news = life.fright[0] > before[1] + .1, (life.anger[0] > 0) & (before[2] <= 0), life.trip[0] & ~before[3], way * (way < .3)
        for name, mine in life.index.items():
            did[name] += np.bincount(life.doing[0, mine][life.alive[0, mine]], minlength=len(DOINGS))
            lived[name] += life.alive[0, mine].sum() * TICK / DAY
            events[name] += [new[mine].sum() for new in news]
            here, day = mine[life.alive[0, mine]], float(daylight(life.clock[0]))
            moods[name][:5] += [day * len(here), life.sunlit[0, here].sum(), life.heat[0, here].sum(), (life.strain[0, here] > .3).sum(), (life.fear[0, here] > .3).sum()]
            moods[name][5:] += np.bincount(life.reason[0, mine[news[2][mine]]], minlength=len(REASONS))
        skies[life.sky.names()[0]] += 1
        now = {"doing": life.doing[0], "busy": life.busy[0], "meal": life.meal[0], "gasps": life.gasping[0], "fright": life.fright[0], "reason": life.reason[0], "stay": life.stay[0],
               "trip": life.trip[0]}
        for name, lines in diary.items():
            animal = life.index[name][0]
            words = says(life, now, animal) if life.alive[0, animal] else "is dead"
            if not lines or lines[-1][1] != words:
                lines.append([clock({"clock": life.clock[0]}), words, 0])
            lines[-1][2] += TICK
    return did, lived, events, {name: eaten[0] for name, eaten in life.eaten.items()}, life.deaths, diary, moods, skies


def tell(lines, most=16):
    """The longest and the most exciting parts of a diary, in the order of the day."""
    exciting = ("eats", "chases", "takes fright", "flees", "is dead", "goes to", "warms", "cool", "safe", "shelter", "weather")
    worth = [seconds + 30 * any(word in words for word in exciting) for _, words, seconds in lines]
    out = []
    for n in sorted(np.argsort(worth)[::-1][:most]):
        if not out or out[-1][1] != lines[n][1]:
            newborn = out and out[-1][1] == "is dead"
            out.append([lines[n][0], "a new one " * bool(newborn) + lines[n][1], 0])
    return ", ".join(f"{when} {words}" for when, words, _ in out)


def report(days=1, swamps=8, body=False, weather="changing"):
    """What the animals do all day, in many swamps at the same time and faster than real time, without a picture."""
    start = time.time()
    with ProcessPoolExecutor(min(swamps, 8)) as pool:
        notes = list(pool.map(watch, range(swamps), [days] * swamps, [body] * swamps, [weather] * swamps))
    print(f"{days:g} day(s) in {swamps} swamps with {sum(SWAMP.values())} animals each, calculated in {time.time() - start:.0f} s. All numbers are simulated.")
    skies = {kind: sum(n[7][kind] for n in notes) for kind in KINDS}
    print("Weather: " + ", ".join(f"{kind} {100 * ticks / sum(skies.values()):.0f} %" for kind, ticks in skies.items() if ticks) + " of the time.")
    print(f"\n{'':11}|{'share of the time in %':^{7 * len(DOINGS)}}| per animal and day")
    print(f"{'':11}|" + "".join(f"{doing:>7}" for doing in DOINGS) + "|   prey frights quarrels  trips      m")
    for name in SPECIES:
        did, lived = sum(n[0][name] for n in notes), sum(n[1][name] for n in notes)
        frights, quarrels, trips, way = sum(n[2][name] for n in notes) / lived
        print(f"{name:11}|" + "".join(f"{100 * share:7.0f}" for share in did / did.sum())
              + f"|{sum(n[3][name] for n in notes) / lived:7.1f}{frights:8.1f}{quarrels:9.1f}{trips:7.1f}{way:7.1f}")
    print(f"\n{'':11}| sun: share  body  uneasy  afraid | what it was looking for when it moved on, in %")
    print(f"{'':11}|  of the day    °C       %       % |" + "".join(f"{reason:>8}" for reason in REASONS))
    for name in SPECIES:
        moods, ticks = sum(n[6][name] for n in notes), sum(n[0][name].sum() for n in notes)
        trips = moods[5:] / max(moods[5:].sum(), 1)
        body = f"{moods[2] / ticks:6.0f}" if SPECIES[name].likes else "  warm"
        print(f"{name:11}|{100 * moods[1] / moods[0]:12.0f}{body}{100 * moods[3] / ticks:8.0f}{100 * moods[4] / ticks:8.0f} |" + "".join(f"{100 * share:8.0f}" for share in trips))
    died = {}
    for n in notes:
        for key, count in n[4].items():
            died[key] = died.get(key, 0) + count
    print("\nDied, in all swamps together:")
    for name in SPECIES:
        causes = sorted(((count, cause) for (who, cause), count in died.items() if who == name), reverse=True)
        print(f"{name:11} " + (", ".join(f"{cause} {count}" for count, cause in causes) or "nobody"))
    print("\nOne animal of each, in the first swamp:")
    for name, lines in notes[0][5].items():
        print(f"{NAMES[name]}: {tell(lines)}.")


# How far the camera stays away, in m
DISTANCE = {"midge": .045, "snail": .10, "tadpole": .11, "damselfly": .13, "dragonfly": .13, "frog": .30, "salamander": .42,
            "snake": .6, "heron": 1.9}


def aim(camera, moment, animal, name, blend=1.0):
    target = moment["place"][animal] + [0, 0, {"heron": .40, "snail": .010}.get(name, 0)]
    camera.lookat[:] += blend * (target - camera.lookat)
    camera.distance += blend * (DISTANCE[name] - camera.distance)


def record(seed, seconds, frames=3):
    """Let the swamp live once and write everything down: (life, pictures)."""
    world, pictures = Ecosystem(seed=seed), []
    for _ in range(round(seconds / TICK)):
        pictures += world.pictures(frames)
    return world.life, pictures


class Studio:
    """Takes pictures of recorded moments."""

    def __init__(self, life, size):
        self.stage, self.size = Stage(life), size
        self.camera, self.options = mujoco.MjvCamera(), mujoco.MjvOption()
        self.renderer = mujoco.Renderer(self.stage.model, size[1], size[0], max_geom=20000)
        self.stage.newt.show("skin", self.options)

    def photo(self, picture, *lines):
        """The recorded moment as an image, with lines of (text, font, height)."""
        self.stage.show(picture, self.camera, self.size[0] / self.size[1])
        self.renderer.update_scene(self.stage.data, self.camera, self.options)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        scene.add_water(self.renderer.scene, self.stage.model, self.stage.drift, self.camera)
        scene.add_sky(self.renderer.scene, self.camera, float(daylight(picture["clock"])), picture["weather"])
        image = Image.fromarray(self.renderer.render())
        for text, font, y in lines:
            ImageDraw.Draw(image).text((28, y), text, font=font, fill="white", stroke_width=2, stroke_fill=(0, 0, 0))
        return image

    def seen(self, size):
        """Share of the animal in the middle of the picture that nothing hides, less if something fills a corner."""
        ahead, hit, free = looks_along(self.camera), np.zeros(1, np.int32), 0
        side = np.array([-ahead[1], ahead[0], 0]) / np.hypot(*ahead[:2])
        eye, corner = self.camera.lookat - self.camera.distance * ahead, .3 * self.camera.distance
        if eye[2] < swamp.height(*eye[:2]) + .015:
            return 0  # inside a bank
        groups = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        spots = [(0, 0), (-.35, .02), (.35, .02), (-.2, .1), (.2, .1), (0, .2), (-.1, .04), (.1, .04), (-.5, .05), (.5, .05)]
        for across, up in spots:
            way = self.camera.lookat + size * (across * side + up * np.cross(side, ahead)) - eye
            far = np.linalg.norm(way)
            hit_at = mujoco.mj_ray(self.stage.model, self.stage.data, eye, way / far, groups, 1, -1, hit)
            free += hit_at < 0 or hit_at > far - .08 * size - .003
        for across, up in ((-1.6, -1), (1.6, -1), (-1.6, 1), (1.6, 1)):
            way = self.camera.lookat + corner * (across * side + up * np.cross(side, ahead)) - eye
            far = np.linalg.norm(way)
            free -= 0 <= mujoco.mj_ray(self.stage.model, self.stage.data, eye, way / far, groups, 1, -1, hit) < .6 * far
        return free / len(spots)

    def best_view(self, pictures, animal):
        """(share seen, azimuth, elevation) of the camera angle from which plants hide the animal least."""
        name, camera = self.stage.life.of[animal].name, self.camera
        wet = pictures[0]["place"][animal, 2] < WATER_LEVEL and name != "heron"  # the water mirrors less from above
        angles = [(azimuth, elevation) for elevation in ((-46, -58, -70) if wet else (-14, -26, -40)) for azimuth in range(0, 360, 30)]
        score = np.ones(len(angles))
        for picture in pictures:
            aim(camera, picture, animal, name)
            for n, (camera.azimuth, camera.elevation) in enumerate(angles):
                self.stage.scenery.aside[:] = False
                self.stage.scenery.show(camera)
                score[n] = min(score[n], self.seen(SPECIES[name].length))  # the worst moment counts
        score += [.05 * np.cos(np.radians(a) - pictures[-1]["heading"][animal] - 2.4) for a, _ in angles]  # rather its face than its back
        best = int(score.argmax())
        return score[best], *angles[best]


FLIGHT = [((0, 0, 0), 17, -38, 90), ((-1.6, .8, 0), 8, -22, 125), ((-1.0, .6, 0), 5.5, -14, 150)]  # look at, distance, elevation, azimuth
RIVER = [((-6.0, 2.6, 0), 3.8, -22, 165), ((-5.0, 2.2, 0), 2.8, -30, 150)]


def fly(camera, path, part):
    """Move the camera along a path. part runs from 0 to 1."""
    part = part * part * (3 - 2 * part) * (len(path) - 1)
    table = np.array([(*look, *rest) for look, *rest in path], float)
    values = [np.interp(part, range(len(path)), column) for column in table.T]
    camera.lookat[:], camera.distance, camera.elevation, camera.azimuth = values[:3], *values[3:]


# What the film should show, if it happens: meals first, then these.
SHOWN = [("heron", "wait"), ("frog", "chase"), ("damselfly", "chase"), ("heron", "chase"), ("salamander", "search"), ("snake", "sleep"), ("heron", "sleep"), ("midge", "graze"), ("damselfly", "sleep"), ("frog", "wait"),
         ("salamander", "air"), ("damselfly", "wait"), ("tadpole", "graze"), ("dragonfly", "wait"), ("snake", "wait"), ("salamander", "sleep"), ("snail", "graze"),
         ("heron", "search"), ("dragonfly", "search"), ("damselfly", "graze"), ("frog", "sleep"), ("snake", "search"), ("midge", "sleep"), ("snail", "sleep"), ("tadpole", "sleep")]


def choose_scenes(studio, pictures, rate, before=3.5, after=2.0):
    """(start, end, animal or None, title, view): one day in order, everything once, always in clear view."""
    life, every = studio.stage.life, rate // 2
    seconds = [pictures[k] for k in range(0, len(pictures), every)]  # two looks per second are enough to choose
    alive, bed, doing, busy, gasps = (np.array([p[key] for p in seconds]) for key in ("alive", "in_bed", "doing", "busy", "gasps"))
    high = np.array([p["place"][:, 2] for p in seconds]) > WATER_LEVEL - .035
    wanted = []
    for moment, eater, prey, hunter in life.events:
        if hunter is not None and moment < pictures[-1]["time"] - 6:
            wanted.append((eater != "salamander", (eater, "eats", life.of[prey].name), moment, hunter))
    window = round((before + after) * 2)
    for rank, (name, what) in enumerate(SHOWN, 2):
        mine, now = life.index[name], DOINGS.index(what) if what != "air" else None
        does = gasps & high if what == "air" else (doing == now) & (busy == 0) & ~gasps & (bed | (what != "sleep"))
        long = np.lib.stride_tricks.sliding_window_view((does & alive)[:, mine], window, 0).mean(-1)
        times, who = np.nonzero(long >= {"air": .5, "chase": .2}.get(what, .9))
        some = np.random.default_rng(rank).permutation(len(times))
        if what != "sleep":  # better by day, when there is something to see
            some = some[np.argsort(daylight(times[some] / 2 + pictures[0]["clock"]) < .9, kind="stable")]
        some = some[:30 if name == "heron" else 14]
        wanted += [(rank, (name, what), times[k] / 2 + before, mine[who[k]]) for k in some]
    scenes, done = [(1, 11, None, "Morning in the swamp", FLIGHT), (113, 122, None, "Night falls", RIVER)], set()
    for _, kind, moment, animal in sorted(wanted, key=lambda w: w[0]):
        start, end = moment - before, moment + after + (kind[1] == "eats")
        if kind in done or start < 1 or end * rate >= len(pictures) or any(end > s[0] and start < s[1] for s in scenes):
            continue
        some = [pictures[round(t * rate)] for t in np.linspace(start, end, 4)]
        if all(picture["alive"][animal] for picture in some):
            share, *view = studio.best_view(some, animal)
            if share > (.95 if kind == ("heron", "wait") else .65):  # the waiting heron has to be seen well
                done.add(kind)
                scenes.append((start, end, animal, " ".join(kind), view))
    return sorted(scenes, key=lambda scene: scene[0])


def portraits(studio, pictures):
    """docs/swamp.png: the swamp and one animal of every species, at a moment when it can be seen well."""
    size, font, life, camera = studio.size, ImageFont.load_default(30), studio.stage.life, studio.camera
    sheet = Image.new("RGB", (size[0] * 2, size[1] * 5))
    fly(camera, RIVER, 0)
    sheet.paste(studio.photo(pictures[600], ("The swamp", font, 18)), (0, 0))
    for n, name in enumerate(SPECIES, 1):
        choices = [(k, animal) for k in range(600, min(len(pictures), 3100), 400) for animal in life.index[name][:5] if pictures[k]["alive"][animal]]
        views = [studio.best_view([pictures[k]], animal) for k, animal in choices]
        best = max(range(len(views)), key=lambda v: views[v][0])
        (k, animal), (_, azimuth, elevation) = choices[best], views[best]
        for picture in pictures[k - 30:k + 1]:  # the puppets need a run-up
            aim(camera, picture, animal, name)
            camera.distance = max(.7 * DISTANCE[name], .045)  # any closer and the ground is cut open
            camera.azimuth, camera.elevation = azimuth, elevation
            studio.stage.show(picture, camera)
        sheet.paste(studio.photo(pictures[k], (NAMES[name], font, 18)), (n % 2 * size[0], n // 2 * size[1]))
    sheet.save("docs/swamp.png")


def film(path, life, scenes, rate, size):
    """Render some scenes into one file. Every scene brings its own pictures, with a run-up of one second."""
    studio, fonts = Studio(life, size), (ImageFont.load_default(34), ImageFont.load_default(20))
    camera = studio.camera
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(rate), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "24", path], stdin=subprocess.PIPE)
    scenery = studio.stage.scenery

    def follow(n, picture, animal, view, length):
        if animal is None:
            fly(camera, view, np.clip(n / length, 0, 1))
        else:
            aim(camera, picture, animal, life.of[animal].name, .15 if n > -rate else 1)
            camera.azimuth, camera.elevation = view[0] + 2.5 * (n / rate - 3), view[1]

    for (_, _, animal, title, view), pictures in scenes:
        length = len(pictures) - rate
        scenery.fixed, scenery.aside = True, np.zeros(len(scenery.aside), bool)
        for n, picture in enumerate(pictures, -rate):
            follow(n, picture, animal, view, length)
            scenery.aside |= scenery.in_the_way(camera)
        name = life.of[animal].name if animal is not None else None
        for n, picture in enumerate(pictures, -rate):
            follow(n, picture, animal, view, length)
            if n < 0:
                studio.stage.show(picture, camera)
            else:
                words = (f"{NAMES[name]} {says(life, picture, animal)}", f"{SPECIES[name].latin}   {clock(picture)}") if name else (title, f"simulated   {clock(picture)}")
                ffmpeg.stdin.write(studio.photo(picture, *zip(words, fonts, (28, 70))).tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError("ffmpeg failed")


def video(seed=2, seconds=240, frames=3, size=(1280, 720), workers=3):
    life, pictures = record(seed, seconds, frames)
    rate = round(frames / TICK)
    studio = Studio(life, (800, 450))
    portraits(studio, pictures)
    scenes = choose_scenes(studio, pictures, rate)
    for start, end, animal, title, _ in scenes:
        print(f"{start:6.1f} to {end:6.1f} s  {life.of[animal].name if animal is not None else 'swamp'} {title}")
    scenes = [(scene, pictures[round((scene[0] - 1) * rate):round(scene[1] * rate)]) for scene in scenes]
    parts = [list(part) for part in np.array_split(np.arange(len(scenes)), workers)]
    with TemporaryDirectory() as folder, ProcessPoolExecutor(workers) as pool:
        files = [f"{folder}/{n}.mp4" for n in range(workers)]
        for job in [pool.submit(film, file, life, [scenes[k] for k in part], rate, size) for file, part in zip(files, parts)]:
            job.result()
        listing = Path(folder, "list.txt")
        listing.write_text("".join(f"file '{file}'\n" for file in files))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", "ecosystem.mp4"], check=True)


def live():
    import mujoco.viewer

    world = Ecosystem(seed=int(time.time()))
    stage = Stage(world.life)
    views, chosen, order = list(VIEWS), [0, 0], ["salamander", *[n for n in SPECIES if n != "salamander"]]

    def key(code):
        if code == ord("V"):
            chosen[0] += 1
        elif code in (262, 263):  # arrow keys
            chosen[1] += 1 if code == 262 else -1

    print("Arrow right / left: next animal, then the whole swamp. V: look inside the salamander. Mouse: turn and zoom.")
    stage.newt.organs, stage.newt.cord = world.newt.organs, world.newt.cord
    order.append("swamp")
    with mujoco.viewer.launch_passive(stage.model, stage.data, key_callback=key, show_left_ui=False, show_right_ui=False) as window:
        followed, frames, due = None, 3, time.time()
        window.cam.elevation, window.cam.azimuth, window.cam.distance = -32, 115, 1
        while window.is_running():
            for moment in world.pictures(frames):
                name = order[chosen[1] % len(order)]
                with window.lock():
                    if name == "swamp":
                        if followed != name:
                            fly(window.cam, FLIGHT, 1)
                    elif moment["alive"][world.life.index[name][0]]:
                        distance = window.cam.distance
                        aim(window.cam, moment, world.life.index[name][0], name, 1 if followed != name else .3)
                        if followed == name:
                            window.cam.distance = distance  # the mouse wheel decides
                    followed = name
                    stage.newt.organs = world.newt.organs  # a newborn has new ones
                    stage.show(moment, window.cam)
                    stage.newt.show(views[chosen[0] % len(views)], window.opt)
                    window.user_scn.ngeom = 0
                    window.user_scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
                    scene.add_water(window.user_scn, stage.model, stage.drift, window.cam)
                    scene.add_sky(window.user_scn, window.cam, float(daylight(moment["clock"])), moment["weather"])
                me = world.life.index[name][0] if name != "swamp" else None
                words = "The swamp" if me is None else f"{NAMES[name]} {says(world.life, moment, me)}" if moment["alive"][me] else f"{NAMES[name]} has died, another one comes soon"
                window.set_texts((mujoco.mjtFontScale.mjFONTSCALE_200, mujoco.mjtGridPos.mjGRID_TOPLEFT, words, f"{clock(moment)}, {moment['weather']['name']}"))
                window.sync()
                due = max(due + TICK / frames, time.time() - .2)
                time.sleep(max(0, due - time.time()))


if __name__ == "__main__":
    if "--live" in sys.argv:
        live()
    elif "--video" in sys.argv:
        video()
    else:
        kind = next((a[2:] for a in sys.argv if a[2:] in KINDS), "changing")  # --stormy: nothing but storm
        report(next((float(a) for a in sys.argv[1:] if a[0] != "-"), 1), body="--body" in sys.argv, weather=kind)
