"""The animals of the swamp as simple moving points with senses, hunger and enemies.

The same rules run while the animals evolve (instincts.py) and in the finished swamp (ecosystem.py). Many
worlds are calculated at once: arrays have the shape (worlds, animals). For evolution every world is one
place in the swamp, chosen by chance from swamp.PLACES. In the finished swamp all places are inhabited.

Behaviour has two parts, as in ethology. HOW an animal sleeps, waits, searches, hunts, grazes, hides or travels
is inborn and written down here (Wildlife.perform). WHEN it does what is decided by its small brain, and that has
evolved. Nobody tells the heron to wait: prey notices what moves, so waiting has to pay.

Who eats whom follows the literature in ECOSYSTEM.md. Speeds, viewing distances and the like are rough
values chosen here. Time is compressed: a day lasts four minutes, and a full stomach about as long.
"""
from dataclasses import dataclass, field
from functools import cache

import numpy as np

import swamp
from body import WATER_LEVEL
from weather import DAY, Weather

TICK = 0.1  # s between two decisions
DOINGS = ("sleep", "wait", "search", "hunt", "graze", "hide", "travel", "chase")
SLEEP, WAIT, SEARCH, HUNT, GRAZE, HIDE, TRAVEL, CHASE = range(len(DOINGS))
WISHES = (*DOINGS[:CHASE], "vigour", "steer")  # what a brain puts out: seven urges, how fast, and a pull to one side


def clip(values, low, high):
    """The same as np.clip, but several times faster for small arrays."""
    return np.minimum(np.maximum(values, low), high)


@cache
def table(options):
    return np.isin(np.arange(64), options)


def among(numbers, options):
    """np.isin for arrays of small numbers, several times faster."""
    return table(tuple(options))[numbers]


def daylight(clock):
    """0 at night, 1 by day, with about two hours of twilight between. clock in s, 0 is midnight."""
    return clip(.8 - 2 * np.cos(2 * np.pi * np.asarray(clock) / DAY), 0, 1)


@dataclass(frozen=True)
class Species:
    name: str
    latin: str
    count: int  # around one place
    length: float  # m
    home: str  # bottom, swim, both (water and land), wade or air
    speed: float  # m/s in water, or in the air
    walk: float  # m/s on land
    turn: float  # rad/s
    see: float  # m, how far it notices something that moves
    reach: float  # m, how far it can strike
    fast: float  # s until a full stomach is empty
    breath: float = 0.0  # s it can stay under water, 0 for animals that need no surface
    eats: dict = field(default_factory=dict)  # prey: share of a full stomach
    grazes: str = ""  # algae or gnats (tiny flies over the shore)
    bite: float = 1.0  # how well it can live on that
    defence: float = 1.0  # chance factor when a strike hits it
    smells: bool = False  # finds prey that keeps still or hides just as well
    can: str = ""  # what it does, from DOINGS
    bed: str = "here"  # where it sleeps: here, cover (between plants), land, stem or tube
    dark: float = 1.0  # share of its viewing distance that is left at night
    awake: str = "any"  # day, night or dusk (and dawn): its inner clock. It keeps the animal awake at this time
    pace: float = .5  # share of its speed when it searches
    rush: float = 1.0  # share of its speed when it goes for prey
    chew: float = 0.0  # s it would need to swallow a full stomach
    thick: float = .01  # m, radius of its body
    trail: float = 0.0  # m, how far the body reaches behind the point that moves
    roam: float = 1.0  # m, how far it goes when it moves on to another place
    patience: float = 40  # s until it has had enough of one place
    space: float = 0.0  # m, how close it lets others of its kind come. 0: it does not care
    likes: float = 0.0  # degrees Celsius its body works best at. 0: warm-blooded
    shy: float = 0.0  # 0 to 1, how much it avoids bright light
    exposed: float = 0.0  # 0 to 1, how much wind and rain trouble it
    moist: float = 0.0  # 0 to 1, how much its skin suffers from dry air on land


SPECIES = {s.name: s for s in (
    Species("midge", "Chironomus, larva", 24, .015, "bottom", .010, 0, 2.5, .10, 0, 300, grazes="algae",
            can="sleep graze hide travel", bed="tube", awake="night",
            thick=.001, trail=.01, roam=.4, patience=80, likes=18, shy=.5),
    Species("snail", "Planorbarius metidjensis", 7, .022, "bottom", .005, 0, .8, .05, 0, 500, grazes="algae",
            can="sleep graze hide travel",
            thick=.009, roam=.6, patience=90, likes=21),
    Species("tadpole", "Pelophylax perezi, larva", 12, .045, "swim", .14, 0, 5, .25, 0, 250, grazes="algae",
            can="sleep graze hide travel", dark=.6, pace=.3, awake="day",
            thick=.008, trail=.02, roam=2.5, patience=25, likes=24.5),
    Species("damselfly", "Ischnura graellsii", 9, .031, "air", .45, 0, 5, .35, 0, 300, grazes="gnats", bite=3,
            can="sleep wait graze hide travel", bed="stem", dark=.1, awake="day",
            thick=.004, trail=.02, roam=4, patience=15, space=.25, likes=27, exposed=1),
    Species("dragonfly", "Anax imperator, larva", 4, .05, "swim", .10, 0, 3.5, .35, .035, 450,
            eats={"midge": .15, "tadpole": .5}, can="sleep wait search hunt hide travel", bed="cover", dark=.6, pace=.3, rush=.4, chew=22, awake="dusk",
            thick=.006, trail=.03, roam=1.5, patience=40, space=.15, likes=22, shy=.3),
    Species("frog", "Pelophylax perezi", 3, .065, "both", .40, .45, 5, .8, .10, 400, 120,
            eats={"damselfly": .5}, grazes="gnats", bite=.25, can="sleep wait search hunt hide travel", dark=.6, awake="day", pace=.25, rush=.8, chew=3,
            thick=.022, roam=3, patience=45, space=.4, likes=24, moist=.25),
    Species("salamander", "Pleurodeles waltl", 1, .20, "both", .043, .030, .64, .35, .035, 500, 50,
            eats={"midge": .15, "tadpole": .4, "snail": .25}, defence=.2, smells=True,
            can="sleep wait search hunt hide travel", bed="cover", dark=.9, awake="night", pace=.55, rush=.8, chew=6,
            thick=.012, trail=.18, roam=2, patience=50, likes=18, shy=1, moist=1),
    Species("snake", "Natrix maura", 1, .60, "both", .30, .20, 2.5, .8, .06, 700, 90,
            eats={"tadpole": .3, "frog": .8, "salamander": .9}, can="sleep wait search hunt hide travel", bed="land", dark=.35, awake="day", pace=.35, chew=18,
            thick=.011, trail=.35, roam=6, patience=40, likes=26, exposed=.6),
    Species("heron", "Ardea cinerea", 1, .90, "wade", .30, .35, 1.6, 1.6, .28, 400,
            eats={"tadpole": .15, "frog": .5, "salamander": .7, "snake": .8}, can="sleep wait search hunt travel", dark=.45, awake="day", pace=.45, rush=.3, chew=10,
            thick=.05, roam=7, patience=35, space=1.5, exposed=.4),
)}
# Animals in the whole swamp, about as dense as in the ponds where they evolve. Nature has far more midge larvae and tadpoles.
SWAMP = {"midge": 310, "snail": 90, "tadpole": 160, "damselfly": 80, "dragonfly": 45, "frog": 36, "salamander": 8, "snake": 6, "heron": 3}
ENEMIES = {name: tuple(s.name for s in SPECIES.values() if name in s.eats) for name in SPECIES}

SENSES = ("prey ahead", "prey left", "prey above", "prey near", "enemy ahead", "enemy left", "enemy above", "enemy near",
          "food here", "more food ahead", "more food left", "hidden", "cover ahead", "cover left", "ground height",
          "uphill ahead", "uphill left", "height over ground", "hunger", "out of breath", "current ahead", "current left",
          "restlessness", "always on", "daylight", "tiredness", "time at it",
          "other ahead", "other left", "other near", "something comes", "own kind ahead", "own kind left", "crowd", "touched",
          "boldness", "liveliness", "boredom", "good place ahead", "good place left", "bad place ahead", "bad place left",
          "warmth", "sun here", "better ahead", "better left", "fear", "danger here", "rain", "wind", "fog")

GRID = 0.05  # m, cells of the pasture
MARGIN = 0.3  # m, animals stay this far from the edge of the land
STRIKE_CHANCE, STRIKE_PAUSE = 0.8, 1.0  # chosen
STALK = 2  # reaches, a wading hunter goes for prey that is closer (chosen)
DODGE = .35  # chance factor when the prey has already noticed the hunter (chosen)
AWAKE, ASLEEP = .62 * DAY, .3 * DAY  # s until a rested animal must sleep, and until a tired one is rested (chosen)
LEAD = .3  # what an animal is doing right now has this lead over its other urges, so that it does not waver
BIG = .3  # m, a strike of an animal this long frightens everything around
NEAR, FRESH = 12, 5  # every animal keeps an eye on this many others, and looks for new ones after this many ticks
PEACE = 15.0  # s after a quarrel until the next one (chosen)
REASONS = ("curious", "warmth", "shade", "food", "safety", "bed", "shelter")  # why an animal sets out for another place
CURIOUS, WARMTH, SHADE, FOOD, SAFETY, BED, SHELTER = range(len(REASONS))
SMELL, FADES = .5, 90.0  # m, cells of the map with the scent of hunters, and s until it has faded (chosen)
FLOOD = .8  # how much faster the rivers run after heavy rain (chosen)
CALM = 25.0  # s until most of a fear is gone (chosen)
QUIET = .1  # m/s, a wading animal that is faster makes waves. They frighten its prey and hide it, the more the faster it is


class Wildlife:
    def __init__(self, counts, ponds=1, seed=0, twins=1, everywhere=False, hour=None, weather="fine"):
        """counts: {species: number}. twins neighbouring worlds start exactly alike, so brains can be compared fairly.

        everywhere spreads the animals over the whole swamp. The first count of every species lives around the first place.
        hour is the time of day at the start. Without it every world starts at another hour.
        weather is "changing", one of weather.KINDS for ever, or "fine": no clouds, no wind.
        """
        self.names, self.rng, self.twins = list(counts), np.random.default_rng(seed), twins
        kinds = np.repeat(np.arange(len(counts)), list(counts.values()))
        self.index = {name: np.flatnonzero(kinds == n) for n, name in enumerate(counts)}
        self.of = [SPECIES[self.names[k]] for k in kinds]
        self.kind, self.food = kinds, [[n for n, prey in enumerate(self.names) if prey in SPECIES[name].eats] for name in self.names]

        def per_animal(value):
            return np.array([value(s) for s in self.of], np.float32)

        self.length, self.fast = per_animal(lambda s: s.length), per_animal(lambda s: s.fast)
        self.speed_wet, self.speed_dry = per_animal(lambda s: s.speed), per_animal(lambda s: s.walk)
        self.turning, self.breath = per_animal(lambda s: s.turn), per_animal(lambda s: s.breath)
        self.home = np.array([s.home for s in self.of])
        self.thick, self.trail = per_animal(lambda s: s.thick), per_animal(lambda s: s.trail)
        self.mass = self.thick**2 * (self.trail + 2 * self.thick)  # only the proportions count
        self.dark = per_animal(lambda s: s.dark)
        self.tall = self.home == "wade"
        self.smells = np.array([s.smells for s in self.of])
        if everywhere:
            where = np.zeros((1, len(kinds)), int)
            for name, mine in self.index.items():
                rest = np.arange(max(len(mine) - SPECIES[name].count, 0))
                where[:, mine[SPECIES[name].count:]] = 1 + rest % (len(swamp.PLACES) - 1)
        else:
            where = np.repeat(self.rng.integers(len(swamp.PLACES), size=(ponds // twins, 1)), len(kinds), 1)
        self.middle = np.array(swamp.PLACES, float)[where]  # (worlds without twins, animals, 2)
        self.span = np.repeat([[2.6, 2.0]], len(kinds), 0)
        if everywhere:  # only the first group starts around the first place, all others anywhere
            others = where[0] > 0
            self.middle[:, others], self.span[others] = 0, swamp.HALF
        shape = (ponds, len(kinds))
        self.place = np.zeros((*shape, 3), np.float32)
        self.heading, self.speed, self.pause, self.restless, self.strike = (np.zeros(shape, np.float32) for _ in range(5))
        self.belly, self.air = np.ones(shape, np.float32), np.ones(shape, np.float32)
        # tired: 0 to 1. since: s it has been doing the same. busy: s it still has to chew. fright: s it still flees.
        self.tired, self.since, self.busy, self.fright = (np.zeros(shape, np.float32) for _ in range(4))
        self.doing = np.repeat([[DOINGS.index(s.can.split()[1]) for s in self.of]], ponds, 0)
        self.rested = np.zeros(shape, bool)  # it has slept enough and cannot sleep yet
        self.in_bed, self.gasping = np.zeros(shape, bool), np.zeros(shape, bool)  # lies at its sleeping place; comes up for air
        # Character, for a whole life: -1.5 to 1.5. bored: 1 when it has had enough of this place. trip: it is on its way to goal.
        self.bold, self.lively, self.bored, self.used, self.touched, self.anger = (np.zeros(shape, np.float32) for _ in range(6))
        self.trip = np.zeros(shape, bool)
        self.goal, self.anchor, self.menace, self.good_at, self.bad_at = (np.zeros((*shape, 2), np.float32) for _ in range(5))
        self.good, self.bad = np.zeros(shape, np.float32), np.zeros(shape, np.float32)  # how fresh the two memories are
        self.look = np.full(shape, -1)  # whom it is looking at
        self.shove = np.zeros((*shape, 2), np.float32)  # m, how far others have pushed it in this tick
        # heat: temperature of the body. strain: how badly this place suits it, 0 is fine. fit: share of its full strength
        # at this temperature. fear: 0 to 1, it lasts much longer than a fright. stay: s it remains where it has gone for a reason.
        self.heat, self.strain, self.fear, self.stay, self.sunlit = (np.zeros(shape, np.float32) for _ in range(5))
        self.fit, self.reason = np.ones(shape, np.float32), np.zeros(shape, int)
        self.scent = np.zeros((ponds, len(counts), *(np.ceil(2 * swamp.HALF[::-1] / SMELL).astype(int) + 1)), np.float32)
        self.hunters = np.flatnonzero([bool(s.eats) for s in self.of])
        self.shades = swamp.shades()
        self.meal, self.nest = np.zeros(shape, int), np.zeros((*shape, 3), np.float32)  # what it chews; its tube or perch
        hours = np.full(ponds // twins, hour) if hour is not None else self.rng.uniform(0, 24, ponds // twins)
        self.clock = np.repeat(hours * DAY / 24, twins)  # s since midnight
        self.sky = Weather(hours, twins, seed, weather)
        self.alive, self.away = np.ones(shape, bool), np.zeros(shape, np.float32)
        self.eaten = {name: np.zeros(ponds, int) for name in counts}  # meals of every species
        self.deaths = {}  # (species, cause): number, over all ponds
        self.events = []  # (time, cause, animal, eater) in the first pond: causes are species, hunger and so on
        self.time = 0.0
        self.maps = swamp.maps()
        self.flat = {name: (values.ravel(), *values.shape[::-1]) for name, values in self.maps.items()}
        x, y = (np.arange(-h, h + GRID / 2, GRID) for h in swamp.HALF)
        ground, away, sand = (swamp.look(self.maps[name], *np.meshgrid(x, y)) for name in ("ground", "shore", "sand"))
        clouds = 0.5 + 0.5 * swamp.noise(np.stack([*np.meshgrid(x, y), np.zeros(ground.shape)], -1).reshape(-1, 3), .5, 9).reshape(ground.shape)
        # Sand moves in every flood, so little grows on it.
        algae = (ground < WATER_LEVEL - .02) * clip(1.6 * clouds - .2, .05, 1) * (1 - .8 * clip(sand / .02, 0, 1))
        gnats = (np.abs(away) < .3) * clip(1.6 * clouds - .2, 0, 1)
        self.rich = {"algae": algae.astype(np.float32), "gnats": gnats.astype(np.float32)}
        self.pasture = {kind: np.repeat(full[None], ponds, 0) for kind, full in self.rich.items()
                        if any(s.grazes == kind for s in self.of)}
        for name in counts:
            self.settle(name, np.ones((ponds, len(self.index[name])), bool))
        if everywhere:  # later newborns appear anywhere
            self.middle[:], self.span[:] = 0, swamp.HALF

    # ------------------------------------------------------------ places

    def lookup(self, name, x, y):
        """Value of a map at any place, between its grid points, like landscape.look. For several maps give their names in a tuple.

        All maps but the ground have the same grid, so only the ground must be looked up on its own.
        """
        names = (name,) if isinstance(name, str) else name
        flat, wide, high = self.flat[names[0]]
        size = 2 * swamp.HALF[0] / (wide - 1)
        u, v = clip((x + swamp.HALF[0]) / size, 0, wide - 1.001), clip((y + swamp.HALF[1]) / size, 0, high - 1.001)
        i, j = u.astype(int), v.astype(int)
        u, v = u - i, v - j
        k, a, b, c, d = j * wide + i, (1 - v) * (1 - u), (1 - v) * u, v * (1 - u), v * u
        out = []
        for n in names:
            flat = self.flat[n][0]
            out.append((a * flat.take(k) + b * flat.take(k + 1) + c * flat.take(k + wide) + d * flat.take(k + wide + 1)).astype(np.float32))
        return out[0] if isinstance(name, str) else out

    def fits(self, home, x, y, length):
        """Can an animal with this way of life be here?"""
        deep, (away, trunks) = WATER_LEVEL - self.lookup("ground", x, y), self.lookup(("shore", "trunks"), x, y)
        inside = (np.abs(x) < swamp.HALF[0] - MARGIN) & (np.abs(y) < swamp.HALF[1] - MARGIN)
        return inside & (trunks < .5) & {"bottom": deep > .015, "swim": deep > np.maximum(length * .6, .02), "both": away < swamp.EDGE,
                         "wade": (deep < .2) & (away < swamp.EDGE), "air": away < .55}[home]

    def current(self, name, x, y, z):
        """How fast the water carries an animal. Those that live on the bottom hold on."""
        if SPECIES[name].home not in ("swim", "both"):
            return np.zeros((2, *np.shape(x)), np.float32)
        floor = self.lookup("ground", x, y)
        part = clip((z - floor) / (.3 * np.maximum(WATER_LEVEL - floor, .02)), .25, 1) * (floor < WATER_LEVEL)
        part = part * (1 + FLOOD * self.sky.flood)
        vx, vy = self.lookup(("flow_x", "flow_y"), x, y)
        return vx * part, vy * part

    def sun(self, x, y, world=slice(None)):
        """Share of the full sunlight that reaches a place between trees and reeds."""
        clock = self.clock[world, None] if isinstance(world, slice) else self.clock[world]
        hour = clip(np.round(clock / DAY * 24).astype(int) - swamp.SHADE_HOURS[0], 0, len(self.shades) - 1)
        i, j = (clip(np.round((v + h) / swamp.SHADE_GRID).astype(int), 0, n - 1) for v, h, n in zip((y, x), swamp.HALF[::-1], self.shades.shape[1:]))
        return daylight(clock) * (1 - self.shades[hour, i, j]) * (1 - .9 * self.sky.cloud[world]) * (1 - .7 * self.sky.fog[world])

    def shelter(self, x, y):
        """Where wind and rain do not reach: under trees, between reeds and beside stones. 0 to 1."""
        i, j = (clip(np.round((v + h) / swamp.SHADE_GRID).astype(int), 0, n - 1) for v, h, n in zip((y, x), swamp.HALF[::-1], self.shades.shape[1:]))
        return np.maximum(np.minimum(self.shades[12 - swamp.SHADE_HOURS[0], i, j] / .6, 1), self.lookup("cover", x, y) > .5)

    def batters(self, name, x, y, world=slice(None)):
        """How badly wind and rain, or dry air, trouble a species at a place. 0 is fine, 1 is hard to bear."""
        s, sky, out = SPECIES[name], self.sky, np.zeros(np.shape(x), np.float32)
        if s.exposed and sky.rough[world].any():
            out = out + s.exposed * sky.rough[world] * (1 - self.shelter(x, y))
        if s.moist:  # damp skin dries on land
            out = out + s.moist * (self.lookup("ground", x, y) > WATER_LEVEL) * (1 - self.damp(world))
        return out

    def damp(self, world=slice(None)):
        """How damp the air is over the land, 0 to 1. Rain and fog make it wet, and at night there is dew."""
        dark = 1 - daylight(self.clock[world, None] if isinstance(world, slice) else self.clock[world])
        return np.minimum(np.maximum(np.maximum(1.5 * self.sky.rain[world], self.sky.fog[world]), .4 * dark), 1)

    def climate(self, name, x, y, sun, world=slice(None), ground=None):
        """Temperature that an animal reaches at a place. A mild day in spring, all numbers chosen.

        Air is warmest at three, water an hour later. Shallow water in the sun gets warm, deep water stays cool all day.
        """
        turn = 2 * np.pi * (self.clock[world, None] if isinstance(world, slice) else self.clock[world]) / DAY
        cloud, flood, wind = (v[world] for v in (self.sky.cloud, self.sky.flood, self.sky.wind))
        # Clouds take the heat from the day and keep the night warm, rain cools, and wind blows the warmth of the sun away.
        air = 20 + 6 * (1 - .5 * cloud) * np.cos(turn - 2 * np.pi * 15 / 24) + 9 * sun * (1 - .4 * wind) - 4 * flood
        deep = np.maximum(WATER_LEVEL - (self.lookup("ground", x, y) if ground is None else ground), 0)
        shallow = np.exp(-deep / .12)
        water = 19 + (1 + 4 * shallow) * (1 - .4 * cloud) * np.cos(turn - 2 * np.pi * 16 / 24) + 4 * shallow * sun - 1.5 * shallow * flood
        return water if SPECIES[name].home in ("bottom", "swim") else np.where(deep > .01, water, air) if SPECIES[name].home == "both" else air

    def suffers(self, name, heat, sun):
        """How badly a temperature and the light suit a species. 0 is fine, 1 is hard to bear."""
        s = SPECIES[name]
        return clip((np.abs(heat - s.likes) - 1.5) / 5, 0, 1.5) * (s.likes > 0) + s.shy * sun

    def danger(self, name, x, y, world=None):
        """How strongly a place smells of its hunters, 0 to 1. Only animals that live in the water can smell that."""
        kinds = [self.names.index(enemy) for enemy in ENEMIES[name] if enemy in self.names]
        if not kinds or not (SPECIES[name].home in ("bottom", "swim") or SPECIES[name].smells):
            return np.zeros(np.shape(x), np.float32)
        i, j = (clip(np.round((v + h) / SMELL).astype(int), 0, n - 1) for v, h, n in zip((y, x), swamp.HALF[::-1], self.scent.shape[2:]))
        world = np.arange(len(self.scent))[:, None] if world is None else world
        return np.minimum(sum(self.scent[world, kind, i, j] for kind in kinds), 1)

    def settle(self, name, who):
        """Put animals (a mask over ponds and members of the species) at new random places."""
        mine, s = self.index[name], SPECIES[name]
        groups = (len(who) // self.twins, len(mine))

        def alike(values):
            return np.repeat(values, self.twins, axis=0)

        x, y = np.zeros(groups), np.zeros(groups)
        todo = np.ones(groups, bool)
        while todo.any():
            spot = self.rng.uniform(-1, 1, (2, *groups)) * self.span[mine].T[:, None] + np.moveaxis(self.middle[:, mine], -1, 0)
            fine = todo & self.fits(s.home, *spot, s.length)
            if name == "salamander":  # in spring the adults live in the water
                fine &= WATER_LEVEL - self.lookup("ground", *spot) > .12
            elif s.home in ("both", "wade", "air"):
                fine &= np.abs(self.lookup("shore", *spot)) < .35
            if s.home == "swim" or name == "salamander":  # still water
                fine &= np.hypot(*self.lookup(("flow_x", "flow_y"), *spot)) < .015
            x[fine], y[fine] = spot[0][fine], spot[1][fine]
            todo &= ~fine
        new = {"heading": self.rng.uniform(-np.pi, np.pi, groups), "belly": self.rng.uniform(.4, .8, groups),
               "restless": self.rng.normal(0, 1, groups), "tired": self.rng.uniform(.1, .6, groups),
               "bold": clip(self.rng.normal(0, 1, groups), -1.5, 1.5), "lively": clip(self.rng.normal(0, 1, groups), -1.5, 1.5),
               "bored": self.rng.uniform(0, .8, groups)}
        new |= {key: np.zeros(groups) for key in ("since", "busy", "fright", "used", "touched", "anger", "good", "bad", "trip", "fear", "stay")}
        for key, values in new.items():
            array = getattr(self, key)
            array[:, mine] = np.where(who, alike(values), array[:, mine])
        low, high = self.levels(name, x, y)
        z = low + (high - low) * self.rng.uniform(0, .5, groups)
        self.place[:, mine] = np.where(who[..., None], alike(np.stack([x, y, z], -1)), self.place[:, mine])
        self.nest[:, mine] = np.where(who[..., None], self.perch(name) if s.bed == "stem" else self.place[:, mine], self.nest[:, mine])
        self.anchor[:, mine] = np.where(who[..., None], self.place[:, mine, :2], self.anchor[:, mine])
        self.air[:, mine] = np.where(who, 1, self.air[:, mine])
        px, py = self.place[:, mine, 0], self.place[:, mine, 1]
        self.heat[:, mine] = np.where(who, self.climate(name, px, py, self.sun(px, py)), self.heat[:, mine])
        self.speed[:, mine] = np.where(who, 0, self.speed[:, mine])
        self.alive[:, mine] |= who

    def levels(self, name, x, y):
        """Lowest and highest place of the body."""
        s, ground = SPECIES[name], self.lookup("ground", x, y)
        if s.home == "air":
            floor = np.maximum(ground, WATER_LEVEL)
            return floor + .05, floor + .5
        low = ground + {"bottom": .15, "swim": .25, "both": .18, "wade": 0}[s.home] * min(s.length, .08)
        return low, np.maximum(low, WATER_LEVEL - .004) if s.home in ("swim", "both") else low

    # ------------------------------------------------------------ senses

    def meet(self):
        """Who matters to whom: for every animal the closest others. Large ones, prey and enemies count from farther away."""
        self.around = {}
        for name, mine in self.index.items():
            s = SPECIES[name]
            way = self.place[:, None, :, :2] - self.place[:, mine, None, :2]
            rank = np.hypot(way[..., 0], way[..., 1]) / clip(np.sqrt(self.length / s.length), .5, 3)
            weight = np.array([.2 if other in ENEMIES[name] else .5 if other in s.eats else 1 for other in self.names], np.float32)
            rank = rank * weight[self.kind] + 50 * ~self.alive[:, None]
            rank[:, np.arange(len(mine)), mine] = 1e3
            count = min(NEAR, len(self.of) - 1)
            self.around[name] = np.argpartition(rank, max(count - 1, 0), -1)[..., :count] if count else np.zeros((*rank.shape[:2], 1), int)

    def nearest(self, name, others, visible):
        """The most conspicuous of some species: (ahead, left, above, near), its number, its distance and the angle to it."""
        mine, ids = self.index[name], self.around[name]
        world, first = np.arange(len(ids))[:, None, None], (np.arange(len(ids))[:, None], np.arange(len(mine))[None])
        wanted = among(self.kind, [n for n, other in enumerate(self.names) if other in others])
        if not wanted.any():
            nothing = np.zeros((len(self.place), len(mine)), np.float32)
            return np.zeros((*nothing.shape, 4), np.float32), nothing.astype(int), nothing + 9, nothing
        there = self.place[world, ids]
        way = there - self.place[:, mine, None]
        # A heron stands in the water and looks down, so height does not count, but depth hides the prey.
        level = np.where(self.tall[ids] | self.tall[mine[0]], 0, way[..., 2])
        far = np.sqrt(way[..., 0] ** 2 + way[..., 1] ** 2 + level**2) + 1e-6
        # Large animals are noticed from farther away.
        seen = visible[world, ids] * clip(np.sqrt(self.length[ids] / self.length[mine[0]]), 1, 3)
        if self.tall[mine[0]]:
            seen = seen * clip(1 - (WATER_LEVEL - there[..., 2]) / .35, 0, 1)
        sight = SPECIES[name].see * self.sharp[:, mine]
        near = np.where(self.alive[world, ids] & wanted[ids] & (ids != mine[:, None]), 1 - far / (sight[..., None] * seen + 1e-6), -1)
        best = near.argmax(-1)
        near, far, level = (values[*first, best] for values in (near, far, level))
        x, y = way[*first, best, 0], way[*first, best, 1]
        angle = np.arctan2(y, x) - self.heading[:, mine]
        near = np.maximum(near, 0)
        some = near > 0
        flat = np.hypot(x, y) / far
        channels = np.stack([some * np.cos(angle) * flat, some * np.sin(angle) * flat, some * level / far, near], -1)
        return channels, ids[*first, best], np.where(some, far, 9), (angle + np.pi) % (2 * np.pi) - np.pi

    def feel(self, name):
        """Everything one species notices: (ponds, animals, senses). Also remembers its prey for the strike."""
        s, mine = SPECIES[name], self.index[name]
        x, y, z = np.moveaxis(self.place[:, mine], -1, 0)
        a = self.heading[:, mine]
        out = np.zeros((*x.shape, len(SENSES)), np.float32)
        out[..., 0:4], self.target[:, mine], self.gap[:, mine], self.aim[:, mine] = self.nearest(
            name, s.eats, np.ones_like(self.visible) if s.smells else self.visible)
        out[..., 4:8] = self.nearest(name, ENEMIES[name], self.visible)[0]
        ahead = max(1.5 * s.length, .06)
        front = x + ahead * np.cos(a), y + ahead * np.sin(a)
        left = x - ahead * np.sin(a), y + ahead * np.cos(a)
        right = x + ahead * np.sin(a), y - ahead * np.cos(a)
        ground, ground_front, ground_left, ground_right = self.lookup("ground", *(np.stack(v) for v in zip((x, y), front, left, right)))
        if s.grazes:
            here = self.graze(s.grazes, x, y)
            out[..., 8] = here
            out[..., 9] = self.graze(s.grazes, *front) - here
            out[..., 10] = self.graze(s.grazes, *left) - self.graze(s.grazes, *right)
        cx, cy = self.lookup(("cover_x", "cover_y"), x, y)
        far = np.hypot(cx, cy) + 1e-6
        out[..., 11] = self.hidden[:, mine]
        close = clip(1 - far / .6, 0, 1) / far
        out[..., 12] = close * (cx * np.cos(a) + cy * np.sin(a))
        out[..., 13] = close * (cy * np.cos(a) - cx * np.sin(a))
        out[..., 14] = clip((ground - WATER_LEVEL) / .2, -1, 1)
        out[..., 15] = clip((ground_front - ground) / ahead * 2, -1, 1)
        out[..., 16] = clip((ground_left - ground_right) / ahead, -1, 1)
        out[..., 17] = clip((z - ground) / .2, 0, 1)
        out[..., 18] = 1 - self.belly[:, mine]
        out[..., 19] = 1 - self.air[:, mine] if s.breath else 0
        vx, vy = self.current(name, x, y, z)
        out[..., 20] = (vx * np.cos(a) + vy * np.sin(a)) / .06
        out[..., 21] = (vy * np.cos(a) - vx * np.sin(a)) / .06
        out[..., 22] = self.restless[:, mine]
        out[..., 23] = 1
        out[..., 24] = self.light * (1 - .5 * self.sky.cloud) * (1 - .3 * self.sky.fog)
        out[..., 48], out[..., 49], out[..., 50] = self.sky.rain, self.sky.wind, self.sky.fog
        out[..., 25] = self.tired[:, mine]
        out[..., 26] = np.minimum(self.since[:, mine] / 20, 1)
        out[..., 27:35] = self.notice(name)
        out[..., 35], out[..., 36], out[..., 37] = self.bold[:, mine], self.lively[:, mine], np.minimum(self.bored[:, mine], 1.5)
        for n, (spot, fresh) in enumerate(((self.good_at, self.good), (self.bad_at, self.bad))):  # what it remembers
            wx, wy = spot[:, mine, 0] - x, spot[:, mine, 1] - y
            weight = fresh[:, mine] / (np.hypot(wx, wy) + .2)
            out[..., 38 + 2 * n], out[..., 39 + 2 * n] = weight * (wx * np.cos(a) + wy * np.sin(a)), weight * (wy * np.cos(a) - wx * np.sin(a))
        # Warmth, sun and shade, and in which direction it gets better. Under plants and beside stones there is hardly any light.
        cx, cy = .4 * np.cos(a), .4 * np.sin(a)
        px, py = np.stack([x, x + cx, x - cy, x + cy]), np.stack([y, y + cy, y + cx, y - cx])
        sun = self.sun(px, py)
        lit = sun[0] * (1 - .7 * self.hidden[:, mine]) * (np.where(self.in_bed[:, mine], .2, 1) if s.bed == "tube" else 1)
        self.sunlit[:, mine] = lit
        out[..., 43] = lit
        if s.likes:
            heat = self.heat[:, mine]
            heat += (self.climate(name, x, y, lit, ground=ground) - heat) * TICK / (1 + 8 * s.length)  # large bodies take longer
            self.heat[:, mine] = heat
            self.fit[:, mine] = np.exp(-(((heat - s.likes) / 8) ** 2))
            self.strain[:, mine] = self.suffers(name, heat, lit)
        if s.exposed or s.moist:
            beats = self.batters(name, px, py)
            if s.home == "both":  # under water it neither rains nor dries
                beats = beats * (z > WATER_LEVEL - .02)
            self.strain[:, mine] = beats[0] + (self.strain[:, mine] if s.likes else 0)
        else:
            beats = np.zeros((4, 1, 1))
        if s.likes:
            out[..., 42] = clip((heat - s.likes) / 10, -1.5, 1.5)
            here, front, port, starboard = self.suffers(name, self.climate(name, px, py, sun), sun) + beats
            out[..., 44], out[..., 45] = here - front, starboard - port
        # Fear: seeing or smelling a hunter keeps it up, the bold calm down sooner. A place without that smell is better.
        smells = self.danger(name, px, py)
        out[..., 47] = smell = smells[0]
        out[..., 44], out[..., 45] = out[..., 44] + 2 * (smell - smells[1]), out[..., 45] + 2 * (smells[3] - smells[2])
        fear = self.fear[:, mine] * (1 - TICK / CALM * (1 + .3 * self.bold[:, mine]))
        self.fear[:, mine] = out[..., 46] = np.maximum(fear, np.maximum(.8 * out[..., 7], .4 * smell))
        return out

    # ------------------------------------------------------------ the others

    def bodies(self, name):
        """From every animal of a species to the nearest point of the bodies around it: (x, y, distance), (worlds, animals, NEAR).

        A body is a line with a thickness.
        """
        mine, ids = self.index[name], self.around[name]
        world = np.arange(len(ids))[:, None, None]
        way = self.place[world, ids] - self.place[:, mine, None]
        a = self.heading[world, ids]
        c, s = np.cos(a), np.sin(a)
        back = clip(way[..., 0] * c + way[..., 1] * s, 0, self.trail[ids])
        x, y = way[..., 0] - back * c, way[..., 1] - back * s
        # The heron stands on long legs: whatever is in the water below it can bump into them.
        z = np.where((self.tall[ids] | self.tall[mine[0]]) & (np.abs(way[..., 2]) < .3), 0, way[..., 2])
        return x, y, np.where(self.alive[world, ids] & (ids != mine[:, None]), np.sqrt(x * x + y * y + z * z) + 1e-6, 99)

    def notice(self, name):
        """Whoever is around, whether it can be eaten or not. Something large that comes quickly startles everybody."""
        s, mine, ids = SPECIES[name], self.index[name], self.around[name]
        world = np.arange(len(ids))[:, None, None]
        x, y, far = self.bodies(name)
        a = self.heading[:, mine, None]
        c, d = np.cos(a), np.sin(a)
        ahead, left = (x * c + y * d) / far, (y * c - x * d) / far
        near = clip(1 - far / (s.see * self.sharp[:, mine, None] * self.visible[world, ids] * clip(np.sqrt(self.length[ids] / s.length), .5, 3) + 1e-6), 0, 1)
        kind = self.kind[ids]
        own = kind == self.kind[mine[0]]
        known = own | among(kind, self.food[self.kind[mine[0]]]) | among(kind, [self.names.index(e) for e in ENEMIES[name] if e in self.names])
        vx, vy = self.speed * np.cos(self.heading), self.speed * np.sin(self.heading)
        comes = -((vx[world, ids] - vx[:, mine, None]) * x + (vy[world, ids] - vy[:, mine, None]) * y) / far  # m/s
        first = np.arange(len(near))[:, None], np.arange(len(mine))[None]
        out = np.zeros((*near.shape[:2], 8), np.float32)
        other = (near * ~known).argmax(-1)
        seen = (near * ~known)[*first, other]
        out[..., 0], out[..., 1], out[..., 2] = (seen > 0) * ahead[*first, other], (seen > 0) * left[*first, other], seen
        looming = near * clip(comes / .2, 0, 1) * (self.mass[ids] > .3 * self.mass[mine[0]])
        out[..., 3] = looming.max(-1)
        friends = near * own
        out[..., 4], out[..., 5], out[..., 6] = (friends * ahead).sum(-1), (friends * left).sum(-1), np.minimum(friends.sum(-1) / 3, 1)
        out[..., 7] = self.touched[:, mine]
        # It looks at whoever stands out most: things that move, come closer or are large.
        eye = near * (.3 + np.abs(comes) / .1 + 2 * looming) * np.sqrt(self.length[ids] / s.length)
        best = eye.argmax(-1)
        self.look[:, mine] = np.where(eye[*first, best] > .05, ids[*first, best], -1)
        # Startle: it would be here within a moment. Who has seen that nothing happens gets used to it. The bold stay calmer.
        soon = np.where((looming > 0) & ~own, far - self.thick[ids] - s.thick - comes * .7 * (1 - .4 * self.bold[:, mine, None] + .5 * self.fear[:, mine, None]), 1)
        who = soon.argmin(-1)
        scared = (soon[*first, who] < 0) & (self.used[:, mine] < .8) & (self.fright[:, mine] <= 0) & self.alive[:, mine]
        self.alarm(mine, scared, ids[*first, who], .8)
        # Two of a kind too close to each other: the stronger or bolder one chases the other away.
        if s.space:
            gap = np.where(own, far, 99)
            rival = ids[*first, gap.argmin(-1)]
            gap = gap.min(-1)
            strong = self.bold + .5 * self.belly
            close = (gap < s.space) & (self.doing[:, mine] != SLEEP) & (self.anger[:, mine] == 0) & (self.fright[:, mine] <= 0) & (self.busy[:, mine] <= 0)
            wins = close & (strong[:, mine] > np.take_along_axis(strong, rival, 1))
            self.anger[:, mine] = np.where(wins, 1.5, self.anger[:, mine])
            self.goal[:, mine] = np.where(wins[..., None], self.place[first[0], rival, :2], self.goal[:, mine])
            loses = close & ~wins & (gap < .6 * s.space)
            self.alarm(mine, loses, rival, 1.2)
            self.bored[:, mine] = np.where(loses, 1.2, self.bored[:, mine])
            self.anger[:, mine] = np.where(loses, -PEACE, self.anger[:, mine])
        return out

    def alarm(self, mine, who, culprits, seconds):
        """Some animals of a species take fright at others."""
        world, k = np.nonzero(who)
        self.startle(world, mine[k], culprits[world, k], seconds)

    def startle(self, world, animals, culprits, seconds):
        """These animals take fright at others and remember the place. Every fright makes the next one less likely for a while."""
        self.fright[world, animals] = np.maximum(self.fright[world, animals], seconds)
        self.used[world, animals] += .35
        self.fear[world, animals] = np.minimum(self.fear[world, animals] + .3, 1)
        self.menace[world, animals] = self.bad_at[world, animals] = self.place[world, culprits, :2]
        self.bad[world, animals] = 1

    def collide(self, name):
        """Nobody walks through anybody. The lighter one has to give way, and being touched wakes and startles it."""
        s, mine, ids = SPECIES[name], self.index[name], self.around[name]
        x, y, far = self.bodies(name)
        deep = self.thick[ids] + s.thick - far
        if not (deep > 0).any():
            self.touched[:, mine] *= .8
            return
        # A larva in its tube is under the mud: nobody bumps into it.
        world = np.arange(len(ids))[:, None, None]
        tube = np.array([other.bed == "tube" for other in self.of])
        deep = np.where((self.in_bed & tube)[world, ids] | (self.in_bed & tube)[:, mine, None], 0, deep)
        deep = np.maximum(deep, 0)
        share = self.mass[ids] / (self.mass[ids] + self.mass[mine[0]])
        flat = np.hypot(x, y) + 1e-6
        px, py = (-(deep * share * way / flat).sum(-1) for way in (x, y))
        size = np.hypot(px, py) + 1e-9
        px, py = (p * np.minimum(size, .05) / size * self.alive[:, mine] for p in (px, py))
        self.shove[:, mine] += np.stack([px, py], -1)
        nx, ny = self.place[:, mine, 0] + px, self.place[:, mine, 1] + py
        free = self.fits(s.home, nx, ny, s.length)
        self.place[:, mine, 0], self.place[:, mine, 1] = np.where(free, nx, self.place[:, mine, 0]), np.where(free, ny, self.place[:, mine, 1])
        self.place[:, mine, 2] = clip(self.place[:, mine, 2], *self.levels(name, self.place[:, mine, 0], self.place[:, mine, 1]))  # not into the bank
        hit = (deep > 0) & self.alive[:, mine, None]
        touched = hit.any(-1)
        who = np.take_along_axis(ids, (deep * self.mass[ids]).argmax(-1)[..., None], -1)[..., 0]
        strange = touched & (self.kind[who] != self.kind[mine[0]]) & (self.mass[who] > .3 * self.mass[mine])
        self.alarm(mine, strange & (self.used[:, mine] < 1.5) & (self.fright[:, mine] <= 0), who, .8)
        self.touched[:, mine] = np.where(touched, 1, .8 * self.touched[:, mine])
        # Who is hit at the trunk or the tail feels it too.
        w, k, n = np.nonzero(hit & (self.trail[ids] > .05))
        other, hitter = ids[w, k, n], mine[k]
        self.touched[w, other] = 1
        push = (deep * (1 - share) / flat)[w, k, n]
        np.add.at(self.shove, (w, other), np.stack([x[w, k, n] * push, y[w, k, n] * push], -1))
        strange = (self.kind[other] != self.kind[hitter]) & (self.mass[hitter] > .3 * self.mass[other]) & (self.used[w, other] < 1.5) & (self.fright[w, other] <= 0)
        self.startle(w[strange], other[strange], hitter[strange], .8)

    def plan(self, name, doing):
        """Memory, boredom and trips. Whoever stays in one place for too long sets out for another one, much sooner when it is
        too cold, too hot, too bright or afraid there. It compares some places around it and goes where its needs are met best.
        """
        s, mine = SPECIES[name], self.index[name]
        here, alive = self.place[:, mine, :2], self.alive[:, mine]
        self.good[:, mine] *= 1 - TICK / 90
        self.bad[:, mine] *= 1 - TICK / 40
        self.used[:, mine] = np.maximum(self.used[:, mine] - TICK / 12, 0)
        anger = self.anger[:, mine]  # above 0 it chases a rival, below 0 it has had enough of quarrels for a while
        self.anger[:, mine] = np.where(anger > TICK, anger - TICK, np.where(anger > 0, -PEACE, np.minimum(anger + TICK, 0)))
        stays = np.linalg.norm(here - self.anchor[:, mine], axis=-1) < .25 * s.roam
        self.anchor[:, mine] = np.where(stays[..., None], self.anchor[:, mine], here)
        pace = (1 + .5 * self.lively[:, mine]) * np.where(doing == SLEEP, 0, 1) * (1.3 - self.belly[:, mine])  # a full stomach makes content
        pace = pace * (1 + 2 * self.sky.rain * (s.moist > 0))  # amphibians are on the move when it rains
        pushed = np.where(self.trip[:, mine] | (doing == SLEEP), 0, self.strain[:, mine] + .3 * self.fear[:, mine])  # bored within some 5 s, slow ones later
        self.bored[:, mine] = np.where(stays, self.bored[:, mine] + TICK / s.patience * np.maximum(pace, 0) + TICK / 3 * min(s.speed / .04, 1) * pushed, self.bored[:, mine] * np.where(self.trip[:, mine], 0, 1 - TICK / 5))
        trip = self.trip[:, mine]
        # Every step ahead on a trip takes the boredom away. Who gets bored all the same is stuck, and gives up.
        arrived = trip & ((np.linalg.norm(self.goal[:, mine] - here, axis=-1) < np.where(among(self.reason[:, mine], (CURIOUS, FOOD)), .12 * s.roam, .1)) | (self.bored[:, mine] > .5))
        there = arrived & (self.bored[:, mine] <= .5) & among(self.reason[:, mine], (WARMTH, SHADE, SAFETY, SHELTER))
        eased = (self.reason[:, mine] != SAFETY) & (self.strain[:, mine] < .1)
        self.stay[:, mine] = np.where(there, 25, np.where(eased, 0, np.maximum(self.stay[:, mine] - TICK, 0)))
        self.bored[:, mine] = np.where(arrived, 0, self.bored[:, mine])
        awake = (self.reason[:, mine] == BED) & (doing != SLEEP)  # it needs no bed any more
        self.trip[:, mine] = trip & ~arrived & ~awake & alive
        homeless = (doing == SLEEP) & ~self.in_bed[:, mine] & (self.since[:, mine] > 2) & (s.bed in ("land", "cover"))
        ready = np.where(doing == SLEEP, homeless & (self.rng.uniform(size=doing.shape) < TICK), (self.bored[:, mine] > 1) & (self.anger[:, mine] <= 0))
        for w, k in np.argwhere(alive & ~self.trip[:, mine] & ready):
            a = mine[k]
            need = min(self.strain[w, a] + self.fear[w, a], 1)  # then the next good place is better than the best one
            angle, far = self.rng.uniform(-np.pi, np.pi, 16), self.rng.uniform(.3 - .2 * need, 1 - .6 * need, 16) * s.roam
            # Its own place comes last, to compare.
            x, y = np.append(self.place[w, a, 0] + far * np.cos(angle), self.place[w, a, 0]), np.append(self.place[w, a, 1] + far * np.sin(angle), self.place[w, a, 1])
            crowd = np.hypot(self.place[w, mine, 0] - x[:, None], self.place[w, mine, 1] - y[:, None])
            crowd[:, k] = 99
            way = np.linspace(.1, 1, 10)[:, None]  # it goes where it can see a free way
            path = x[-1] + way * (x - x[-1]), y[-1] + way * (y - y[-1])
            clear = self.fits(s.home, *path, s.length).all(0)
            if s.moist >= 1 and self.damp(w) < .6:
                clear &= (self.lookup("ground", *path) < WATER_LEVEL).all(0)
            if s.home in ("swim", "both"):
                clear &= (np.hypot(*self.lookup(("flow_x", "flow_y"), *path)) * (1 + FLOOD * self.sky.flood[w]) < .7 * s.speed).all(0)
            cover = self.lookup("cover", x, y) > .5
            sun = self.sun(x, y, w) * (1 - .7 * cover)
            suffers = self.suffers(name, self.climate(name, x, y, sun, w), sun)
            food = self.graze(s.grazes, x[None], y[None], world=w)[0] if s.grazes else 0 * x
            risk = self.danger(name, x, y, w) - .6 * cover * (s.bed != "stem")

            def close(spot):
                return np.exp(-np.hypot(x - spot[w, a, 0], y - spot[w, a, 1]) / (.3 * s.roam))

            needs = np.zeros((len(REASONS), 17))
            needs[WARMTH if self.heat[w, a] < s.likes - 2 and s.shy * sun[-1] < .2 else SHADE] = (1.5 + 2 * self.strain[w, a]) * (suffers[-1] - suffers)
            beats = self.batters(name, x, y, w)
            needs[SHELTER] = (1.5 + 2 * self.strain[w, a]) * (beats[-1] - beats)
            needs[FOOD] = 2 * (1 - self.belly[w, a]) * (food - food[-1]) + self.good[w, a] * (1 - self.lively[w, a] / 3) * close(self.good_at)
            needs[SAFETY] = (.2 + 2 * self.fear[w, a]) * (risk[-1] - risk) - 2 * self.bad[w, a] * close(self.bad_at)
            if doing[w, k] == SLEEP:
                good = cover if s.bed == "cover" else self.lookup("ground", x, y) > WATER_LEVEL + .04
                needs[BED], clear = 5, clear & good
            score = clear * 5 + self.rng.uniform(0, 1, 17) - (crowd < 2 * s.space).sum(1) + needs.sum(0) - 1.5 * need * np.append(far, 0) / s.roam
            score[-1] = -9
            best = score.argmax()
            why = needs[:, best].argmax() if needs[:, best].max() > .3 else FOOD if s.eats and self.belly[w, a] < .4 else CURIOUS
            if why in (WARMTH, SHADE) and suffers[-1] - suffers[best] < .2:
                why = CURIOUS  # not worth the way
            if s.home == "air" and self.grounded(name)[w, k]:
                clear[best] &= why == SHELTER
            restless = self.strain[w, a] < .3 or why != CURIOUS  # who suffers but finds nothing better mostly stays
            if clear[best] and (restless or self.rng.uniform() < .15):
                self.goal[w, a], self.trip[w, a], self.bored[w, a] = (x[best], y[best]), True, 0
                self.reason[w, a], self.stay[w, a] = why, 0
            else:
                self.bored[w, a] = .7 if restless else 0  # nowhere to go, it tries again later

    def graze(self, kind, x, y, bite=None, world=None):
        j = clip(np.round((x + swamp.HALF[0]) / GRID).astype(int), 0, self.pasture[kind].shape[2] - 1)
        i = clip(np.round((y + swamp.HALF[1]) / GRID).astype(int), 0, self.pasture[kind].shape[1] - 1)
        world = np.arange(len(x))[:, None] if world is None else world
        here = self.pasture[kind][world, i, j]
        if bite is not None:
            np.subtract.at(self.pasture[kind], (world, i, j), np.minimum(bite, here))
        if kind == "gnats":  # they do not swarm in wind and rain
            here = here * (1 - .9 * self.sky.rough[np.squeeze(world, -1) if np.ndim(world) else world])
        return here

    # ------------------------------------------------------------ one tick of life

    def step(self, brains, driven=()):
        """brains: {species: function(senses) -> urges (ponds, animals, DOINGS)}. driven: numbers of animals whose body is moved elsewhere.

        Returns the movement of every species: (effort, turn, climb).
        """
        self.time += TICK
        self.clock = (self.clock + TICK) % DAY
        self.sky.step(self.clock[::self.twins], TICK)
        sky = self.sky
        shape = self.speed.shape
        noise = np.repeat(self.rng.normal(0, 1, (shape[0] // self.twins, shape[1])), self.twins, 0)
        self.restless += TICK / 2 * -self.restless + np.sqrt(TICK) * noise
        x, y = self.place[..., 0], self.place[..., 1]
        under = self.place[..., 2] < WATER_LEVEL + .02
        self.hidden = (self.lookup("cover", x, y) > .5) & under
        # Movement gives an animal away, stillness and plants hide it. In its tube or shell, or pressed into the mud
        # between plants after a fright, it is hard to notice and to get.
        self.moving = np.maximum(clip(self.speed / (.4 * self.speed_wet), 0, 1), .5 * (self.doing == GRAZE))
        self.guarded = (self.doing == HIDE) & self.hidden & (self.speed < .1 * self.speed_wet)
        for name, mine in self.index.items():
            if SPECIES[name].bed == "tube":
                self.guarded[:, mine] = self.in_bed[:, mine] & (self.doing[:, mine] != GRAZE)
            elif name == "snail":
                self.guarded[:, mine] = self.doing[:, mine] == HIDE
        # A heron that stands still looks like a few stems.
        self.visible = np.where(self.tall, .15 + .85 * self.moving, .3 + .7 * self.moving) * np.where(self.hidden, .5, 1) * np.where(self.guarded, .3, 1)
        # Who moves, sleeps or is tired notices less, and in the dark most see badly.
        self.light = daylight(self.clock)[:, None].astype(np.float32)
        self.bright = self.dark + (1 - self.dark) * self.light * (1 - .25 * sky.cloud)
        asleep = (self.doing == SLEEP) & self.in_bed
        self.sharp = self.bright * np.where(asleep, .4, 1) * (1 - .5 * self.moving) * (1 - .4 * self.tired**2) * (1 + .3 * self.fear)
        # Real fog hides what is 50 m away. These animals look one metre far, so it hardly matters to them. Rain drums on the
        # ground and draws rings on the water, wind ruffles it, and a flood makes it muddy.
        muddy = np.where(self.smells, 0, .4 * sky.flood)
        self.sharp = self.sharp * np.where(self.tall, 1 - .4 * np.maximum(sky.rain, .5 * sky.wind), np.where(under, 1 - muddy, 1 - .25 * sky.rain)) * (1 - .1 * sky.fog)
        if sky.thunder.any():  # whoever is not under water runs from a clap, until it gets used to it
            hears = sky.thunder & ~under & self.alive & (self.used < .8)
            self.fright, self.fear = np.where(hears, np.maximum(self.fright, .8), self.fright), np.where(hears, np.maximum(self.fear, .5), self.fear)
            self.used = self.used + .35 * hears
            behind = self.place[..., :2] - .1 * np.stack([np.cos(self.heading), np.sin(self.heading)], -1)
            self.menace = np.where(hears[..., None], behind, self.menace).astype(np.float32)
        self.target, self.gap, self.aim = np.zeros(shape, int), np.full(shape, 9.0), np.zeros(shape)
        waves = np.where(self.tall & self.alive & (self.speed > QUIET), np.minimum(self.speed / .3, 1), 0)
        self.sharp *= 1 - .65 * waves  # through broken water it cannot see its prey
        for w, k in np.argwhere(waves):
            self.scare(w, k, self.place[w, k], .9 * waves[w, k] ** .5, 4)
        if round(self.time / TICK) % FRESH == 1 or not hasattr(self, "around"):
            self.meet()
            self.scent *= 1 - FRESH * TICK / FADES
            i, j = (clip(np.round((self.place[:, self.hunters, k] + h) / SMELL).astype(int), 0, n - 1) for k, h, n in zip((1, 0), swamp.HALF[::-1], self.scent.shape[2:]))
            np.add.at(self.scent, (np.arange(shape[0])[:, None], self.kind[self.hunters], i, j), .06 * self.alive[:, self.hunters])
            np.minimum(self.scent, 1, out=self.scent)
        senses = {name: self.feel(name) for name in self.names}
        moves = {}
        for name in self.names:
            wishes = brains[name](senses[name])
            doing = self.decide(name, wishes, senses[name])
            self.plan(name, doing)
            moves[name] = self.perform(name, doing, senses[name], wishes[..., CHASE:] if wishes.shape[-1] == len(WISHES) else None)
        for name in self.names:
            if SPECIES[name].eats:
                self.hunt(name)
        driven = list(driven)
        held = [values[:, driven].copy() for values in (self.place, self.heading, self.speed)]
        for name, action in moves.items():
            self.move(name, action)
            self.live(name, action, driven)
        self.shove[:] = 0
        for name in self.names:
            self.collide(name)
        self.place[:, driven], self.heading[:, driven], self.speed[:, driven] = held
        if round(self.time / TICK) % 10 == 0:
            for kind, now in self.pasture.items():
                now += (self.rich[kind] * (.2 + .8 * self.light[..., None] if kind == "gnats" else 1) - now) / 40  # grows back within about a minute
        self.strike = np.maximum(self.strike - TICK, 0)
        return moves

    def grounded(self, name):
        return (self.sky.rough > .6) | (self.heat[:, self.index[name]] < 15)

    def decide(self, name, urges, senses):
        """The strongest urge wins. Only fright, anger, wanderlust and exhaustion are stronger than the brain."""
        mine, can = self.index[name], np.array([d in SPECIES[name].can.split() for d in DOINGS])
        old, tired = self.doing[:, mine], self.tired[:, mine]
        urges = np.where(can, np.pad(urges[..., :CHASE], [(0, 0)] * (urges.ndim - 1) + [(0, 1)]), -np.inf)
        # On a trip it can still hunt, hide and sleep, and eat when it is hungry, but not loaf about. Brains evolved to
        # ignore a weaker pull and stayed at home.
        feeds = (senses[..., SENSES.index("food here")] > .25) & (self.belly[:, mine] < .5)
        # Who is badly off must see to that first: a stiff snake has to get warm before it can hunt.
        urgent = among(self.reason[:, mine], (WARMTH, SHADE, SAFETY, SHELTER)) & ((self.strain[:, mine] > .4) | (self.fear[:, mine] > .5))
        loafing = np.where(urgent, urges[..., [WAIT, SEARCH, GRAZE, HUNT]].max(-1), urges[..., [WAIT, SEARCH, GRAZE]].max(-1)) + 2 * LEAD
        remain = WAIT if can[WAIT] else GRAZE  # it has come here for a reason: to get warm, to cool down or to be safe
        urges[..., remain] = np.where((self.stay[:, mine] > 0) & ~self.trip[:, mine], np.maximum(urges[..., remain], loafing), urges[..., remain])
        urges[..., TRAVEL] = np.where(self.trip[:, mine] & ~feeds, np.maximum(urges[..., TRAVEL], loafing), urges[..., TRAVEL])
        if SPECIES[name].home == "air":  # in a storm or when it is cold it cannot fly, except to the next shelter
            grounded = self.grounded(name) & ~(self.trip[:, mine] & (self.reason[:, mine] == SHELTER))
            for flying in (SEARCH, GRAZE, TRAVEL):
                urges[..., flying] = np.where(grounded, -np.inf, urges[..., flying])
        # Two things rule sleep: how tired it is, and its inner clock. At its active time only a very tired animal can sleep.
        dusk = clip(1.5 - np.abs((self.clock[:, None] / DAY * 24) % 12 - 6) / 1.5, 0, 1)  # 1 around sunrise and sunset, at 6 and 18
        active = {"day": self.light, "night": 1 - self.light * (1 - .3 * self.sky.cloud - .2 * self.sky.rain), "any": .4, "dusk": .2 + .8 * dusk}[SPECIES[name].awake]
        self.rested[:, mine] = tired < np.where(self.rested[:, mine], .15 + .55 * active, .02 + .38 * active)
        urges[..., SLEEP][self.rested[:, mine]] = -np.inf
        urges[..., HUNT][senses[..., SENSES.index("prey near")] == 0] = -np.inf  # nothing to hunt
        if SPECIES[name].home == "wade":  # a heron lets its prey come and only takes the last steps
            urges[..., HUNT][self.gap[:, mine] > STALK * SPECIES[name].reach] = -np.inf
        urges += LEAD * (np.arange(len(DOINGS)) == old[..., None])
        new = urges.argmax(-1)
        new = np.where(tired >= 1, SLEEP, new)
        new = np.where((self.anger[:, mine] > 0) & (new != SLEEP), CHASE, new)
        new = np.where(self.fright[:, mine] > 0, HIDE if can[HIDE] else TRAVEL, new)  # who cannot hide walks away
        new = np.where(self.busy[:, mine] > 0, old, new)
        self.since[:, mine] = np.where(new == old, self.since[:, mine] + TICK, 0)
        self.fright[:, mine] = np.maximum(self.fright[:, mine] - TICK, 0)
        self.doing[:, mine] = new
        return new

    def perform(self, name, doing, senses, wishes=None):
        """The inborn part: how this species does what it has decided to do. Returns (effort, turn, climb)."""
        s, mine = SPECIES[name], self.index[name]
        now = dict(zip(SENSES, np.moveaxis(senses, -1, 0)))
        restless, prey, enemy = now["restlessness"], now["prey near"] > 0, now["enemy near"] > 0
        no, uphill = np.zeros(doing.shape, np.float32), now["uphill left"]
        wander = .5 * restless - .8 * uphill
        if name == "frog":  # it lives along the edge of the water
            wander = .5 * restless + 1.5 * np.sign(-.02 - now["ground height"]) * uphill
        # While it walks about, it drifts to where it feels better, and to cover when it is afraid.
        drift = 3 * np.minimum(self.strain[:, mine] + now["danger here"], 1) * now["better left"] + (1.2 * now["fear"] * now["cover left"] if s.bed != "stem" else 0)
        wander = wander + drift
        # The way to its goal: a rival it chases or the end of its trip.
        gx, gy = (self.goal[:, mine, k] - self.place[:, mine, k] for k in (0, 1))
        bearing = (np.arctan2(gy, gx) - self.heading[:, mine] + np.pi) % (2 * np.pi) - np.pi
        aim = clip(1.5 * bearing, -1, 1)
        # Away from what has frightened it.
        fx, fy = (self.place[:, mine, k] - self.menace[:, mine, k] for k in (0, 1))
        flee = clip(1.5 * ((np.arctan2(fy, fx) - self.heading[:, mine] + np.pi) % (2 * np.pi) - np.pi), -1, 1)
        startled = (self.fright[:, mine] > 0) & ~enemy
        glance = np.where(restless > .8, 0, 1)  # it stops again and again to look around

        # The way to its bed. Tubes and perches are known places, move() goes there. The longer it looks, the less it asks for.
        search = np.where(doing == SLEEP, self.since[:, mine], 0)
        near_cover = np.hypot(now["cover ahead"], now["cover left"]) > 0
        there, way = no == 0, no
        if s.bed == "cover":
            there, way = (now["hidden"] > 0) | ~near_cover | (search > 15), 2 * now["cover left"] + (now["cover ahead"] < 0) * np.sign(now["cover left"])
        elif s.bed == "land":
            there, way = now["ground height"] > .15 - .02 * search, 2 * uphill + .3 * restless + (now["uphill ahead"] < 0)
        elif s.bed in ("stem", "tube"):
            there = np.linalg.norm(self.place[:, mine] - self.nest[:, mine], axis=-1) < .004
        way = np.where(self.trip[:, mine] & (doing == SLEEP), aim, way)
        away = np.where(now["enemy ahead"] > 0, -2 * np.sign(now["enemy left"]), -now["enemy left"])
        away = away + (now["cover left"] if s.bed != "stem" else 0) - (1.5 * uphill * (now["ground height"] > -.2) if s.home == "both" else 0)
        cover = now["hidden"] > 0
        hide_way = 2 * now["cover left"] + (now["cover ahead"] < 0) * np.sign(now["cover left"])
        eats = now["food here"] > .25
        forage = 1.5 * now["more food left"] + .35 * restless - .4 * uphill + drift
        close = self.gap[:, mine] < .8 * s.reach  # near enough: stand still and aim

        effort = np.choose(doing, (
            np.where(there, 0, s.pace), no, s.pace * glance, np.where(prey & ~close, s.rush, 0),
            np.where(eats, .1, s.pace) if s.home != "air" else .6 + no,
            np.where(enemy | startled, 1, np.where(cover | ~near_cover, 0, s.pace)) if name != "snail" else no, .7 + no, 1 + no))
        turn = np.choose(doing, (
            np.where(there, 0, way), .5 * now["prey left"], wander, 2 * now["prey left"], forage,
            np.where(enemy, away, np.where(startled, flee, np.where(cover, 0, hide_way))),
            np.where(startled, flee, np.where(self.trip[:, mine], aim, .2 * restless - .8 * uphill)), aim))
        # The brain sets the pace and can pull to one side, so no two animals move alike.
        if wishes is not None:
            free = among(doing, (SEARCH, GRAZE, TRAVEL, HUNT)) & (effort > 0)
            effort = np.where(free, clip(effort * np.exp(.7 * np.tanh(wishes[..., 0]) + .15 * self.lively[:, mine]), 0, 1), effort)
            turn = np.where(free, turn + .6 * np.tanh(wishes[..., 1]), turn)
        hurries = (doing == TRAVEL) & self.trip[:, mine] & among(self.reason[:, mine], (SAFETY, SHELTER))
        effort = np.where(hurries, 1, effort)
        if s.moist >= 1:  # it does not stay on dry land, whatever it was doing there
            ashore = (now["ground height"] > 0) & (self.damp() < .6)
            effort, turn = np.where(ashore, 1, effort), np.where(ashore, -2 * uphill - 2 * (now["uphill ahead"] > .02) * np.where(uphill > 0, 1, -1), turn)
        low = no - 1
        climb = np.choose(doing, (
            low, low, low if s.bed != "stem" else .3 * restless, np.where(prey, 2 * now["prey above"], 0), low if s.home != "air" else .6 * restless,
            low if s.home != "air" else no + 1, .3 * restless, .3 * restless))
        # Swim against a current that is strong for this animal instead of being swept away. 1 stands for 6 cm/s.
        strong = (.06 * np.hypot(now["current ahead"], now["current left"]) > .35 * s.speed) & among(doing, (SEARCH, GRAZE, TRAVEL))
        turn = np.where(strong, np.where(now["current ahead"] > 0, -2 * np.sign(now["current left"]), -2 * now["current left"]), turn)
        effort = np.where(strong, np.maximum(effort, .8), effort)
        if s.breath:  # out of breath: up to the air, whatever it was doing
            air = self.air[:, mine]
            self.gasping[:, mine] = air < np.where(self.gasping[:, mine], .95, .45)
            up = self.gasping[:, mine]
            effort, turn, climb = np.where(up, .4, effort), np.where(up, .3 * restless, turn), np.where(up, 1, climb)
        effort = np.where(self.busy[:, mine] > 0, 0, effort)  # it chews
        self.in_bed[:, mine] = there & (effort < .15)
        return np.stack([effort, clip(turn, -1, 1), clip(climb, -1, 1)], -1).astype(np.float32)

    def hunt(self, name):
        """The strike itself is a reflex: prey in reach and in front, stomach not full."""
        s, mine = SPECIES[name], self.index[name]
        self.pause[:, mine] = np.maximum(self.pause[:, mine] - TICK, 0)
        ready = (self.alive[:, mine] & (self.pause[:, mine] == 0) & (self.belly[:, mine] < .9) & (self.busy[:, mine] == 0)
                 & among(self.doing[:, mine], (WAIT, SEARCH, HUNT))
                 & (self.gap[:, mine] < s.reach + .3 * s.length * (s.home != "wade")) & (np.abs(self.aim[:, mine]) < .9))
        if not ready.any():
            return
        world, k = np.nonzero(ready)
        eater, prey = mine[k], self.target[world, mine[k]]
        self.pause[world, eater], self.strike[world, eater] = STRIKE_PAUSE, .3
        # Who stands still aims better. Prey that has noticed the hunter dodges, so surprise is what counts.
        chance = (STRIKE_CHANCE * (.4 + .6 * self.fit[world, eater]) * (1 - .6 * self.moving[world, eater]) * (1 - .5 * self.tired[world, eater] ** 2) * np.sqrt(self.bright[world, eater])
                  * np.where(self.hidden[world, prey], .5, 1) * np.where(self.guarded[world, prey], .3, 1)
                  * np.where(self.fright[world, prey] > 0, DODGE, 1) / (1 + .25 * self.swarm(world, prey)) * np.array([self.of[p].defence for p in prey])
                  * (1 - .3 * self.sky.rough[world, 0] * (s.home == "wade")))  # it aims through broken water
        hit = (self.rng.uniform(size=len(world)) < chance) & self.alive[world, prey]
        for w, e, p, caught in zip(world, eater, prey, hit):
            if caught and self.alive[w, p]:
                share = s.eats[self.of[p].name]
                self.belly[w, e] = min(self.belly[w, e] + share, 1)
                self.busy[w, e], self.meal[w, e] = 1 + s.chew * share, p
                self.good_at[w, e], self.good[w, e], self.bored[w, e] = self.place[w, e, :2], 1, .5 * self.bored[w, e]
                self.eaten[name][w] += 1
                self.die(w, p, name, e)
            self.fright[w, p], self.fear[w, p] = 1.5, 1  # that was close
            self.menace[w, p] = self.bad_at[w, p] = self.place[w, e, :2]
            self.bad[w, p] = 1
            if s.length > BIG:  # a splash
                self.scare(w, e, self.place[w, p], .4, 2)

    def swarm(self, world, prey):
        """How many of its kind are around every prey. In a swarm it is hard to aim at one of them."""
        gap = np.linalg.norm(self.place[world] - self.place[world, prey][:, None], axis=-1)
        return ((gap < .12) & (self.kind == self.kind[prey][:, None]) & self.alive[world]).sum(1) - 1

    def scare(self, world, culprit, place, radius, seconds):
        """Everything that it might eat flees for a while."""
        near = among(self.kind, self.food[self.kind[culprit]]) & (np.hypot(*(self.place[world, :, :2] - place[:2]).T) < radius)
        self.fright[world, near] = np.maximum(self.fright[world, near], seconds)
        self.fear[world, near] = np.maximum(self.fear[world, near], .5)
        self.menace[world, near] = self.bad_at[world, near] = self.place[world, culprit, :2]
        self.bad[world, near] = 1

    def die(self, world, animal, cause, eater=None):
        self.alive[world, animal], self.away[world, animal] = False, 0
        key = self.of[animal].name, cause
        self.deaths[key] = self.deaths.get(key, 0) + 1
        if world == 0:
            self.events.append((self.time, cause, animal, eater))

    def move(self, name, action):
        s, mine = SPECIES[name], self.index[name]
        alive, doing = self.alive[:, mine], self.doing[:, mine]
        effort, turn, climb = np.moveaxis(action, -1, 0)
        x, y, z = np.moveaxis(self.place[:, mine], -1, 0)
        wet = s.home in ("bottom", "swim", "air") or z < WATER_LEVEL + .01
        top = np.where(wet, s.speed, s.walk) * (1 - .3 * self.tired[:, mine] ** 2) * (.6 + .4 * self.fit[:, mine])  # cold ones are slow
        self.speed[:, mine] += (effort * top - self.speed[:, mine]) * .5
        self.heading[:, mine] += turn * s.turn * TICK * alive
        a, step = self.heading[:, mine], self.speed[:, mine] * TICK * alive
        vx, vy = self.current(name, x, y, z)
        low, high = self.levels(name, x, y)
        # Who rests on the ground holds on to it.
        loose = alive & ~((effort < .15) & (z < low + .02))
        nx, ny = x + step * np.cos(a) + vx * TICK * loose, y + step * np.sin(a) + vy * TICK * loose
        if s.home == "air":  # the wind comes from the west, from the sea
            nx = nx + .08 * self.sky.wind * (1 - self.shelter(x, y)) * TICK * alive
        if s.home in ("swim", "both"):
            for w, k in np.argwhere(alive & (vx > .02) & (nx > swamp.HALF[0] - MARGIN)):
                self.die(w, mine[k], "swept away")
        free = self.fits(s.home, nx, ny, s.length)
        # Bumping into the shore: turn on the spot until the way is free.
        self.heading[:, mine] += np.where(free | ~alive, 0, np.where(self.restless[:, mine] > 0, 1, -1) * min(s.turn, 3) * TICK)
        self.speed[:, mine] *= np.where(free, 1, .3)
        x, y = np.where(free, nx, x), np.where(free, ny, y)
        low, high = self.levels(name, x, y)
        rise = climb * (np.maximum(.4 * s.speed, .02) if s.home != "air" else .3) * TICK * alive
        new = np.stack([x, y, clip(z + rise, low, high)], -1)
        if s.bed in ("stem", "tube"):
            home = among(doing, (SLEEP, WAIT) if s.bed == "stem" else (SLEEP, GRAZE, HIDE)) & alive
            if s.bed == "stem":  # it chooses the perch when it wants to sit down
                self.nest[:, mine] = np.where((self.since[:, mine] == 0)[..., None], self.perch(name), self.nest[:, mine])
            else:  # it builds a new tube where it ends its journey
                self.nest[:, mine] = np.where(home[..., None], self.nest[:, mine], new)
            way = self.nest[:, mine] - self.place[:, mine]
            far = np.linalg.norm(way, axis=-1) + 1e-9
            glide = np.minimum(far, .6 * s.speed * TICK)
            new = np.where(home[..., None], self.place[:, mine] + way * (glide / far)[..., None], new)
            self.speed[:, mine] = np.where(home, glide / TICK * (far > .004), self.speed[:, mine])
            self.heading[:, mine] = np.where(home & (far > .03), np.arctan2(way[..., 1], way[..., 0]), self.heading[:, mine])
        self.place[:, mine] = new

    def perch(self, name):
        """The tip of a stem near every animal, one that is not taken yet."""
        tips, nearest = swamp.perches()
        mine = self.index[name]
        size, best, free = nearest.shape, None, None
        for far in (.05, .15, .3, .5):
            jitter = np.repeat(self.rng.uniform(-far, far, (2, len(self.place) // self.twins, len(mine))), self.twins, 1)
            x, y = (self.place[:, mine, k] + jitter[k] for k in (0, 1))
            i, j = (clip(np.round((v + h) / swamp.PERCH_GRID).astype(int), 0, n - 1) for v, h, n in ((y, swamp.HALF[1], size[0]), (x, swamp.HALF[0], size[1])))
            tip = tips[nearest[i, j]]
            gap = np.linalg.norm(tip[:, :, None] - self.nest[:, None, mine], axis=-1)
            gap[:, np.arange(len(mine)), np.arange(len(mine))] = 9
            taken = gap.min(-1) < .06
            best = tip if best is None else np.where(free[..., None], best, tip)
            free = ~taken if far == .05 else free | ~taken
        return best

    def live(self, name, action, driven):
        """Eating plants, hunger, sleep, breath, death and the next generation."""
        s, mine = SPECIES[name], self.index[name]
        alive, doing = self.alive[:, mine], self.doing[:, mine]
        effort = action[..., 0]
        x, y, z = np.moveaxis(self.place[:, mine], -1, 0)
        gain = 0
        if s.grazes:
            feeds = (doing == (WAIT if s.eats else GRAZE)) + (.6 * ((doing == WAIT) & self.in_bed[:, mine]) if s.home == "air" else 0)  # frogs, and damselflies on their perch, snap flies while they wait
            hungry = alive * feeds * (self.belly[:, mine] < 1)
            gain = TICK / 25 * s.bite * hungry * np.minimum(self.graze(s.grazes, x, y, bite=TICK / 30 * s.bite * hungry), 1)
            gain = gain * (.4 + .6 * self.fit[:, mine]) * (1 - .4 * self.fear[:, mine])  # who is afraid keeps looking up
            if s.grazes == "gnats":
                gain = gain * self.bright[:, mine]  # it has to see them
        asleep = (doing == SLEEP) & self.in_bed[:, mine]
        cost = TICK / s.fast * (np.where(asleep, .4, .6) + {"air": 6, "wade": 2.5}.get(s.home, .8) * effort**2)
        if s.likes:  # a cold body needs less: half as much for every 10 degrees
            cost = cost * clip(2 ** ((self.heat[:, mine] - 20) / 10), .5, 2.2)
        self.belly[:, mine] = clip(self.belly[:, mine] + gain - cost * alive, 0, 1)
        self.tired[:, mine] = clip(self.tired[:, mine] + np.where(asleep, -TICK / ASLEEP, TICK / AWAKE * (.8 + .4 * effort)), 0, 1)
        self.busy[:, mine] = np.maximum(self.busy[:, mine] - TICK, 0) * alive
        if s.breath:
            at_air = z > WATER_LEVEL - .02
            air = clip(self.air[:, mine] + TICK * np.where(at_air, 1 / (.1 * s.breath), -1 / s.breath), 0, 1)
            self.air[:, mine] = np.where(np.isin(mine, driven), self.air[:, mine], air)
        for reason, gone in (("hunger", self.belly[:, mine] <= 0), ("drowned", self.air[:, mine] <= 0)):
            for w, k in np.argwhere(gone & self.alive[:, mine] & ~np.isin(mine, driven)):
                self.die(w, mine[k], reason)
        self.away[:, mine] += TICK * ~self.alive[:, mine]

    def hatch(self, name, after):
        """Newborns or newcomers take the place of the dead after some seconds."""
        who = ~self.alive[:, self.index[name]] & (self.away[:, self.index[name]] >= after)
        if who.any():
            self.settle(name, who)
        return who


def by_hand(senses):
    """A simple rule written by hand, the same for all: hide, sleep, hunt, eat, look for food, wait. Partner for training and yardstick."""
    now = dict(zip(SENSES, np.moveaxis(senses, -1, 0)))
    hungry = now["hunger"]
    restless = now["restlessness"]
    urges = {
        "hide": 4.0 * (now["enemy near"] > .3),
        "sleep": 2.5 * (now["enemy near"] == 0),  # its inner clock allows this only when it is time
        "hunt": 2.0 * (now["prey near"] > .05) * (hungry > .1),
        "graze": 1.5 * (hungry > .1) * (now["food here"] > .15) + .5 * (hungry > .3),
        "search": (hungry > .15) * (.9 + .4 * restless), "travel": (hungry > .3) * (.7 - .4 * restless),
        "wait": 1.0,
    }
    return np.stack([urges[d] + 0 * hungry for d in DOINGS[:CHASE]], -1).astype(np.float32)
