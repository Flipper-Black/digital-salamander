"""The weather over the swamp: sunny, hazy, cloudy, foggy, rainy or stormy. It changes every few hours, as in spring.

Everything here is chosen, not measured. Every world has its own weather, and a seed always brings the same one.
"""
import numpy as np

DAY = 240.0  # s, one day and one night: an hour lasts 10 s
HOUR = DAY / 24
# How cloudy, foggy, rainy and windy it is, 0 to 1. Wind 1 is a gale, rain 1 a downpour.
KINDS = {
    "sunny": (.1, 0, 0, .15), "hazy": (.35, .3, 0, .1), "cloudy": (.75, 0, 0, .35),
    "foggy": (.5, 1, 0, .02), "rainy": (.9, .1, .5, .4), "stormy": (1, .2, 1, 1),
}
NAMES = tuple(KINDS)
LASTS = {"sunny": 9, "hazy": 4, "cloudy": 4, "foggy": 4, "rainy": 3, "stormy": 1.5}  # hours on average
NEXT = {"sunny": {"cloudy": .5, "hazy": .35, "stormy": .15}, "hazy": {"sunny": .6, "cloudy": .4}, "cloudy": {"sunny": .45, "rainy": .4, "stormy": .15},
        "foggy": {"sunny": .6, "hazy": .4}, "rainy": {"cloudy": .6, "sunny": .2, "stormy": .2}, "stormy": {"rainy": .5, "cloudy": .5}}
FOG = .35, .6  # chance of fog in the early morning, after a dry and after a wet night
TURNS = 4.0  # s, how quickly one kind of weather passes into the next
DRAINS = 60.0  # s until most of the rain water has run off
THUNDER = 9.0  # s between two claps in a thunderstorm


class Weather:
    """cloud, fog, rain, wind, flood (extra water in the rivers) and thunder (a clap right now), each (worlds, 1)."""

    def __init__(self, hours, twins=1, seed=0, kind="changing"):
        """hours: time of day at the start, one per group of twins. kind: one of KINDS for ever, "changing", or "fine" for none at all."""
        assert kind in (*KINDS, "changing", "fine"), f"unknown weather {kind}, choose one of {', '.join(KINDS)}"
        self.rng, self.twins, self.kind = np.random.default_rng([seed, 77]), twins, kind
        self.now = np.array([NAMES.index(kind) if kind in KINDS else self.rng.choice(3, p=(.6, .2, .2)) for _ in hours])
        self.hour = np.floor(hours).astype(int)
        self.wet = np.zeros(len(hours), bool)  # it has rained since the last evening
        self.state = np.zeros((len(hours), 4)) if kind == "fine" else self.table[self.now]
        self.high, self.clap = self.state[:, 2] * .8, np.zeros(len(hours), bool)
        self.spread()

    table = np.array(list(KINDS.values()))

    def spread(self):
        def out(values):
            return np.repeat(np.asarray(values), self.twins)[:, None]

        self.cloud, self.fog, self.rain, self.wind = (out(v).astype(np.float32) for v in self.state.T)
        self.flood, self.thunder = out(self.high).astype(np.float32), out(self.clap)
        self.rough = np.maximum(self.rain, self.wind) * (np.maximum(self.rain, self.wind) > .2)  # weather that beats down on an animal

    def step(self, clock, tick):
        """clock: s since midnight, one per group of twins."""
        if self.kind == "fine":
            return
        hour = np.floor(clock / HOUR).astype(int)
        if self.kind == "changing":
            for w in np.flatnonzero(hour != self.hour):
                self.now[w] = NAMES.index(self.turn(w, NAMES[self.now[w]], hour[w]))
        self.hour = hour
        self.state += (self.table[self.now] - self.state) * tick / TURNS
        self.high += (self.state[:, 2] - self.high) * tick / np.where(self.state[:, 2] > self.high, 15, DRAINS)
        self.clap = (self.state[:, 2] > .8) & (self.rng.uniform(size=len(hour)) < tick / THUNDER)
        self.spread()

    def turn(self, w, kind, hour):
        """The weather in the next hour."""
        self.wet[w] = (self.wet[w] and hour != 20) or kind in ("rainy", "stormy")
        if hour == 5 and kind not in ("rainy", "stormy"):
            return "foggy" if self.rng.uniform() < FOG[int(self.wet[w])] else kind
        ends = 1 / LASTS[kind] if kind != "foggy" else (hour >= 8) * .5 + (hour >= 11)  # the sun breaks up the fog
        if self.rng.uniform() >= ends:
            return kind
        new = self.rng.choice(list(NEXT[kind]), p=list(NEXT[kind].values()))
        return "rainy" if new == "stormy" and not 12 <= hour <= 22 else str(new)  # thunderstorms need the heat of the day

    def names(self):
        """What it is like in every world, in a word."""
        return [NAMES[n] for n in self.now for _ in range(self.twins)]
