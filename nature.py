"""Do the animals live as real ones do? Patterns that are known from nature, and what the simulated animals make of them.

uv run nature.py    one day in twelve swamps, about a minute

The patterns and their limits were written down before the first run. Numbers in brackets are the sources in ECOSYSTEM.md.
A pattern that comes out right does not prove that the reasons are the same as in nature: some of them follow from inborn
rules that were written with the same sources in mind. They are marked with "rule".
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import instincts
import swamp
from body import WATER_LEVEL
from ecosystem import RETURN, RETURN_OTHERS
from wildlife import CHASE, DAY, DOINGS, GRAZE, HUNT, SEARCH, SLEEP, SPECIES, SWAMP, TICK, TRAVEL, WAIT, Wildlife

SKIES = ("sunny",) * 5 + ("changing",) * 3 + ("rainy",) * 2 + ("stormy",) * 2


def watch(seed, weather):
    """24 hours: what every species does, in ticks (hours, doings), and where it is compared with places it could be at, every second."""
    life, brains, rng = Wildlife(SWAMP, seed=seed, everywhere=True, hour=0, weather=weather), instincts.load(), np.random.default_rng(seed)
    did = {name: np.zeros((24, len(DOINGS))) for name in SPECIES}
    notes = {name: np.zeros((24, 11)) for name in SPECIES}  # number; sun, warmth, depth, smell, trouble with the weather, there and elsewhere
    walks = np.zeros((2, 2))  # newts on land and all newts, in dry and in damp air
    x, y = rng.uniform(-1, 1, (2, 6000)) * swamp.HALF[:, None]
    could = {name: np.stack([x, y])[:, life.fits(s.home, x, y, s.length) & (np.abs(life.lookup("shore", x, y)) < .55)] for name, s in SPECIES.items()}
    for tick in range(round(DAY / TICK)):
        life.step(brains)
        hour = int(life.clock[0] / DAY * 24) % 24
        for name, mine in life.index.items():
            life.hatch(name, RETURN.get(name, RETURN_OTHERS))
            mine = mine[life.alive[0, mine]]
            did[name][hour] += np.bincount(life.doing[0, mine], minlength=len(DOINGS))
            if tick % 10 == 0:
                mine = mine[life.doing[0, mine] != SLEEP]
                places = life.place[0, mine, :2].T, could[name][:, rng.integers(could[name].shape[1], size=len(mine))]
                row = []
                for px, py in places:
                    lit = life.sun(px[None], py[None])[0] * (1 - .7 * (life.lookup("cover", px, py) > .5))
                    row.append([lit.sum(), life.climate(name, px[None], py[None], lit[None]).sum(), np.maximum(WATER_LEVEL - life.lookup("ground", px, py), 0).sum(),
                                life.danger(name, px[None], py[None]).sum(), life.batters(name, px[None], py[None]).sum()])
                if name == "salamander":
                    where = life.place[0, mine]
                    walks[int(max(life.sky.rain[0, 0] / .3, life.sky.fog[0, 0] / .6) > 1)] += (life.lookup("ground", where[:, 0], where[:, 1]) > WATER_LEVEL).sum(), len(mine)
                notes[name][hour] += [len(mine), *np.ravel(row)]
    return weather, did, notes, walks


def patterns(results):
    """(what nature does, source, numbers, does it come out?)"""
    day, night = slice(9, 18), [22, 23, 0, 1, 2, 3]

    def share(name, doings, hours, skies=("sunny", "changing"), awake=False):
        did = sum(r[1][name][hours].sum(0) for r in results if r[0] in skies)
        return 100 * did[list(doings)].sum() / (did.sum() - awake * did[SLEEP])

    def places(name, what, hours, skies=("sunny", "changing")):
        """Mean over all animals that are awake: (where they are, where they could be)."""
        notes = sum(r[2][name][hours].sum(0) for r in results if r[0] in skies)
        return notes[1 + what] / notes[0], notes[6 + what] / notes[0]

    sun, warm, deep, smell, trouble = range(5)
    flies, busy = (SEARCH, GRAZE, TRAVEL, CHASE), (WAIT, SEARCH, HUNT, GRAZE, TRAVEL, CHASE)
    still, nets = share("heron", [WAIT], day, awake=True), {d: share("heron", [d], day, awake=True) for d in (SEARCH, HUNT, TRAVEL)}
    yield "Herons mostly stand and wait", "16, rule", f"{still:.0f} % of the time awake by day (Tunisia: 68.5 %)", still > max(nets.values()) and still > 40
    by_day, by_night = share("salamander", busy, day), share("salamander", busy, night)
    yield "Newts are active at night", "18, rule", f"{by_night:.0f} % active at night, {by_day:.0f} % by day", by_night > 1.3 * by_day
    (dry, damp) = (100 * walks[0] / max(walks[1], 1) for walks in sum(r[3] for r in results))
    yield "Newts walk on land only when it is wet", "1, 19, rule", f"{damp:.1f} % of them on land in rain or fog, {dry:.1f} % in dry air", dry < 1 and damp > 2 * dry
    by_day, by_night = share("midge", [GRAZE, TRAVEL], day), share("midge", [GRAZE, TRAVEL], night)
    yield "Midge larvae leave the depth of their tube mostly at night", "21, rule", f"{by_night:.0f} % at night, {by_day:.0f} % by day", by_night > 1.2 * by_day
    by_day, by_night = share("snail", [SLEEP], day), share("snail", [SLEEP], night)
    yield "Pond snails sleep by day as much as at night", "22", f"{by_day:.0f} % by day, {by_night:.0f} % at night", max(by_day, by_night) < 1.5 * min(by_day, by_night)
    dusk, noon = share("dragonfly", [HUNT, SEARCH], [5, 6, 17, 18]), share("dragonfly", [HUNT, SEARCH], [11, 12, 13, 14])
    yield "Larvae of Anax feed most at dusk and dawn", "20", f"{dusk:.0f} % then, {noon:.0f} % at noon", dusk > 1.2 * noon
    ambush, seek = share("snake", [WAIT], day, awake=True), share("snake", [SEARCH, HUNT], day, awake=True)
    yield "Viperine snakes hunt from ambush and by searching", "17", f"{ambush:.0f} % waiting, {seek:.0f} % searching or stalking", min(ambush, seek) > 5
    here, there = places("snake", sun, slice(8, 11))
    yield "Snakes bask in the morning", "25, rule", f"{here:.2f} of full sun where they are, {there:.2f} elsewhere", here > 1.1 * there
    here, there = places("damselfly", sun, slice(12, 16))
    yield "Damselflies look for shade when it is hot", "30, rule", f"{here:.2f} of full sun where they are, {there:.2f} elsewhere", here < .9 * there
    fine, storm = share("damselfly", flies, day, ("sunny",)), share("damselfly", flies, day, ("stormy",))
    yield "Damselflies do not fly in a storm", "33, rule", f"{storm:.0f} % flying, {fine:.0f} % in the sun", storm < .25 * fine
    here, there = places("tadpole", warm, slice(10, 18))
    yield "Tadpoles choose warm water", "28, rule", f"{here:.1f} °C where they are, {there:.1f} elsewhere", here > there + .3
    here, there = places("tadpole", smell, slice(0, 24))
    yield "Tadpoles avoid places with signs of hunters", "32, rule", f"smell {here:.2f} where they are, {there:.2f} elsewhere", here < .9 * there
    here, there = places("frog", warm, slice(8, 18))
    yield "Water frogs choose more warmth than the pond offers", "26, rule", f"{here:.1f} °C where they are, {there:.1f} elsewhere", here > there
    here, there = places("snake", trouble, slice(0, 24), ("rainy", "stormy"))
    yield "Snakes look for shelter in bad weather", "35, rule", f"trouble {here:.2f} where they are, {there:.2f} elsewhere", here < .8 * there


if __name__ == "__main__":
    start = time.time()
    with ProcessPoolExecutor(9) as pool:
        results = list(pool.map(watch, range(len(SKIES)), SKIES))
    found = list(patterns(results))
    for what, source, numbers, right in found:
        print(f"{'yes' if right else 'NO ':4}{what} [{source}]: {numbers}")
    print(f"\n{sum(bool(right) for *_, right in found)} of {len(found)} patterns come out as in nature. {len(SKIES)} simulated days in {time.time() - start:.0f} s.")
