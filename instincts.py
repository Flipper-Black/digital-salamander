"""Instincts: a very small neural network for every species, shaped by evolution alone.

uv run instincts.py            evolve every species on its own (may take hours) and save each when it is done
uv run instincts.py frog       evolve only the species you name
uv run instincts.py --further frog   go on from the saved instincts, with smaller mutations and twice as many ponds
uv run instincts.py --check    compare evolved instincts with random ones and with a rule written by hand
uv run instincts.py --habits   how the evolved animals spend their day and their night

A network maps what an animal notices right now (wildlife.SENSES) to how much it wants to sleep, wait, search, hunt,
graze, hide or travel, how fast it goes and where it steers (wildlife.WISHES). The strongest urge wins. How the species
does it is inborn, see Wildlife.perform. The network has six nerve cells in between, no memory, and it never learns during life. Only its
offspring change, by mutation.
Every species evolves alone: the other animals in its ponds follow the rule by_hand.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from wildlife import DAY, DOINGS, ENEMIES, SENSES, SPECIES, TICK, WISHES, Wildlife, by_hand

CELLS = 6
FILE = Path(__file__).with_name("instincts.json")
GENES = len(SENSES) * CELLS + (CELLS + 1) * len(WISHES)
FAMILY, PONDS, GENERATIONS = 48, 5, 30  # offspring per generation, ponds for each
# Animals start hungry and live for one day and one night. In shorter lives evolution only found out that lying still
# saves energy, and nobody would ever need sleep.
LIFE = DAY
# Evolution can get stuck at a newt that hardly hunts. So it starts several times, and the best lineage stays.
LINEAGES = {"salamander": 3, "heron": 3}


def brain(genes):
    """genes: (GENES,) for one brain everywhere, or (ponds, GENES)."""
    genes = np.atleast_2d(np.asarray(genes, np.float32))
    split = len(SENSES) * CELLS
    inward = genes[:, :split].reshape(-1, len(SENSES), CELLS)
    outward = genes[:, split:].reshape(-1, CELLS + 1, len(WISHES))

    def act(senses):
        cells = np.tanh(senses @ inward)
        return np.concatenate([cells, np.ones((*cells.shape[:-1], 1), np.float32)], -1) @ outward

    return act


def neighbours(name):
    """The animals that matter to a species, in numbers for training."""
    counts = {name: min(max(SPECIES[name].count, 3), 10)}
    counts |= {prey: SPECIES[prey].count for prey in SPECIES[name].eats}
    return counts | {enemy: SPECIES[enemy].count for enemy in ENEMIES[name]}


def lives(name, act, ponds, twins=1, seed=0):
    """Fitness for every pond: how full and how rested the animals were on average. Death counts as nothing."""
    world = Wildlife(neighbours(name), ponds, seed, twins, weather="changing")
    brains = {other: by_hand for other in world.names} | {name: act}
    mine, total, ticks = world.index[name], np.zeros(ponds), round(LIFE / TICK)
    world.belly[:, mine] /= 2
    for _ in range(ticks):
        world.step(brains)
        total += (world.belly * (1 - .5 * world.tired**2) * world.alive)[:, mine].mean(1)
        for other in world.names:
            if other != name:
                world.hatch(other, 5)
    return total / ticks


def evolve(name, lineage=0, further=False):
    old = json.loads(FILE.read_text())[name] if further else {"genes": np.zeros(GENES), "history": []}
    parent, history, first = np.array(old["genes"]), list(old["history"]), len(old["history"])
    ponds, wide, narrow = (2 * PONDS, .25, .08) if further else (PONDS, .6, .12)
    rng = np.random.default_rng(sum(map(ord, name)) + 1000 * lineage + first)
    weights = np.log(FAMILY / 4 + .5) - np.log(np.arange(1, FAMILY // 4 + 1))
    for generation in range(GENERATIONS):
        spread = wide * (narrow / wide) ** (generation / GENERATIONS)
        mutation = rng.normal(0, spread, (FAMILY // 2, GENES))
        family = parent + np.concatenate([mutation, -mutation])
        fitness = lives(name, brain(np.tile(family, (ponds, 1))), FAMILY * ponds, FAMILY,
                        seed=first + generation + 1000 * lineage)
        fitness = fitness.reshape(ponds, FAMILY).mean(0)
        best = np.argsort(-fitness)[:FAMILY // 4]  # only the best quarter has offspring
        parent = np.average(family[best], axis=0, weights=weights)
        history.append(round(float(fitness.mean()), 4))
    score = lives(name, brain(parent), 64, seed=20_000).mean()  # ponds only for the choice between lineages
    print(f"{name} has evolved, lineage {lineage}: {score:.2f}", flush=True)
    if further:
        before = lives(name, brain(old["genes"]), 64, seed=20_000).mean()
        print(f"{name} had {before:.2f} before", flush=True)
        if before >= score:
            return name, before, old
    return name, score, {"genes": [round(float(g), 3) for g in parent], "history": history}


def load():
    return {name: brain(entry["genes"]) for name, entry in json.loads(FILE.read_text()).items()}


def compare(name, ponds=64):
    """Fitness in ponds that were never used for training: random, by hand, evolved."""
    genes = np.random.default_rng(5).normal(0, .6, (ponds, GENES))
    return name, [lives(name, act, ponds, seed=10_000).mean() for act in (brain(genes), by_hand, load()[name])]


def habits(name, act=None, ponds=32):
    """Share of the time for everything a species does: (by day, by night), each in the order of DOINGS."""
    world = Wildlife(neighbours(name), ponds, seed=30_000, weather="changing")
    brains = {other: by_hand for other in world.names} | {name: act or load()[name]}
    mine, spent = world.index[name], np.zeros((2, len(DOINGS)))
    world.belly[:, mine] /= 2
    for _ in range(round(DAY / TICK)):
        world.step(brains)
        for when, now in enumerate((world.light[:, 0] > .5, world.light[:, 0] <= .5)):
            spent[when] += np.bincount(world.doing[now][:, mine][world.alive[now][:, mine]], minlength=len(DOINGS))
        for other in world.names:
            world.hatch(other, 5)
    return spent / spent.sum(1, keepdims=True)


if __name__ == "__main__":
    if "--habits" in sys.argv:
        with ProcessPoolExecutor(7) as pool:
            print(f"{'share of the time in %':22}" + "".join(f"{doing:>8}" for doing in DOINGS))
            for name, spent in zip(SPECIES, pool.map(habits, SPECIES)):
                for when, shares in zip(("day", "night"), spent):
                    print(f"{name:12}{when:10}" + "".join(f"{100 * share:8.0f}" if doing in SPECIES[name].can else f"{'':>8}" for doing, share in zip(DOINGS, shares)))
        sys.exit()
    with ProcessPoolExecutor(9) as pool:
        if "--check" not in sys.argv:
            chosen = [name for name in SPECIES if name in sys.argv] or list(SPECIES)[::-1]  # the slowest first
            further = "--further" in sys.argv
            jobs = [pool.submit(evolve, name, n, further) for name in chosen for n in range(1 if further else LINEAGES.get(name, 1))]
            best = {}
            for job in as_completed(jobs):  # saved one by one, so that stopping loses only the unfinished species
                name, score, entry = job.result()
                if score > best.get(name, -1):
                    best[name] = score
                    saved = json.loads(FILE.read_text()) if FILE.exists() else {}
                    saved[name] = entry
                    fresh = FILE.with_suffix(".tmp")
                    fresh.write_text(json.dumps({name: saved[name] for name in SPECIES if name in saved}))
                    fresh.replace(FILE)  # in one step, because the workers read the file too
        print(f"{'species':11} random  by hand  evolved   (how full and rested, 0 to 1, death counts as 0)")
        for name, scores in pool.map(compare, SPECIES):
            print(f"{name:11}" + "".join(f"{score:7.2f}  " for score in scores))
