import mujoco
import numpy as np
import pytest

import creatures
import instincts
import landscape
import swamp
import weather
from body import DT, WATER_LEVEL
from ecosystem import DIARY, FLIGHT, Ecosystem, Stage, fly, tell, watch
from puppets import Puppet
from organs import Organs
from salamander import Salamander
from wildlife import BED, DAY, DOINGS, ENEMIES, HIDE, REASONS, SENSES, SHADE, SLEEP, SPECIES, SWAMP, TICK, WARMTH, WISHES, Wildlife, by_hand, daylight

EVERYONE = {name: s.count for name, s in SPECIES.items()}


def only(doing):
    """A brain that always wants the same."""
    return lambda senses: np.broadcast_to(np.arange(len(DOINGS)) == DOINGS.index(doing), (*senses.shape[:-1], len(DOINGS))).astype(np.float32)


def open_water(long, clear_of):
    """A place with deep water and nothing in the way from there to long metres further along x."""
    x, y = (v[::5, ::5].ravel() for v in landscape.grid(landscape.COARSE))
    ways = x[:, None] + np.linspace(0, long, 9), np.repeat(y[:, None], 9, 1)
    good = landscape.look(landscape.ground(), *ways) < WATER_LEVEL - .2
    if clear_of == "cover":  # plants and stones
        good &= landscape.look(swamp.maps()["cover"], *ways) < .1
    else:
        for sx, sy, half in landscape.stones():
            good &= np.hypot(ways[0] - sx, ways[1] - sy) > max(half) + .12
    best = (good.all(1) & (np.abs(x) < 7) & (np.abs(y) < 6)).argmax()
    assert good[best].all()
    return float(x[best]), float(y[best])


def test_the_land_is_a_swamp():
    x, y = landscape.grid(landscape.COARSE)
    ground, away = landscape.look(landscape.ground(), x, y), landscape.river()["shore"]
    deep = WATER_LEVEL - ground
    assert 0.5 < (deep > 0).mean() < 0.85  # mostly water, with islands
    assert deep.max() > 0.35
    assert (ground[away > 0.15] > WATER_LEVEL).all() and (ground[away < -0.15] < WATER_LEVEL).all()
    for px, py in swamp.PLACES:  # all inhabited places have water and land
        near = np.hypot(x - px, y - py) < 1.5
        assert (deep[near] > 0.12).any() and (deep[near] < 0).any()


def test_what_flows_in_flows_out():
    x, y = landscape.grid(landscape.COARSE)
    maps = landscape.river()
    depth = np.maximum(WATER_LEVEL - landscape.look(landscape.ground(), x, y), 0)
    through = [(maps["flow_x"][:, column] * depth[:, column]).sum() * landscape.COARSE for column in range(10, x.shape[1] - 10, 20)]
    assert np.allclose(through, landscape.DISCHARGE, rtol=0.1), through


def test_small_rivers_run_and_sort_their_sediment():
    maps = landscape.river()
    x, y = landscape.grid(landscape.COARSE)
    speed, deep = np.hypot(maps["flow_x"], maps["flow_y"]), WATER_LEVEL - landscape.look(landscape.ground(), x, y)
    still = landscape.pools(x, y)[0] < 0.7
    rivers = (maps["channel"] < 0.5) & (deep > 0.05) & ~still
    assert np.median(speed[rivers]) > 0.03  # m/s
    assert np.median(speed[rivers]) > 5 * np.median(speed[still])
    assert maps["sand"].max() > 0.05 and maps["silt"].max() > 0.02
    assert maps["silt"][still & (deep > 0)].mean() > maps["silt"][rivers].mean()  # silt settles where the water rests
    # The rivers are small, and they are everywhere: every quarter of the land has one.
    for quarter in ((x < 0) & (y < 0), (x < 0) & (y > 0), (x > 0) & (y < 0), (x > 0) & (y > 0)):
        assert (speed[quarter] > 0.03).mean() > 0.02


def test_food_web_fits_together():
    for name, s in SPECIES.items():
        assert s.eats or s.grazes, f"{name} has no food"
        assert set(s.eats) <= set(SPECIES)
        assert name not in ENEMIES[name]


def test_animals_stay_where_they_can_live():
    life = Wildlife(EVERYONE, ponds=4, seed=2)
    for _ in range(600):
        life.step({name: by_hand for name in EVERYONE})
        for name in EVERYONE:
            life.hatch(name, 5)
    for name, mine in life.index.items():
        x, y, z = np.moveaxis(life.place[:, mine].astype(float), -1, 0)
        assert life.fits(SPECIES[name].home, x, y, SPECIES[name].length).all(), name
        low, high = life.levels(name, x, y)
        if name == "damselfly":  # stems may be higher than it likes to fly
            low, high = low - .05, high + .2
        assert (z >= low - 1e-3).all() and (z <= high + 1e-3).all(), name


def test_an_eaten_animal_feeds_the_eater_and_a_newborn_takes_its_place():
    life = Wildlife({"frog": 1, "damselfly": 1}, seed=0)
    frog, fly = 0, 1
    life.belly[0, frog] = 0.3
    life.place[0, frog] = 1.9, 0, 0.05
    hits = 0
    for _ in range(300):
        life.pause[0, frog], life.belly[0, frog], life.heading[0, frog] = 0, 0.3, 0
        life.place[0, fly] = life.place[0, frog] + [0.03, 0, 0.02]
        life.step({"frog": only("wait"), "damselfly": only("travel")})
        if not life.alive[0, fly]:
            hits += 1
            assert life.belly[0, frog] > 0.7 and life.busy[0, frog] > 1  # now it has to swallow
            assert not life.hatch("damselfly", 5).any()
            life.away[0, fly] = 5
            assert life.hatch("damselfly", 5).all() and life.alive[0, fly]
            break
    assert hits == 1 and life.eaten["frog"][0] == 1 and life.deaths == {("damselfly", "frog"): 1}


def test_senses_point_to_prey_and_enemy():
    life = Wildlife({"tadpole": 1, "dragonfly": 1}, seed=0)
    life.visible, life.sharp, life.light = np.ones((1, 2)), np.ones((1, 2)), np.ones((1, 1))
    life.hidden = np.zeros((1, 2), bool)
    life.target, life.gap, life.aim = np.zeros((1, 2), int), np.zeros((1, 2)), np.zeros((1, 2))
    life.place[0] = (0, 0, -0.2), (0, 0.1, -0.2)  # the dragonfly larva is to the left of the tadpole
    life.heading[0] = 0, -np.pi / 2  # and looks at it
    life.meet()
    tadpole, dragonfly = (dict(zip(SENSES, life.feel(name)[0, 0])) for name in ("tadpole", "dragonfly"))
    assert tadpole["enemy left"] > 0.99 and abs(tadpole["enemy ahead"]) < 0.01 and tadpole["prey near"] == 0
    assert dragonfly["prey ahead"] > 0.99 and abs(dragonfly["prey left"]) < 0.01 and dragonfly["enemy near"] == 0


def test_stillness_and_plants_hide_an_animal():
    life = Wildlife({"tadpole": 2, "dragonfly": 1}, seed=0)
    life.speed[0, 0] = 0.14
    life.doing[:] = SLEEP
    life.step({"tadpole": only("sleep"), "dragonfly": only("wait")})
    assert life.visible[0, 0] > 1.5 * life.visible[0, 1]


def test_waiting_pays_because_prey_notices_what_moves():
    """Nobody tells the heron to wait. A tadpole flees from a walking heron much earlier than from a standing one."""
    near, (x, y) = [], open_water(.3, "cover")
    for speed in (0.0, 0.3):
        life = Wildlife({"tadpole": 1, "heron": 1}, seed=0, hour=12)
        life.place[0], life.heading[0] = ((x, y, -0.1), (x + 0.3, y, -0.2)), 0
        life.speed[0, 1] = speed
        life.step({"tadpole": only("graze"), "heron": only("wait")})
        near.append(life.feel("tadpole")[0, 0, SENSES.index("enemy near")])
    assert near[0] == 0 and near[1] > 0.3


def test_a_day_has_light_and_dark():
    hours = np.arange(24)
    light = daylight(hours * DAY / 24)
    assert (light[8:17] == 1).all() and (light[[21, 22, 23, 0, 1, 2, 3]] == 0).all()


def test_sleep_follows_the_inner_clock():
    """By day a heron that is only a little tired cannot sleep, at night it can. For the newt it is the other way round."""
    for name, hour, sleeps in (("heron", 12, False), ("heron", 23, True), ("salamander", 12, True), ("salamander", 23, False)):
        life = Wildlife({name: 1}, seed=0, hour=hour)
        life.tired[:], life.rested[:] = 0.4, True
        for _ in range(5):
            life.step({name: only("sleep")})
        assert (life.doing[0, 0] == SLEEP) == sleeps, (name, hour)


def test_sleep_rests_and_waking_tires():
    life = Wildlife({"heron": 1}, seed=0, hour=22)
    life.tired[:] = 0.6
    for _ in range(100):
        life.step({"heron": only("sleep")})
    assert life.tired[0, 0] < 0.5 and life.speed[0, 0] < 0.01
    tired = life.tired[0, 0]
    for _ in range(100):
        life.step({"heron": only("wait")})
    assert life.tired[0, 0] > tired


def test_who_finds_no_good_bed_takes_a_worse_one():
    """Snakes used to look for high ground all day and all night, far too tired to do anything else."""
    life = Wildlife({"snake": 12}, seed=1, hour=23, everywhere=True)
    life.tired[:], life.bored[:] = .8, -9
    for _ in range(300):
        life.step({"snake": only("sleep")})
    assert life.in_bed[life.alive].all() and life.tired[life.alive].mean() < .7  # one of them may take long


def test_a_missed_strike_frightens_the_prey():
    life = Wildlife({"tadpole": 3, "heron": 1}, seed=0, hour=12)
    life.belly[0, 3], life.heading[0, 3] = 0.2, 0
    for _ in range(200):
        life.pause[0, 3], life.busy[0, 3] = 0, 0
        life.place[0, 0] = life.place[0, 3] + [0.15, 0, 0]
        life.step({"tadpole": only("graze"), "heron": only("wait")})
        if life.strike[0, 3] > 0 and life.alive[0, 0]:
            break
    assert life.fright[0, 0] > 0
    life.step({"tadpole": only("graze"), "heron": only("wait")})
    assert life.doing[0, 0] == HIDE


def test_the_damselfly_sits_down_on_a_stem_and_the_midge_larva_lives_in_its_tube():
    life = Wildlife({"damselfly": 3, "midge": 3}, seed=0, hour=12)
    life.bored[:] = -9  # nobody sets out on a trip
    for _ in range(200):
        life.step({"damselfly": only("wait"), "midge": only("graze")})
    tips = swamp.perches()[0]
    for spot in life.place[0, :3]:
        assert np.linalg.norm(tips - spot, axis=1).min() < 0.005
    home = life.nest[0, 3:].copy()
    assert np.allclose(life.place[0, 3:], home, atol=0.005)
    for _ in range(100):
        life.step({"damselfly": only("wait"), "midge": only("travel")})
    assert np.linalg.norm(life.nest[0, 3:] - home, axis=1).min() > 0.02  # it has built a new one somewhere else


@pytest.mark.parametrize("name", SPECIES)
def test_evolved_instincts_beat_random_ones(name):
    _, (random, _, evolved) = instincts.compare(name, ponds=24)
    assert evolved > random + 0.05


@pytest.mark.parametrize("name", SPECIES)
def test_everybody_lives_like_its_kind(name):
    """Shares of the time, compared with what the literature in ECOSYSTEM.md says about each species."""
    day, night = (dict(zip(DOINGS, shares)) for shares in instincts.habits(name, ponds=16))
    if SPECIES[name].awake == "day":
        assert night["sleep"] > day["sleep"] + 0.1
    if SPECIES[name].awake == "night":
        assert day["sleep"] > night["sleep"] + 0.1
    if name == "heron":
        assert day["wait"] > day["search"] + day["travel"]
    if name == "frog":
        assert day["wait"] > 0.4


def test_brains_are_small_and_have_no_memory():
    for act in instincts.load().values():
        senses = np.random.default_rng(0).normal(0, 1, (1, 3, len(SENSES))).astype(np.float32)
        first = act(senses)
        act(senses * 5)
        assert first.shape == (1, 3, len(WISHES)) and np.array_equal(first, act(senses))
    assert instincts.GENES == 369


def test_every_animal_has_a_body_that_moves():
    assert set(creatures.shapes()) == set(SPECIES)
    for name, (joints, layers) in creatures.shapes().items():
        assert sum(points for _, points in layers.values()) > 8000, name
        puppet, spot, last = Puppet(name, 0), np.array([0.4, 0.3, -0.1]), None
        for n in range(60):  # moving, standing and striking
            speed, strike = SPECIES[name].speed * (n < 40), max(0, n - 50) / 10
            spot = spot + [0.05 * speed, 0, 0]
            points, turns = puppet.pose(spot, 0.0, speed, strike, spot + [0.1, 0, 0], 0.05, 0.05 * n)
            assert len(points) == len(turns) == len(joints)
            assert np.isfinite(points).all() and np.allclose(turns @ turns.transpose(0, 2, 1), np.eye(3), atol=1e-6), name
            assert np.linalg.det(turns).min() > 0.99, name  # nothing is turned inside out
            points = points[[joint != "tube" for joint in joints]]  # the tube of the larva stays on the ground
            size = np.linalg.norm(points - points.mean(0), axis=1).max()
            assert size < 1.6 * SPECIES[name].length, name  # no part flies away
            if last is not None and strike == 0:
                assert np.linalg.norm(points - last, axis=1).max() < 0.05 * speed + SPECIES[name].length, name
            last = points


def test_the_heron_reaches_what_it_strikes_at():
    bird, spot = Puppet("heron", 0), np.array([0.0, 0.0, 0.0])
    ground = swamp.height(0, 0)
    prey, nearest = np.array([0.45, 0.05, ground + 0.05]), 9
    head = bird.names.index("head")
    for n in range(60):
        strike = max(0.9 - (n - 20) / 9, 0) if n >= 20 else 0
        points, turns = bird.pose(spot, 0.0, 0.0, strike, prey if strike else None, 1 / 30, n / 30)
        bill = points[head] + turns[head] @ [0.165, 0, -0.005]
        nearest = min(nearest, np.linalg.norm(bill - prey))
    assert nearest < 0.04
    assert points[head][2] > ground + 0.6  # and it stands upright again


def test_animals_have_poses_for_what_they_do():
    def settle(name, doing, asleep=False, chewing=False):
        puppet, spot = Puppet(name, 0), np.array([0.0, 0.0, swamp.height(0, 0) + 0.01])
        for n in range(200):
            points, turns = puppet.pose(spot, 0.0, 0.0, 0, None, 0.05, 0.05 * n, doing, asleep, chewing, spot)
        return dict(zip(puppet.names, points)), dict(zip(puppet.names, turns))
    waits, sleeps = settle("heron", "wait")[0], settle("heron", "sleep", asleep=True)[0]
    assert sleeps["foot0"][2] > sleeps["foot1"][2] + 0.1  # on one leg
    assert abs(waits["foot0"][2] - waits["foot1"][2]) < 0.05
    assert settle("heron", "wait", chewing=True)[1]["head"][2, 0] > 0.2  # the bill points up to swallow
    long, coiled = settle("snake", "wait")[0], settle("snake", "sleep", asleep=True)[0]
    size = [np.linalg.norm(np.ptp([p[k] for k in p if k[0] == "b"], axis=0)) for p in (long, coiled)]
    assert size[1] < 0.5 * size[0]
    out, inside = (settle("midge", doing)[0]["j0"][2] for doing in ("sleep", "hide"))
    assert inside < out


def test_the_stage_shows_what_happens():
    """The drawn swamp is a second model. The newt in it must have exactly the pose of the physical one."""
    world = Ecosystem(seed=1)
    stage, camera = Stage(world.life), mujoco.MjvCamera()
    fly(camera, FLIGHT, 1)
    for _ in range(5):
        for moment in world.pictures(3):
            camera.lookat[:] = moment["place"][world.me]
            stage.show(moment, camera)
    mujoco.mj_kinematics(world.newt.model, world.newt.data)
    for part in ("link0", "link5", "lungs"):
        assert np.allclose(stage.data.body(part).xpos, world.newt.data.body(part).xpos, atol=1e-6)
    shown = 0
    for name, cast in stage.actors.items():
        for (joints, skins), animal in zip(stage.slots[name], cast):
            assert (stage.model.skin_group[skins] == (0 if animal is not None else 5)).all()
            if animal is not None:
                shown += 1
                far = np.linalg.norm(stage.data.mocap_pos[joints] - moment["place"][animal], axis=1).min()
                assert far < SPECIES[name].length, name
    assert shown > 10
    assert 0 < (stage.model.geom_group[stage.scenery.ids] == 0).mean() < 0.5  # what the camera cannot see is left out


@pytest.mark.parametrize("seed", range(3))
def test_the_salamander_lives_in_the_swamp(seed):
    world = Ecosystem(seed=seed)
    wet = back_up = 0
    for tick in range(900):
        world.tick()
        world.step(round(TICK / DT))
        newt = world.newt
        wet += newt.in_water
        left_side_up, up = newt.data.xmat[newt.trunk, 7:9]
        back_up += abs(np.arctan2(left_side_up, up)) < np.pi / 3  # it may hang in the water with its nose up
        x, y, z = newt.data.xpos[newt.trunk]
        assert z > swamp.height(x, y) - 0.02, "sank into the ground"
        assert newt.organs.blood.saturation("brain") > 0.1, "suffocates"
        assert world.life.lookup("shore", x, y) < swamp.EDGE + 0.1
    assert wet > 300 and back_up > 850


def test_the_newt_rests_and_walks_on_the_bottom_in_a_current():
    """Its toes hold on. Without them it drifted away whenever it rested."""
    *world, files = swamp.solid()
    x, y = open_water(.7, "stones")
    way = []
    for effort in (0, 0.55):
        newt = Salamander(world=world, files=files)
        newt.floor = swamp.height
        newt.put(x, y, swamp.height(x, y) + 0.02, 0)
        for tick in range(250):
            if tick == 50:
                start = newt.data.xpos[newt.trunk].copy()
            floor = swamp.height(*newt.data.xpos[newt.trunk, :2])
            newt.model.opt.wind[1] = 0.06 * 0.25  # the river runs slower close to the ground
            drive = newt.obey(effort, 0, -1, floor)
            for _ in range(round(TICK / DT)):
                newt.step(*drive)
        assert newt.data.xpos[newt.trunk, 2] < floor + 0.04 and newt.upright
        way.append(np.linalg.norm(newt.data.xpos[newt.trunk] - start))
    assert way[0] < 0.01 and way[1] > 0.3  # m in 20 s


def test_the_newt_breathes_where_it_is_too_shallow_to_float():
    """It used to lie in 3 cm of water with its nose 4 mm under the surface until it suffocated."""
    *world, files = swamp.solid()
    newt = Salamander(world=world, files=files)
    newt.floor = swamp.height
    newt.put(0.39, 0.92, swamp.height(0.39, 0.92) + 0.018, 0)
    newt.organs = Organs(saturation=0.5)
    oxygen = newt.organs.lung_oxygen
    for _ in range(100):
        newt.model.opt.wind[1] = 0.07 * 0.5
        drive = newt.obey(0, 0, -1, swamp.height(*newt.data.xpos[newt.trunk, :2]))
        for _ in range(round(TICK / DT)):
            newt.step(*drive)
    assert newt.organs.lung_oxygen > 1.3 * oxygen


def test_a_newt_on_its_back_turns_over():
    *world, files = swamp.solid()
    newt = Salamander(world=world, files=files)
    newt.floor = swamp.height
    newt.put(0, 0, swamp.height(0, 0) + 0.03, 0)
    newt.data.qpos[3:7] = 0, 1, 0, 0
    mujoco.mj_forward(newt.model, newt.data)
    for _ in range(120):
        drive = newt.obey(0, 0, -1, swamp.height(*newt.data.xpos[newt.trunk, :2]))
        for _ in range(round(TICK / DT)):
            newt.step(*drive)
    assert newt.upright


def test_eating_fills_the_stomach_of_the_salamander():
    world = Ecosystem(seed=0)
    life, me = world.life, world.me
    before = world.newt.organs.stomach
    prey = life.index["tadpole"][0]
    world.brains = world.brains | {"salamander": only("hunt")}
    for _ in range(80):
        life.belly[0, me], life.pause[0, me], life.fright[0, me] = 0.2, 0, 0
        nose = world.newt.data.body("link0").xpos
        life.place[0, prey] = nose + 0.02 * np.array([np.cos(life.heading[0, me]), np.sin(life.heading[0, me]), 0])
        world.tick()
        if life.eaten["salamander"][0]:
            break
        world.step(round(TICK / DT))
    assert life.eaten["salamander"][0] and world.newt.organs.stomach > before + 500
    assert world.newt.snap > 0


def test_the_salamander_comes_up_from_the_bottom_to_breathe():
    """It once let out so much air that it could never rise again."""
    *world, files = swamp.solid()
    newt = Salamander(world=world, files=files)
    newt.put(0, 0, -0.06, 0)
    deepest, low_on_air = 0, False
    for _ in range(1500):
        ground = swamp.height(*newt.data.xpos[newt.trunk, :2])
        drive = newt.obey(1, 0.8, -1, ground)  # a brain that only ever wants to go down
        for _ in range(round(TICK / DT)):
            newt.step(*drive)
        deepest = min(deepest, newt.data.xpos[newt.trunk, 2])
        low_on_air |= newt.organs.needs_air
        assert newt.organs.blood.saturation("brain") > 0.15
        if low_on_air and newt.nostrils_in_air and newt.organs.blood.saturation("aorta") > 0.6:
            break
    else:
        pytest.fail("never got back to the air")
    assert deepest < -0.2


def test_the_current_carries_the_newt_and_other_swimmers():
    way = []
    for speed in (0, 0.05):
        newt = Salamander()
        newt.put(0, 0, -0.1, 0)
        newt.model.opt.wind[0] = speed
        before = newt.data.body("link2").xpos[0]
        for _ in range(1000):
            newt.step(0)
        way.append(newt.data.body("link2").xpos[0] - before)
    assert way[1] - way[0] > 0.05  # m in 2 s

    life = Wildlife({"tadpole": 1, "snail": 1}, 1)
    maps, (x, y) = landscape.river(), landscape.grid(landscape.COARSE)
    fast = np.unravel_index(np.hypot(maps["flow_x"], maps["flow_y"]).argmax(), x.shape)
    x, y = (np.full((1, 1), v[fast]) for v in (x, y))
    z = life.lookup("ground", x, y) + 0.05
    assert np.hypot(*life.current("tadpole", x, y, z)) > 0.02
    assert np.hypot(*life.current("snail", x, y, z)) == 0  # holds on to the ground


def test_the_whole_swamp_is_inhabited():
    world = Ecosystem(seed=0)
    place = world.life.place[0, :, :2]
    for px, py in swamp.PLACES:
        assert (np.hypot(*(place - [px, py]).T) < 3).sum() > 10
    assert len(place) == sum(SWAMP.values()) > 700


def meet(mover, other, gap, seconds, mover_does="travel", other_does="wait", hour=12, **state):
    """Two animals in still water, the first walks towards the second. Returns the life and the track of both."""
    life = Wildlife({mover: 1} | {other: 1 + (mover == other)}, seed=1, hour=hour)
    a, b = 0, 1
    # A place where both can be all along the way, without a current.
    ways = np.random.default_rng(0).uniform(-6, 6, (4000, 1, 2)) + np.linspace(-gap, .4, 12)[:, None] * [1, 0]
    good = np.hypot(*life.current("frog", ways[..., 0], ways[..., 1], np.full(ways.shape[:2], -.03))) < .01
    for name in (mover, other):
        good &= life.fits(SPECIES[name].home, ways[..., 0], ways[..., 1], SPECIES[name].length)
    good = ways[good.all(1).argmax()]
    x, y = good[0, 0] + gap, good[0, 1]
    for animal, dx in ((a, -gap), (b, 0)):
        life.place[0, animal] = x + dx, y, -.03
        life.heading[0, animal], life.belly[0, animal], life.tired[0, animal], life.bored[0, animal] = 0, 1, 0, 0
        life.bold[0, animal] = life.lively[0, animal] = 0
    for key, values in state.items():
        getattr(life, key)[0, :2] = values
    track = []
    for _ in range(round(seconds / TICK)):
        life.goal[0, a], life.trip[0, a] = (x + 3, y), True
        life.step({mover: only(mover_does), other: only(other_does)} if mover != other else {mover: only(mover_does)})
        track.append((life.place[0, :2].copy(), life.fright[0, :2].copy(), life.look[0, :2].copy(), life.anger[0, :2].copy()))
    return life, track


def test_nobody_walks_through_anybody():
    life, track = meet("snake", "frog", .5, 6)
    thick = SPECIES["snake"].thick + SPECIES["frog"].thick
    gaps = [np.linalg.norm(place[0, :2] - place[1, :2]) for place, *_ in track]
    assert min(gaps) > .5 * thick
    # In a crowd nobody ends inside another: the bodies push each other apart.
    crowd = Wildlife({"tadpole": 30}, seed=3, hour=12)
    crowd.place[0] = [*landscape.POOLS[0][:2], -.05] + np.random.default_rng(0).uniform(-.05, .05, (30, 3)) * [1, 1, .1]
    crowd.meet()
    before = (crowd.bodies("tadpole")[2] < SPECIES["tadpole"].thick).sum()
    for _ in range(40):
        crowd.step({"tadpole": only("wait")})
    crowd.meet()
    after = (crowd.bodies("tadpole")[2] < SPECIES["tadpole"].thick).sum()
    assert before > 10 and after < .2 * before


def test_an_animal_looks_at_who_passes_and_starts_when_something_big_comes_close():
    # A heron does not eat a snail and is no enemy of it, but its foot is much larger.
    _, track = meet("heron", "dragonfly", .8, 5)
    assert any(look[1] == 0 for _, _, look, _ in track)
    assert max(fright[1] for _, fright, *_ in track) > 0
    _, alone = meet("heron", "dragonfly", 6, .3)
    assert max(fright[1] for _, fright, *_ in alone) == 0


def test_rivals_chase_each_other_and_the_loser_leaves():
    life, track = meet("frog", "frog", .3, 8, "wait", hour=12, belly=(.9, .5), bold=(1, -1))
    assert max(anger[0] for *_, anger in track) > 0 and max(anger[1] for *_, anger in track) <= 0
    assert max(fright[1] for _, fright, *_ in track) > 0
    angry = [anger[0] > 0 for *_, anger in track]
    assert sum(now and not before for before, now in zip([False, *angry], angry)) == 1  # then there is peace for a while
    first, last = track[0][0], track[-1][0]
    assert np.linalg.norm(last[1] - last[0]) > np.linalg.norm(first[1] - first[0])


def test_who_is_bored_moves_on_and_a_meal_makes_content():
    life = Wildlife({"frog": 6}, seed=4, hour=12)
    start = life.place[0, :, :2].copy()
    life.bored[:], life.belly[:] = 1.1, .9
    trips = 0
    for _ in range(300):
        life.step({"frog": lambda senses: 9 * only("wait")(senses)})  # not even a lazy brain can stay for ever
        trips = max(trips, int(life.trip.sum()))
    assert trips > 2
    assert np.median(np.linalg.norm(life.place[0, :, :2] - start, axis=1)) > .4


def test_individuals_differ_and_remember():
    life = Wildlife({"tadpole": 20, "heron": 1}, seed=5, twins=2, ponds=2, hour=12)
    assert life.bold.std() > .4 and life.lively.std() > .4
    assert np.array_equal(life.bold[0], life.bold[1])  # twins start alike, so that brains can be compared fairly
    life.step({"tadpole": only("wait"), "heron": only("wait")})
    life.alarm(life.index["tadpole"], np.ones((2, 20), bool), np.full((2, 20), 20), 1)
    senses = life.feel("tadpole")
    assert (np.hypot(senses[..., SENSES.index("bad place ahead")], senses[..., SENSES.index("bad place left")]) > 0).all()
    assert (life.bad[:, life.index["tadpole"]] == 1).all()


def test_newborns_appear_all_over_the_swamp():
    life = Wildlife({"midge": 60}, seed=6, everywhere=True)
    life.settle("midge", np.ones((1, 60), bool))
    x, y = life.place[0, :, 0], life.place[0, :, 1]
    assert x.min() < -5 and x.max() > 5 and y.min() < -4 and y.max() > 4


def test_the_rivers_have_rocks_and_stay_open():
    stones = landscape.stones()
    assert len(stones) > 100
    sizes = np.array([max(half) for *_, half in stones])
    assert (sizes > .12).sum() > 15 and (sizes < .08).sum() > 40  # big ones and small ones
    dry = landscape.with_stones(landscape.ground(), *landscape.grid())
    for n in range(len(landscape.CHANNELS)):
        line, ahead, _ = landscape.course(n)
        for p, way in zip(line[::3], ahead[::3]):
            if (np.abs(p) < landscape.HALF - .5).all():  # somewhere across the river there is a way through
                across = p + np.linspace(-1, 1, 25)[:, None] * landscape.CHANNELS[n][0] * np.array([-way[1], way[0]])
                assert (WATER_LEVEL - landscape.look(dry, across[:, 0], across[:, 1]) > .06).any(), (n, p)


def test_only_the_first_newt_has_muscles_and_the_others_live_too():
    world = Ecosystem(seed=1, brains={name: by_hand for name in SPECIES})
    life, me, births = world.life, world.me, world.births
    others = life.index["salamander"][1:]
    start = life.place[0, others].copy()
    life.bored[0, others] = 1.1
    life.die(0, others[0], "hunger")
    life.away[0, others[0]] = 1e3  # its place is free at once
    for _ in range(100):
        world.tick()
        world.step(round(TICK / DT))
    assert np.linalg.norm(life.place[0, others[1:]] - start[1:], axis=1).max() > .05
    assert life.alive[0, others[0]] and world.births == births  # a newborn elsewhere does not move the physical one
    assert np.linalg.norm(life.place[0, me] - world.newt.data.body("link0").xpos) < .05


def test_a_push_moves_the_physical_newt():
    world = Ecosystem(seed=1, brains={name: only("wait") for name in SPECIES})
    life, me = world.life, world.me
    for _ in range(20):
        world.tick()
        world.step(round(TICK / DT))
    frog, before = life.index["frog"][0], world.newt.data.body("link2").xpos.copy()
    pushed = 0
    for _ in range(10):  # a frog that is put onto its chest again and again
        life.place[0, frog] = world.newt.data.body("link2").xpos + [0, .005, .01]
        life.speed[0, frog] = 0
        life.heading[0, frog] = life.heading[0, me] + np.pi / 2
        world.tick()
        pushed = max(pushed, np.linalg.norm(world.newt.data.xfrc_applied[world.newt.data.body("link1").id, :2]))
        world.step(round(TICK / DT))
    assert 0 < pushed <= .0708
    assert np.linalg.norm(world.newt.data.body("link2").xpos - before) > .001


def test_a_snake_feels_who_bumps_into_its_tail():
    life = Wildlife({"snake": 1, "frog": 1}, seed=1, hour=12)
    for _ in range(3):
        life.step({"snake": only("wait"), "frog": only("wait")})
        a = life.heading[0, 0]
        life.place[0, 1] = life.place[0, 0] - [.25 * np.cos(a), .25 * np.sin(a), 0]
        life.used[:] = life.fright[:] = 0
        life.meet()
        life.collide("frog")
    assert life.touched[0, 0] == 1 and life.fright[0, 0] > 0


def test_the_report_adds_up():
    did, lived, events, eaten, deaths, diary, moods, skies = watch(0, .02, False)  # half an hour
    ticks = round(.02 * DAY / TICK)
    for name in SPECIES:
        assert 0 < lived[name] and abs(did[name].sum() - lived[name] * DAY / TICK) < 1e-6 * ticks, name
        assert (events[name] >= 0).all() and eaten[name] >= 0
        assert moods[name][5:].sum() == events[name][2] and moods[name][1] <= moods[name][0]  # every trip has a reason
    assert set(diary) == set(DIARY) and all(abs(sum(line[2] for line in lines) - .02 * DAY) < TICK for lines in diary.values())
    assert sum(count for (_, cause), count in deaths.items() if cause in SPECIES) == sum(eaten.values())
    assert tell([["07:00", "sleeps", 50], ["08:00", "eats a tadpole", 1], ["08:10", "waits", 2]], most=2) == "07:00 sleeps, 08:00 eats a tadpole"


def test_shade_wanders_with_the_sun():
    shades = swamp.shades()
    assert 0 <= shades.min() and shades.max() <= 1 and .2 < shades.mean() < .6
    x = landscape.grid(swamp.SHADE_GRID)[0]
    kind, tx, ty, _ = swamp.TREES[0]
    middle = []
    for hour in (8, 17):
        near = shades[hour - swamp.SHADE_HOURS[0]] * (np.hypot(x - tx, landscape.grid(swamp.SHADE_GRID)[1] - ty) < 2)
        middle.append((near * x).sum() / near.sum())
    assert swamp.sun_way(8)[0] > 0 > swamp.sun_way(17)[0]  # it rises in the east
    assert middle[0] < middle[1]  # so in the morning the shadows point to the west


def test_a_day_is_warm_in_the_sun_and_deep_water_stays_cool():
    x, y = (v[::20, ::20].ravel()[None] for v in landscape.grid())
    heat = {}
    for hour in (3, 14):
        life = Wildlife({"frog": 1, "tadpole": 1}, seed=0, hour=hour)
        depth = WATER_LEVEL - life.lookup("ground", x, y)
        for lit in (0, 1):
            water = life.climate("tadpole", x, y, lit)
            heat[hour, lit] = life.climate("frog", x, y, lit)[depth < 0].mean(), water[(depth > .01) & (depth < .05)].mean(), water[depth > .3].mean()
    air, shallow, deep = zip(*(heat[key] for key in ((3, 0), (14, 0), (14, 1))))
    assert air[2] > air[1] + 5 > air[0] + 10
    assert shallow[2] > shallow[1] > shallow[0] and deep[2] - deep[0] < 4 < shallow[2] - shallow[0]


@pytest.mark.parametrize("name, hour, cold", [("frog", 8, True), ("snake", 9, True), ("damselfly", 14, False)])
def test_who_suffers_goes_to_a_better_place(name, hour, cold):
    """Cold ones look for warmth, hot or light-shy ones for shade, and their brain has no say in it."""
    life = Wildlife({name: 40}, seed=0, hour=hour, everywhere=True)
    life.belly[:], life.tired[:] = 1, 0
    first, reasons = None, np.zeros(len(REASONS))
    for tick in range(300):
        life.step({name: only("wait")})
        life.belly[:], life.tired[:] = 1, 0
        first = life.strain[0].mean() if tick == 20 else first
        reasons += np.bincount(life.reason[0, life.trip[0]], minlength=len(REASONS))
    assert life.strain[0].mean() < .75 * first
    assert (reasons[WARMTH] > reasons[SHADE]) == cold


def test_fear_outlasts_the_fright_and_drives_into_cover():
    life = Wildlife({"tadpole": 40, "heron": 1}, seed=1, hour=12, everywhere=True)
    mine = life.index["tadpole"]
    life.belly[:], life.tired[:] = .9, 0
    life.alarm(mine, np.ones((1, 40), bool), np.full((1, 40), 40), 1)
    life.fear[:, mine] = 1
    hidden, reasons = life.lookup("cover", *life.place[0, mine, :2].T).mean(), set()
    for tick in range(150):
        life.step({"tadpole": only("graze"), "heron": only("wait")})
        if tick == 20:
            assert (life.fright[0, mine] <= 0).mean() > .8 and np.median(life.fear[0, mine]) > .5
        reasons |= {REASONS[r] for r in life.reason[0, mine][life.trip[0, mine]]}
    assert "safety" in reasons and life.lookup("cover", *life.place[0, mine, :2].T).mean() > hidden + .1


def test_places_smell_of_their_hunters():
    life = Wildlife({"tadpole": 1, "dragonfly": 1, "frog": 1}, seed=0, hour=12)
    still = {name: only("wait") if name != "tadpole" else only("graze") for name in life.names}
    for _ in range(100):
        life.step(still)
    x, y = life.place[:, 1:2, 0], life.place[:, 1:2, 1]
    assert life.danger("tadpole", x, y)[0, 0] > .3 and life.danger("tadpole", x + 3 * (1 if x < 0 else -1), y)[0, 0] == 0
    assert life.danger("frog", x, y)[0, 0] == 0  # nothing in the water hunts it


def test_weather_changes_and_a_seed_brings_the_same():
    def days(seed):
        sky, seen, clock = weather.Weather(np.zeros(40), seed=seed), [], np.zeros(40)
        for _ in range(24 * 6 * 5):  # six days in steps of two seconds
            clock = (clock + 2) % DAY
            sky.step(clock, 2.0)
            seen.append(sky.names())
        return np.array(seen)

    seen = days(1)
    assert set(seen.ravel()) == set(weather.KINDS) and (seen == days(1)).all() and (seen != days(2)).any()
    hours = (np.arange(1, len(seen) + 1) * 2 % DAY // weather.HOUR).astype(int)
    assert .3 < (seen == "sunny").mean() < .65
    assert set(hours[(seen == "foggy").any(1)]) <= set(range(5, 13))  # fog belongs to the morning
    assert set(hours[(seen == "stormy").any(1)]) <= set(range(12, 24)) | {0, 1, 2, 3, 4}  # a thunderstorm needs the heat of the day


def test_clouds_and_rain_cool_and_a_flood_runs_faster():
    x, y = (v[::20, ::20].ravel()[None] for v in landscape.grid())
    air, flow = {}, {}
    for kind in ("sunny", "stormy"):
        life = Wildlife({"frog": 1, "tadpole": 1}, seed=0, hour=14, weather=kind)
        air[kind] = life.climate("frog", x, y, life.sun(x, y))[life.lookup("ground", x, y) > WATER_LEVEL].mean()
        flow[kind] = np.hypot(*life.current("tadpole", x, y, np.full(x.shape, WATER_LEVEL))).max()
    assert air["stormy"] < air["sunny"] - 5 and flow["stormy"] > 1.4 * flow["sunny"]


def test_damselflies_do_not_fly_in_a_storm_but_find_shelter():
    flying, trouble = {}, {}
    for kind in ("sunny", "stormy"):
        life = Wildlife({"damselfly": 60}, seed=0, hour=12, everywhere=True, weather=kind)
        first = life.batters("damselfly", life.place[..., 0], life.place[..., 1]).mean()
        flying[kind] = 0
        for tick in range(300):
            life.step({"damselfly": only("graze")})
            life.tired[:] = 0
            flying[kind] += (tick >= 100) * np.isin(life.doing, [DOINGS.index(d) for d in ("graze", "travel", "chase")]).mean() / 200
        trouble[kind] = first, life.batters("damselfly", life.place[..., 0], life.place[..., 1]).mean()
    assert flying["sunny"] > .6 and flying["stormy"] < .25
    assert trouble["sunny"] == (0, 0) and trouble["stormy"][1] < .5 * trouble["stormy"][0]


@pytest.mark.parametrize("kind", ["sunny", "stormy"])
def test_newts_leave_dry_land(kind):
    life = Wildlife({"salamander": 30}, seed=0, hour=12, everywhere=True, weather=kind)
    x, y = np.random.default_rng(0).uniform(-1, 1, (2, 5000)) * swamp.HALF[:, None]
    shore = (life.lookup("ground", x, y) > WATER_LEVEL + .005) & (np.abs(life.lookup("shore", x, y)) < .1) & life.fits("both", x, y, .2)
    life.place[0, :, 0], life.place[0, :, 1] = x[shore][:30], y[shore][:30]
    life.belly[:], life.tired[:] = 1, 0
    for tick in range(200):
        life.step({"salamander": only("wait")})
    ashore = (life.lookup("ground", *life.place[0, :, :2].T) > WATER_LEVEL).mean()
    assert ashore < .3 if kind == "sunny" else ashore > .6


def test_thunder_frightens_those_who_hear_it():
    life = Wildlife({"frog": 30, "tadpole": 30}, seed=0, hour=15, everywhere=True, weather="stormy")
    heard = 0
    for tick in range(300):
        life.step({name: only("wait" if name == "frog" else "graze") for name in life.names})
        if life.sky.thunder[0, 0]:
            heard += 1
            above = life.place[0, :, 2] > WATER_LEVEL + .02
            assert (life.fear[0, above] >= .45).all()
    assert heard > 0


def test_a_heron_lets_its_prey_come():
    life = Wildlife({"heron": 1, "tadpole": 1}, seed=0, hour=12)
    life.step({name: by_hand for name in life.names})
    see = np.zeros((1, 1, len(SENSES)))
    see[..., SENSES.index("prey near")] = .5
    life.tired[:], hunt = 0, only("hunt")(see)
    for gap, does in ((3 * SPECIES["heron"].reach, False), (1.5 * SPECIES["heron"].reach, True)):
        life.gap = np.full(life.speed.shape, gap)
        assert (life.decide("heron", hunt, see)[0, 0] == DOINGS.index("hunt")) == does


def test_who_wakes_up_does_not_go_on_to_bed():
    life = Wildlife({"snake": 1}, seed=0, hour=12)
    life.trip[:], life.reason[:], life.bored[:] = True, BED, 0
    life.goal[:] = life.place[..., :2] + 3
    life.plan("snake", np.full((1, 1), DOINGS.index("sleep")))
    assert life.trip.all()
    life.plan("snake", np.full((1, 1), DOINGS.index("wait")))
    assert not life.trip.any()
