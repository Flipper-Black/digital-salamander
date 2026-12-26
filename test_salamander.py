import mujoco
import numpy as np
import pytest

import anatomy
import body
import circulation
import salamander
from body import DT, WATER_LEVEL
from circulation import CAPACITY, INDEX, Circulation
from organs import RESTING_POWER, Organs
from outline import LENGTH
from salamander import LEGS, RECORDED, Salamander, muscle_timing, travel
from spinal_cord import SEGMENTS, SpinalCord


def run(cord, drive, seconds):
    for _ in range(round(seconds / DT)):
        cord.step(DT, drive)


def wrapped(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def test_two_oscillators_take_turns():
    for seed in range(10):
        pair = SpinalCord(segments=1, seed=seed)
        run(pair, 4.0, 10)
        assert abs(abs(wrapped(pair.phase[1] - pair.phase[0])) - np.pi) < 0.01


@pytest.mark.parametrize("in_water, drive", [(False, 2.5), (True, 4.5)])
def test_steering_turns_to_both_sides_alike(in_water, drive):
    turned = []
    for turn in (1, -1):
        animal = Salamander(shore=-3 if in_water else 3.5, in_water=in_water)
        heading = []
        for step in range(round(12 / DT)):
            animal.step(drive, turn)
            heading.append(np.arctan2(*(animal.data.body("link0").xpos - animal.data.body("link4").xpos)[1::-1]))
        turned.append(np.degrees(np.unwrap(heading)[-1] - np.unwrap(heading)[round(4 / DT)]) / 8)
    left, right = turned
    assert left > 6 and right < -6 and abs(left + right) < 0.2 * left


def test_swimming_wave_travels_from_head_to_tail():
    for seed in range(5):
        cord = SpinalCord(seed=seed)
        run(cord, 4.0, 30)
        assert np.allclose(wrapped(np.diff(cord.phase[:SEGMENTS])), -2 * np.pi / SEGMENTS, atol=0.01)
        assert np.abs(cord.amplitude[2 * SEGMENTS :]).max() < 1e-3  # legs silent


def test_walking_is_a_trot_with_a_standing_wave():
    for seed in range(5):
        cord = SpinalCord(seed=seed)
        run(cord, 2.5, 30)
        body_phase, legs = cord.phase[:SEGMENTS], cord.phase[2 * SEGMENTS :]
        assert np.allclose(np.cos(legs - legs[0]), [1, -1, -1, 1], atol=0.01)
        trunk, tail = np.exp(1j * body_phase[:4]).mean(), np.exp(1j * body_phase[4:]).mean()
        assert min(abs(trunk), abs(tail)) > 0.85  # each half moves together
        assert np.cos(np.angle(trunk / tail)) < -0.8  # and the halves take turns


def test_silent_outside_drive_range():
    for drive in (0.5, 5.5):
        cord = SpinalCord()
        run(cord, 4.0, 5)
        run(cord, drive, 5)
        assert np.abs(cord.joint_targets).max() < 1e-3


@pytest.mark.parametrize("in_water, slow, fast", [(False, 1.5, 3.0), (True, 3.5, 5.0)])
def test_more_drive_is_faster(in_water, slow, fast):
    a, b = travel(slow, in_water, 22), travel(fast, in_water, 22)
    assert 0.05 * LENGTH < a < b


def test_reversed_wave_swims_backward():
    assert travel(4.5, True, 22, waves=-1.0) < -0.05 * LENGTH


def test_bending_the_trunk_with_the_legs_makes_walking_faster():
    assert travel(2.5, False, 22) > 1.2 * travel(2.5, False, 22, limb_bias=0.0)


@pytest.mark.parametrize("drive, in_water", [(2.5, False), (4.5, True)])
def test_speed_does_not_depend_on_time_step(monkeypatch, drive, in_water):
    coarse = travel(drive, in_water, 22)
    monkeypatch.setattr(body, "DT", 0.001)
    monkeypatch.setattr(salamander, "DT", 0.001)
    assert abs(travel(drive, in_water, 22) / coarse - 1) < 0.1


def test_walks_into_the_water_and_swims_on():
    animal = Salamander()
    for _ in range(round(30 / DT)):
        animal.step()
    x, _, z = animal.data.xpos[animal.trunk]
    assert animal.in_water and x > 0.8
    assert abs(z - animal.swim_height) < 0.03


def test_surfaces_to_breathe():
    animal = Salamander(shore=-3, in_water=True, organs=Organs(saturation=0.35))
    assert not animal.nostrils_in_air
    breathed = False
    for _ in range(round(50 / DT)):
        animal.step()
        breathed = breathed or animal.nostrils_in_air
    assert breathed and not animal.organs.needs_air
    assert animal.data.xpos[animal.trunk, 2] < WATER_LEVEL - 0.02  # and it dived again


def test_survives_many_dives():
    animal = Salamander(shore=-3, in_water=True, organs=Organs(saturation=0.6))
    ascents, was_breathless, low = 0, False, 1.0
    for _ in range(round(180 / DT)):
        animal.step()
        low = min(low, animal.organs.blood.saturation("brain"))
        ascents += animal.organs.needs_air and not was_breathless
        was_breathless = animal.organs.needs_air
    assert ascents >= 2 and low > 0.1 and not animal.organs.exhausted


def test_stops_when_reserves_are_empty():
    animal = Salamander(organs=Organs(stomach=0.0, reserve=0.05))
    for _ in range(round(25 / DT)):  # the limp legs sag for about 20 s
        animal.step()
    assert animal.organs.exhausted
    assert np.abs(animal.data.qvel).max() < 0.1


def test_no_water_drag_on_land():
    animal = Salamander(shore=3.5)
    animal.step()
    d = animal.data
    d.qpos[2], d.qvel[:], d.qvel[1] = 1.0, 0.0, 0.1
    mujoco.mj_forward(animal.model, d)
    assert abs(d.qfrc_fluid[1]) < 1e-6


def test_every_muscle_can_only_pull_and_none_is_idle():
    animal = Salamander()
    strongest = np.zeros(animal.model.nu)
    for _ in range(round(20 / DT)):  # walks, then swims
        animal.step()
        assert animal.data.actuator_force.max() < 1e-4
        strongest = np.maximum(strongest, animal.data.act)
    assert animal.model.nu == 102 and strongest.min() > 0.005


def test_muscles_follow_the_nerves():
    for shore, in_water, drive in ((3.5, False, 2.5), (-3, True, 4.5)):
        animal, errors = Salamander(shore=shore, in_water=in_water), []
        for step in range(round(12 / DT)):
            animal.step(drive)
            if step * DT > 6:
                errors.append(animal.data.qpos[animal.joint_qpos] - animal.posture)
        error = np.degrees(np.sqrt(np.mean(np.square(errors), axis=0)))
        twist = SEGMENTS + 2 + 5 * np.arange(len(LEGS))
        assert np.delete(error, twist).max() < 12
        # On land the planted foot turns the upper leg more than its weak twisting muscles do.
        assert error[twist].max() < (15 if in_water else 30)


def test_most_leg_muscles_fire_when_recorded_in_living_animals():
    timing = muscle_timing(cycles=4)
    swing = {name: timing[name][:20].sum() / timing[name].sum() for name in RECORDED}
    agree = [name for name, (part, _) in RECORDED.items() if (swing[name] > 0.5) == (part == "swing")]
    assert len(agree) >= 6, swing


def test_blood_is_neither_lost_nor_made():
    # Same blood everywhere, nobody uses oxygen, lungs in balance: only the skin may add oxygen.
    blood = Circulation(0.0, saturation=0.5)
    before = blood.content.copy()
    blood.step(DT, {"trunk": 0.0}, 1.0, 0.5)
    change = blood.content - before
    change[INDEX["skin"]] -= DT * 0.012 * 0.5 * CAPACITY / blood.volume[INDEX["skin"]]
    assert np.abs(change).max() < 1e-12
    assert np.isclose(blood.volume.sum(), circulation.BLOOD_VOLUME)


def test_oxygen_in_the_vessels_is_ordered_as_in_the_animal():
    organs = Organs()
    for _ in range(round(300 / 0.01)):
        organs.step(0.01, {"trunk": 0.01, "tail": 0.01, "hindlimbs": 0.01, "forelimbs": 0.005}, 0.004)
    level = organs.blood.saturation
    assert level("lungs") > level("aorta") > level("right_atrium")
    assert level("lung_arch") < level("aorta")  # the spiral valve
    assert level("skin") > level("trunk")  # skin breathing
    assert level("aorta") > 0.6


def test_rest_is_sustainable_but_a_long_dive_is_not():
    resting, diving = Organs(), Organs()
    for _ in range(round(600 / 0.01)):
        resting.step(0.01, {}, 0.004)
        diving.step(0.01, {"trunk": 0.02, "tail": 0.02}, 0.0)
    assert not resting.needs_air and diving.needs_air
    flow = resting.blood.flow["heart"] * 60 / 0.0386  # ml per min and kg
    assert 30 < flow < 106  # measured in resting salamanders
    assert resting.power == pytest.approx(RESTING_POWER)


def test_throat_pumps_as_measured_in_living_salamanders():
    animal, depth = Salamander(shore=3.5), []
    for step in range(round(8 / DT)):
        animal.step()
        if step * DT >= 3:
            depth.append(-0.8 * animal.data.joint("hyoid").qpos[0])
    depth = np.array(depth)
    assert 0.0014 < np.ptp(depth) < 0.0030  # nearly 2 mm, a bit more when the lungs are filled
    spectrum = np.abs(np.fft.rfft(depth - depth.mean()))
    assert np.fft.rfftfreq(len(depth), DT)[spectrum.argmax()] == pytest.approx(2.0, abs=0.2)  # 120 per minute
    assert np.degrees(animal.data.joint("jaw").qpos[0]) < 3  # mouth closed, air comes through the nose


def test_lung_air_never_holds_more_oxygen_than_air():
    organs = Organs()
    for wanted, inhaled in ((0.05, 0.01), (-0.2, 0.0), (0.05, 0.0), (0.05, 0.01)):
        before = organs.lung_volume
        for _ in range(500):
            organs.float_to(DT, wanted, 0.0, 1.2, inhaled)
            assert organs.lung_oxygen <= 0.21 * organs.lung_volume + 1e-9
        if wanted > 0 and not inhaled:
            assert organs.lung_volume <= before  # no refill under water


def test_no_fresh_air_without_throat_muscles():
    animal = Salamander(shore=3.5, organs=Organs(saturation=0.4))
    throat = [i for i, name in enumerate(animal.muscle_names)
              if name.startswith(("rectus_cervicis", "intermandibularis", "genio_hyoideus"))]
    healthy = Salamander(shore=3.5, organs=Organs(saturation=0.4))
    animal.gain0[throat] = 0
    for _ in range(round(10 / DT)):
        animal.step(0.0)
        healthy.step(0.0)
    assert animal.organs.lung_oxygen < 0.7 * healthy.organs.lung_oxygen


def leg_depth(animal):
    """How deep the drawn legs reach into the drawn trunk, in mm. Negative means a gap.

    Leaves out the first 60 % of the upper leg, which belongs in the shoulder or hip.
    """
    d, points, radii = animal.data, [], []
    for leg in LEGS:
        upper, lower, foot = (d.body(leg + part) for part in ("", "_lower", "_foot"))
        for t in np.linspace(0.6, 1, 4):
            points.append(upper.xpos + t * (lower.xpos - upper.xpos))
            radii.append(2.9)
        for t in np.linspace(0.2, 1, 6):
            points.append(lower.xpos + t * (foot.xpos - lower.xpos))
            radii.append(2.4 - 0.8 * t)
        for n in range(len(anatomy.DIGITS[leg.split("_")[0]])):
            for joint in anatomy.digit(leg, n)[2:] - anatomy.ORIGIN[leg + "_foot"]:
                points.append(foot.xpos + foot.xmat.reshape(3, 3) @ joint / 1000)
                radii.append(0.75)
    points, radii, depth = np.array(points), np.array(radii), -np.inf
    for i in range(body.LINKS):
        link = d.body(f"link{i}")
        seen = (points - link.xpos) @ link.xmat.reshape(3, 3) * 1000
        beside = (seen[:, 0] <= 0) & (seen[:, 0] >= -body.LINK * 1000)
        if beside.any():
            depth = max(depth, (radii - TRUNK(seen + anatomy.ORIGIN[f"link{i}"]))[beside].max())
    return depth


TRUNK = anatomy.trunk_shape()[2]
SITUATIONS = {
    "walking": (dict(shore=3.5), 12, lambda t: (2.5,)),
    "swimming": (dict(shore=-3, in_water=True), 12, lambda t: (4.5,)),
    "fastest": (dict(shore=-3, in_water=True), 40, lambda t: (5.0,)),
    "changing gait in the water": (dict(shore=-3, in_water=True), 16, lambda t: (2.5 if t % 4 < 2 else 4.5,)),
    "turning on land": (dict(shore=3.5), 12, lambda t: (2.5, 1)),
    "turning in the water": (dict(shore=-3, in_water=True), 20, lambda t: (4.5, 1 if t < 10 else -1)),
    "on its own, from land into the water and up for air": ({}, 90, lambda t: ()),
}


@pytest.mark.parametrize("situation", SITUATIONS)
def test_legs_stay_outside_the_body_and_the_back_stays_up(situation):
    settings, seconds, drive = SITUATIONS[situation]
    animal = Salamander(**settings)
    depth, back_up = [], []
    for step in range(round(seconds / DT)):
        animal.step(*drive(step * DT))
        if step % 20 == 0:
            depth.append(leg_depth(animal))
            back_up.append(animal.data.xmat[animal.trunk, 8])
    assert max(depth) < 0.5, f"{max(depth):.1f} mm at {np.argmax(depth) * 20 * DT:.1f} s"
    assert min(back_up) > 0.6, f"{min(back_up):.2f} at {np.argmin(back_up) * 20 * DT:.1f} s"


def test_drawing_does_not_change_the_physics():
    plain, drawn = Salamander(), Salamander(drawn=True)
    for step in range(round(2 / DT)):
        plain.step()
        drawn.step()
        if step % 50 == 0:
            drawn.show("blood", mujoco.MjvOption())
    assert np.array_equal(plain.data.qpos, drawn.data.qpos)


def test_everything_inside_stays_under_the_skin():
    for name, layer in anatomy.build().items():
        if layer["group"]:
            assert anatomy.depth_under_skin(layer["vertices"]).min() > 0, name


def test_surfaces_are_closed_and_face_outwards():
    for name in ("skin", "liver", "stomach", "ventricle", "bone", "blood_aorta", "muscle_pectoralis_right"):
        v, f = anatomy.build()[name]["vertices"], anatomy.build()[name]["faces"]
        volume = np.einsum("ij,ij->", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])) / 6
        assert volume > 0, name
        if name == "skin":  # about as much water as the animal weighs
            assert 25_000 < volume < 50_000


def test_skeleton_has_the_bones_of_the_atlas():
    assert len(anatomy.VERTEBRAE) == 40
    assert [n for *_, n in anatomy.DIGITS["front"]] == [1, 2, 3, 2]
    assert len(anatomy.DIGITS["hind"]) == 5
