"""Do the pictures show what they should? Needs a graphics card with OpenGL 4.1."""
import mujoco
import numpy as np
import pytest

from body import DT
from renderer import EFFECTS, Renderer, ball, blades, box, daylight_colors, fine_day, parts_of, window_less
from salamander import VIEWS, Salamander, camera_for

SUN = np.array([-.62, -.50, .75])


@pytest.fixture(scope="module")
def shore():
    """The newt at the edge of the water: (renderer, function that takes a picture)."""
    try:
        window_less().release()
    except Exception as problem:
        pytest.skip(f"no graphics card: {problem}")
    animal, options = Salamander(shore=.02, drawn=True), mujoco.MjvOption()
    for _ in range(round(1 / DT)):
        animal.step()
    animal.show("skin", options)
    renderer, camera = Renderer(animal.model, (320, 180)), camera_for(animal)
    camera.elevation, camera.azimuth = -24, 60

    def photo(light=1.0, off=(), **weather):
        renderer.off, now = set(off), fine_day() | weather
        return renderer.picture(animal.data, camera, options, daylight_colors(light, now, SUN), now, clock=3.0).astype(float)

    return renderer, photo


@pytest.mark.parametrize("effect", EFFECTS)
def test_every_effect_can_be_seen(shore, effect):
    _, photo = shore
    weather = {"fog": 1.0} if effect == "fog" else {}
    change = np.abs(photo(**weather) - photo(off=[effect], **weather)).max(-1)
    print(effect, (change > 4).mean())
    assert (change > 4).mean() > .01, f"{effect} changes {100 * (change > 4).mean():.2f} % of the picture"


def test_the_same_moment_gives_the_same_picture(shore):
    _, photo = shore
    assert np.abs(photo() - photo()).max() <= 1


def test_day_night_and_lightning(shore):
    _, photo = shore
    day, night, flash = photo().mean(), photo(light=0.0).mean(), photo(light=0.0, flash=1.0).mean()
    assert 60 < day < 200
    assert 5 < night < .6 * day
    assert flash > 1.3 * night


def test_all_views_can_be_drawn():
    animal, options = Salamander(drawn=True), mujoco.MjvOption()
    try:
        renderer = Renderer(animal.model, (320, 180), 1)
    except Exception as problem:
        pytest.skip(f"no graphics card: {problem}")
    pictures = []
    for view in VIEWS:
        animal.show(view, options)
        pictures.append(renderer.picture(animal.data, camera_for(animal), options).astype(float))
    for n, one in enumerate(pictures):
        for other in pictures[:n]:
            assert (np.abs(one - other).max(-1) > 12).mean() > .005


def test_simple_shapes_are_closed():
    for v, f in (box(), ball()):
        a, b, c = (v[f[:, k]] for k in range(3))
        volume = (a * np.cross(b, c)).sum() / 6
        assert volume > 3.5  # the triangles look outwards. The cube has 8, the ball 4.19


def test_skins_bend_as_in_mujoco(shore):
    """The graphics card bends the skins. The same sum here must give the places that MuJoCo calculates."""
    renderer, _ = shore
    model, data = renderer.model, mujoco.MjData(renderer.model)
    data.qpos[7:] += np.random.default_rng(0).normal(0, .2, model.nq - 7)
    mujoco.mj_kinematics(model, data)
    options, scene = mujoco.MjvOption(), mujoco.MjvScene(model, 20000)
    options.skingroup[:] = 1
    mujoco.mjv_updateScene(model, data, options, None, mujoco.MjvCamera(), mujoco.mjtCatBit.mjCAT_ALL, scene)
    with renderer.gl:
        rest, _, _, bones, weights = [np.frombuffer(buffer.read(), "u2" if kind == "4u2" else "f4") for buffer, kind, _ in renderer.skin_parts]
    rest, bones, weights = rest.reshape(-1, 3), bones.reshape(-1, 4), weights.reshape(-1, 4)
    turn, shift = renderer.bend(data)
    place = sum(weights[:, k, None] * (np.einsum("nij,nj->ni", turn[bones[:, k]], rest) + shift[bones[:, k]]) for k in range(4))
    for n in np.flatnonzero(model.skin_inflate == 0):
        part = slice(model.skin_vertadr[n], model.skin_vertadr[n] + model.skin_vertnum[n])
        assert np.abs(place[part] - scene.skinvert.reshape(-1, 3)[part]).max() < 1e-6


def test_leaves_know_along_and_across():
    from sculpt import tube
    v, f, uv = tube(np.linspace([0, 0, 0], [0, .1, .3], 6), .004, .001, across=[1, 0, 0], sides=6)
    along, across, half = blades(v, uv[:, 0], parts_of(f, len(v))).T
    assert abs(np.ptp(along) - np.hypot(.1, .3)) < 1e-3
    assert np.allclose(np.abs(across), np.abs(v[:, 0]), atol=1e-4)
    assert np.allclose(half, .004, atol=1e-4)
