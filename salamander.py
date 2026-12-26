"""The whole animal: nerves, body and organs together.

uv run salamander.py                 walking and swimming speed for several drives
uv run salamander.py --muscles       when each limb muscle fires, compared with recordings
uv run salamander.py --video         write salamander.mp4 and the pictures in docs/
uv run mjpython salamander.py --live watch it in a window (plain python on Linux and Windows)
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

import anatomy
import body
from body import DT, LEGS, WATER, WATER_LEVEL
from muscles import both_sides
from organs import MUSCLE_EFFICIENCY, Organs
from outline import LENGTH, LINKS
from spinal_cord import LIMB_DRIVE_MAX, LIMBS, SEGMENTS, SpinalCord, body_response, limb_response

WALK, SWIM = 2.5, 4.5
SLOW = 5  # blood and organs take one step in five
DRY = 1e-9  # not 0: MuJoCo would then fall back to its box model and add water drag on land
# Stretch reflex, chosen by trial: activation per relative stretch, and per stretch speed (s).
REFLEX, REFLEX_SPEED, TONE = 15.0, 0.25, 0.005
THROAT_RATE, THROAT_STROKE = 2.0, 0.002  # Hz and m, measured in Salamandra by Willem (in Francis 1934)
THROAT_AREA = 1.2e-4  # m2, estimated from the head outline
BITE = 0.3  # s (chosen)
STEEP = 0.6  # steepest path up or down in water, as a sine
HOLDING_COST = 0.01  # share of peak force times peak speed that a tensed muscle burns (chosen)


class Salamander:
    def __init__(self, shore=0.15, in_water=False, organs=None, drawn=False, world=None, files=None, **cord):
        """drawn adds skin, bones, vessels and so on for the eye. The physics is the same without them.

        world and its files replace the plain shore, see swamp.solid().
        """
        looks, files = (anatomy.xml(), anatomy.assets() | (files or {})) if drawn else (("", ""), files or {})
        self.model = mujoco.MjModel.from_xml_string(body.model_xml(shore, looks, world), files)
        self.data = mujoco.MjData(self.model)
        self.cord = SpinalCord(**cord)
        self.organs = organs or Organs()
        self.swim_height = -0.07  # m, where it likes to swim
        self.tilt_gain = 2.0
        self.float_high, self.tilt = 0.05, 0.6  # m above the surface and rad, keeps the nose out (by trial)
        self.breath = 0.0  # s since the nose came out of the water
        self.snap = 0.0  # s left of a bite
        self.floor = None  # function (x, y) -> height of the ground. With it the toes hold on under water, see grip()
        self.holds = [None] * LIMBS  # where each foot holds on
        self.rolls = 0.0  # the way it is rolling back onto its belly
        if in_water:
            self.data.qpos[2] = self.swim_height
        m = self.model
        self.wet_geoms = np.flatnonzero(m.geom_fluid[:, 0] > 0)
        lungs = m.body("lungs").id
        self.lungs, self.trunk = lungs, m.body("link2").id
        self.feet = np.array([m.body(f"{leg}_foot").id for leg in LEGS])
        self.lung_geoms = [m.geom("lung_left").id, m.geom("lung_right").id]
        self.wet_geoms = self.wet_geoms[m.geom_bodyid[self.wet_geoms] != lungs]
        m.geom_fluid[self.lung_geoms, 0] = DRY
        inner = np.isin(m.geom_bodyid, [m.body("jaw").id, m.body("hyoid").id])  # inside the head: no drag
        m.geom_fluid[inner, 0] = DRY
        self.wet_geoms = self.wet_geoms[~inner[self.wet_geoms]]
        self.solid = np.flatnonzero((m.body_mass > 0) & (np.arange(m.nbody) != lungs))
        size = m.geom_size[self.wet_geoms]
        ellipsoid = m.geom_type[self.wet_geoms] == mujoco.mjtGeom.mjGEOM_ELLIPSOID
        self.half_height = np.where(ellipsoid, size[:, 2], size[:, 0])
        density = np.full(m.nbody, WATER)
        density[[m.body(f"link{i}").id for i in range(1, 5)]] = body.TRUNK_DENSITY
        # Legs are separate bodies, so each body has a single density.
        self.lightness = WATER / density
        excess = (m.body_mass * (1 - self.lightness))[self.solid].sum() + m.body_mass[lungs]
        self.neutral_volume = excess / WATER * 1e6  # ml
        self.connect_muscles()

    def connect_muscles(self):
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        self.rest = d.ten_length.copy()
        m.actuator_lengthrange[:] = np.outer(self.rest, [0.75, 1.25])  # strongest at rest length
        muscles = [muscle for _, muscle, _ in both_sides()]
        self.peak_force = np.array([muscle.force for muscle in muscles])
        self.regions = {name: np.array([muscle.region == name for muscle in muscles])
                        for name in ("forelimbs", "hindlimbs", "trunk", "tail")}
        self.muscle_names = [f"{muscle.name}_{side}" for side, muscle, _ in both_sides()]
        self.gain0 = m.actuator_gainprm[:, 2].copy()

        def address(joint):
            return m.joint(joint).qposadr[0], m.joint(joint).dofadr[0]

        joints = [f"spine{i}" for i in range(1, LINKS)]
        joints += [f"{leg}_{part}" for leg in LEGS for part in ("swing", "lift", "roll", "bend", "ankle")]
        joints += [f"pitch{i}" for i in range(1, LINKS)] + [f"twist{i}" for i in range(1, LINKS)]
        joints += ["jaw", "hyoid"]
        self.joint_qpos, self.joint_dof = np.array([address(j) for j in joints]).T
        self.posture = np.zeros(len(joints))  # what the nerves ask for
        self.last_posture = self.posture.copy()
        self.burnt, self.gulped, self.steps = np.zeros(m.nu), 0.0, 0  # W and ml of air since the last step of the organs

    def recruit(self):
        """Nerves ask for a posture. Every muscle that is longer than it would be there pulls."""
        d = self.data
        moment = np.zeros((self.model.nu, self.model.nv))
        mujoco.mju_sparse2dense(moment, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind)
        away = d.qpos[self.joint_qpos] - self.posture
        speed = d.qvel[self.joint_dof] - (self.posture - self.last_posture) / DT
        self.last_posture[:] = self.posture
        pull = moment[:, self.joint_dof] @ (REFLEX * away + REFLEX_SPEED * speed) / self.rest
        d.ctrl[:] = np.clip(TONE + pull, 0, 1)

    def submerged(self, z, half_height):
        return np.clip((WATER_LEVEL - z + half_height) / (2 * half_height), 0, 1)

    @property
    def in_water(self):
        return self.data.xipos[self.trunk, 2] < WATER_LEVEL

    @property
    def at_surface(self):
        return self.in_water and self.data.xpos[self.trunk, 2] > WATER_LEVEL - 0.03

    @property
    def upright(self):
        return self.data.xmat[self.trunk, 8] > 0.75

    @property
    def nostrils_in_air(self):
        return self.data.site("nostrils").xpos[2] > WATER_LEVEL

    def reflex(self):
        """The simplest possible brain: walk on land, swim in water, rest when out of breath."""
        if self.organs.exhausted or (self.at_surface and self.organs.needs_air):
            return 0.0  # out of breath: float and breathe
        return SWIM if self.in_water else WALK

    def obey(self, effort, turn, climb, ground):
        """The brain stem turns the wishes of the brain into a drive: (drive, turn). Reflexes come first.

        ground is the height of the ground under the animal, climb changes the depth it swims at.
        """
        self.swim_height = np.clip(self.swim_height + 0.004 * climb, ground + 0.03, max(WATER_LEVEL - 0.04, ground + 0.03))
        if self.reflex() == 0.0:
            return 0.0, 0.0
        if self.in_water and self.organs.needs_air:
            return SWIM, turn  # up to the surface, whatever the brain wants
        rests = effort < 0.15
        if self.floor and self.in_water and climb <= 0 and effort < 0.6:  # down to the bottom, to rest or walk there
            if not self.upright:  # off the ground, there it can turn its belly down
                self.swim_height = min(ground + 0.07, WATER_LEVEL - 0.02)
                return SWIM, 0.0
            self.swim_height = ground + 0.010
            if self.data.xpos[self.trunk, 2] > ground + 0.055:
                return SWIM, turn  # first it has to get there
            return (0.0, 0.0) if rests else (1.5 + effort / 0.6, turn)
        if rests:
            return 0.0, 0.0
        slow, fast = (3.3, 5.0) if self.in_water else (1.5, 3.0)
        return slow + (fast - slow) * effort, turn

    def grip(self, drive, legs):
        """Under water the animal weighs almost nothing. Without toes that hold on, it could neither walk nor rest there.

        A foot that is close to the ground and not swinging forward pulls itself to the place where it came down,
        with 50 mN at most (chosen; the animal weighs 380 mN in air).
        """
        d = self.data
        d.xfrc_applied[self.feet] = 0
        d.xfrc_applied[self.trunk] = 0
        low = self.floor and self.in_water and d.xpos[self.trunk, 2] < self.floor(*d.xpos[self.trunk, :2]) + 0.03
        if low and self.upright and self.organs.needs_air and self.at_surface:
            # Too shallow to float: both front legs push the chest up until the nose is out, with 50 mN each at most.
            under = WATER_LEVEL + 0.004 - d.site("nostrils").xpos[2]
            push = np.array([0, 0, np.clip(20 * under, 0, 0.1)])
            d.xfrc_applied[self.trunk] = [*push, *np.cross(0.02 * d.xmat[self.trunk].reshape(3, 3)[:, 0], push)]
        if low and not self.upright:
            # On its back in shallow water there is no room to paddle. It pushes itself over against the ground:
            # 2 mN m at most, as two feet with 50 mN each would do 2 cm beside the spine (chosen).
            nose, left, back = d.xmat[self.trunk].reshape(3, 3).T
            tilt = np.arctan2(left[2], back[2])
            if back[2] < 0 and self.rolls:
                tilt = self.rolls * abs(tilt)
            d.xfrc_applied[self.trunk, 3:] = -0.002 * np.clip(tilt, -1, 1) * nose
        if self.floor is None or not self.in_water or not self.upright or drive >= SWIM or self.organs.needs_air:
            self.holds = [None] * LIMBS
            return
        lift = legs[:, 1]
        for n, foot in enumerate(self.feet):
            place = d.xpos[foot]
            if drive > 0 and lift[n] > 1e-3:
                self.holds[n] = None
                continue
            if self.holds[n] is None:
                ground = self.floor(*place[:2])
                if place[2] > ground + 0.014:
                    continue
                self.holds[n] = np.array([*place[:2], ground + 0.001])
            pull = 4.0 * (self.holds[n] - place)
            size = np.linalg.norm(pull)
            if size > 0.05:  # it slips
                pull *= 0.05 / size
                self.holds[n] = place + pull / 4.0
            d.xfrc_applied[foot, :3] = pull

    def put(self, x, y, z, heading):
        """Start again somewhere else, with fresh organs."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = x, y, z, np.cos(heading / 2), 0, 0, np.sin(heading / 2)
        self.organs, self.swim_height = Organs(), z
        self.burnt[:], self.gulped = 0, 0.0
        self.holds = [None] * LIMBS
        self.posture[:] = self.last_posture[:] = 0
        self.model.actuator_gainprm[:, 2] = self.gain0
        mujoco.mj_forward(self.model, self.data)

    def head_tilt(self, climb):
        """Steer up and down with the head, like an elevator on a plane (rad, positive is up)."""
        if self.organs.needs_air and self.at_surface:
            return self.tilt  # close to the surface: nostrils out
        nose_up = self.data.xmat[self.trunk, 6]  # sine of the pitch angle of the trunk
        tilt = np.clip(self.tilt_gain * (np.clip(4 * climb, -STEEP, STEEP) - nose_up), -0.5, 0.5)
        return tilt if self.data.xmat[self.trunk, 8] > -0.2 else -tilt  # on its back the neck has to bend the other way

    def righting(self):
        """The inner ear feels a tilt to the side. In water the front legs twist against it, like fins."""
        legs = np.zeros((LIMBS, 5))
        if self.in_water:
            left_side_up, back_up = self.data.xmat[self.trunk, 7:9]
            tilt = np.arctan2(left_side_up, back_up)
            if back_up < 0 and self.rolls:  # on its back it keeps rolling the same way until it is over
                tilt = self.rolls * abs(tilt)
            self.rolls = np.sign(tilt)
            tilt = np.clip(tilt, -0.6, 0.6)
            legs[:2, 2] = tilt, -tilt
        return legs

    def breathe(self):
        """Jaw angle (rad) and depth of the mouth floor (m). Air is pumped, there is no diaphragm."""
        self.snap = max(self.snap - DT, 0)
        bite = np.radians(35) * np.sin(np.pi * self.snap / BITE)
        if not self.nostrils_in_air:
            self.breath = 0.0  # the next stroke starts when the nose is out of the water
            return bite, 0.1 * THROAT_STROKE * (self.snap > 0)
        self.breath += DT
        depth = THROAT_STROKE * (1.4 if self.organs.glottis_open else 1.0)
        stroke = 0.5 - 0.5 * np.cos(2 * np.pi * THROAT_RATE * self.breath)
        gulp = np.radians(12) * stroke if self.in_water and self.organs.glottis_open else 0.0
        return max(gulp, bite), depth * (stroke - 0.25) / 0.8  # the floor moves down and back

    def inhaled(self):
        """Air (ml) that the rising mouth floor pushes towards the lungs in this step."""
        rising = max(-self.data.joint("hyoid").qvel[0], 0) * 0.8
        return rising * DT * THROAT_AREA * 1e6 if self.nostrils_in_air else 0.0

    def step(self, drive=None, turn=0.0):
        m, d, organs = self.model, self.data, self.organs
        drive = self.reflex() if drive is None else drive
        self.cord.step(DT, drive, turn)
        legs, end = self.cord.leg_targets, SEGMENTS + 5 * LIMBS
        self.grip(drive, legs)
        self.posture[:SEGMENTS] = self.cord.joint_targets
        self.posture[SEGMENTS:end] = (legs + self.righting()).ravel()
        height = WATER_LEVEL + self.float_high if organs.needs_air else self.swim_height
        climb = height - d.xipos[self.trunk, 2]
        self.posture[end] = self.head_tilt(climb) if self.in_water else 0.0
        self.posture[-2:] = self.breathe()
        self.recruit()
        if organs.exhausted:
            d.ctrl[:] = 0

        wet = self.submerged(d.geom_xpos[self.wet_geoms, 2], self.half_height)
        m.geom_fluid[self.wet_geoms, 0] = np.maximum(wet, DRY)
        m.body_gravcomp[self.solid] = self.lightness[self.solid] * self.submerged(
            d.xipos[self.solid, 2], 0.008
        )
        if self.in_water:
            organs.float_to(DT, climb, d.subtree_linvel[1, 2], self.neutral_volume, self.inhaled())
        lift = WATER * organs.lung_volume * 1e-6 * self.submerged(d.xipos[self.lungs, 2], 0.004)
        m.body_gravcomp[self.lungs] = lift / m.body_mass[self.lungs]

        # The force of the water is exact, but the implicit integrator does without its derivative, which took 80 % of the
        # time. Speeds change by less than 1 %.
        mujoco.mj_step1(m, d)
        water, m.opt.density, m.opt.viscosity = (m.opt.density, m.opt.viscosity), 0, 0
        mujoco.mj_step2(m, d)
        m.opt.density, m.opt.viscosity = water
        mujoco.mj_subtreeVel(m, d)
        work = np.maximum(d.actuator_force * d.actuator_velocity, 0) / MUSCLE_EFFICIENCY
        holding = HOLDING_COST * self.peak_force * 5 * self.rest * d.act
        self.burnt += (work + holding) / SLOW
        self.gulped += self.inhaled()
        self.steps += 1
        if self.steps % SLOW == 0:  # blood and organs change slowly
            organs.step(SLOW * DT, {name: self.burnt[mask].sum() for name, mask in self.regions.items()}, self.gulped)
            self.burnt[:], self.gulped = 0, 0.0
            for name, mask in self.regions.items():
                m.actuator_gainprm[mask, 2] = self.gain0[mask] * organs.strength(name)

    def color(self):
        """Only for the picture: heartbeat, breath, nerve signals, active muscles, oxygen in the blood."""
        m, d, organs = self.model, self.data, self.organs

        def paint(name, rgb):
            m.skin(name).rgba[:3] = rgb

        # The atria contract first, then the ventricle.
        m.skin("ventricle").inflate = 0.0003 * np.sin(organs.heart_phase)
        m.skin("atria").inflate = 0.0003 * np.sin(organs.heart_phase + 0.7 * np.pi)
        m.skin("lungs").inflate = np.clip(0.0004 * (organs.lung_volume - 2), -0.0008, 0.0008)

        def oxygen_color(pool):
            red = np.clip((organs.blood.saturation(pool) - 0.1) / 0.7, 0, 1)
            return red * np.array([0.9, 0.07, 0.07]) + (1 - red) * np.array([0.12, 0.2, 0.72])

        for name in anatomy.build():
            if name.startswith("blood_"):
                paint(name, oxygen_color(name.removeprefix("blood_")))

        def nerve_color(signal):
            signal = np.clip(signal, 0, 1)
            return (1 - signal) * np.array([0.95, 0.87, 0.6]) + signal * np.array([1.0, 0.22, 0.05])

        bursts = self.cord.bursts / np.radians(30)
        for n in range(SEGMENTS):
            paint(f"segment{n}_left", nerve_color(bursts[n]))
            paint(f"segment{n}_right", nerve_color(bursts[SEGMENTS + n]))
        for leg, burst in zip(LEGS, bursts[2 * SEGMENTS:]):
            paint(f"nerves_{leg}", nerve_color(burst / 1.4))
        shorter = np.sqrt(self.rest / d.ten_length)  # a muscle keeps its volume, so it bulges
        for name, active, bulge, force in zip(self.muscle_names, d.act, shorter, self.peak_force):
            glow = 0.42 + 0.58 * np.clip(4 * active, 0, 1)
            paint(f"muscle_{name}", (glow, glow * 0.98, glow * 0.98))
            m.skin(f"muscle_{name}").inflate = 0.0007 * force**0.5 * np.clip(bulge - 1, -0.3, 0.3)

    def show(self, view, options):
        """Pick what is visible. The skin stays as a faint shadow around the inner parts."""
        self.color()
        ghost = {"skin": 1, "muscles": 0, "skeleton": 0}.get(view, 0.04)
        self.model.skin("skin").rgba[3] = ghost
        # Even a ghost casts a shadow on what is inside, so light the inner parts from the camera.
        self.model.vis.headlight.diffuse[:] = 0.28 if ghost in (0, 1) else 0.7
        shown = {"skin": (0,), "muscles": (0, 1, 4), "skeleton": (0, 4), "nerves": (0, 5), "blood": (0, 3),
                 "organs": (0, 2)}[view]
        options.skingroup[:] = [group in shown for group in range(len(options.skingroup))]
        options.tendongroup[:] = 0
        options.geomgroup[3] = 0
        if view == "blood":  # the heart belongs to the vessels
            options.skingroup[2] = 1
        self.model.skin("tongue").rgba[3] = view in ("skin", "organs")
        for name, layer in anatomy.build().items():
            if layer["group"] == 2 and name not in ("ventricle", "atria"):
                self.model.skin(name).rgba[3] = 0 if view == "blood" else 1


def travel(drive, in_water, seconds=30, settle=12, **cord):
    """Mean speed in m/s along the body axis; positive means head first."""
    animal = Salamander(shore=-3 if in_water else 3.5, in_water=in_water, **cord)
    d = animal.data
    points, axes = [], []
    for step in range(round(seconds / DT)):
        animal.step(drive)
        if step * DT >= settle:
            points.append(d.subtree_com[1, :2].copy())
            axes.append(d.body("link0").xpos[:2] - d.body("link5").xpos[:2])
    axes = np.array(axes)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    velocity = np.diff(points, axis=0) / DT
    return (velocity * axes[1:]).sum(axis=1).mean()


def camera_for(animal):
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 0.21, -32, 115
    camera.lookat[:] = animal.data.xpos[animal.trunk]
    return camera


VIEWS = {"skin": "Skin", "muscles": "Muscles: bright = pulling", "skeleton": "Skeleton",
         "nerves": "Nerves: red = firing", "blood": "Blood: red = rich in oxygen", "organs": "Organs"}


def film(view, path, seconds=26, fps=25, size=(800, 450)):
    animal = Salamander(drawn=True)
    renderer = mujoco.Renderer(animal.model, size[1], size[0])
    camera, options = camera_for(animal), mujoco.MjvOption()
    font = ImageFont.load_default(26)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "17", path],
        stdin=subprocess.PIPE)
    bursts = []
    for step in range(round(seconds / DT)):
        animal.step()
        bursts.append(animal.cord.bursts)
        if step % round(1 / fps / DT):
            continue
        camera.lookat[:] += 0.1 * (animal.data.xpos[animal.trunk] - camera.lookat)
        camera.azimuth = 115 + 25 * np.sin(step * DT / 4)
        animal.show(view, options)
        renderer.update_scene(animal.data, camera, options)
        picture = Image.fromarray(renderer.render())
        ImageDraw.Draw(picture).text((20, 16), VIEWS[view], font=font, fill="white")
        ffmpeg.stdin.write(picture.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")
    return np.array(bursts)


def portraits(size=(960, 540)):
    """docs/anatomy.png: the same moment of a walk in all views, from close up."""
    animal = Salamander(shore=2, drawn=True)
    for _ in range(round(10.6 / DT)):
        animal.step()
    renderer, options = mujoco.Renderer(animal.model, size[1], size[0]), mujoco.MjvOption()
    camera, font = camera_for(animal), ImageFont.load_default(26)
    camera.distance, camera.elevation, camera.azimuth = 0.105, -30, 118
    camera.lookat[:] = animal.data.body("link2").xpos + [-0.012, 0, 0]
    sheet = Image.new("RGB", (3 * size[0], 2 * size[1]))
    for n, (view, title) in enumerate(VIEWS.items()):
        animal.show(view, options)
        renderer.update_scene(animal.data, camera, options)
        picture = Image.fromarray(renderer.render())
        ImageDraw.Draw(picture).text((20, 16), title, font=font, fill="white")
        sheet.paste(picture, (n % 3 * size[0], n // 3 * size[1]))
    sheet.save("docs/anatomy.png")


def video():
    Path("docs").mkdir(exist_ok=True)
    with TemporaryDirectory() as folder, ProcessPoolExecutor(6) as pool:
        sheet = pool.submit(portraits)
        parts = [f"{folder}/{view}.mp4" for view in VIEWS]
        bursts = list(pool.map(film, VIEWS, parts))[0]
        inputs = [word for part in parts for word in ("-i", part)]
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex",
             "xstack=inputs=6:layout=0_0|w0_0|w0+w1_0|0_h0|w0_h0|w0+w1_h0", "-pix_fmt", "yuv420p", "-crf", "20", "salamander.mp4"],
            check=True)
        sheet.result()
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", "salamander.mp4", "-vf",
         "setpts=PTS/2,fps=7,scale=780:-1:flags=lanczos,split[a][b];[a]palettegen=64[p];[b][p]paletteuse=dither=none",
         "docs/salamander.gif"], check=True)
    plot(bursts)


# When a muscle fires while walking, from recordings in living salamanders. "stance" or "swing" is
# the part of the step with most of the activity.
RECORDED = {
    "pifi": ("swing", "Ashley-Ross 1995; Pierce 2020"),
    "caudofemoralis": ("stance", "Ashley-Ross 1995; Pierce 2020"),
    "pife": ("stance", "Ashley-Ross 1995"),
    "iliofibularis": ("swing", "Ashley-Ross 1995"),
    "iliotibialis": ("swing", "Ashley-Ross 1995; Pierce 2020"),
    "dorsalis_scapulae": ("swing", "Pierce 2020"),
    "latissimus_dorsi": ("swing", "Pierce 2020"),
    "anconaeus": ("stance", "Pierce 2020"),
}


def muscle_timing(cycles=8, bins=40):
    """Mean activation of every limb muscle over one step. The leg swings forward in the first half."""
    animal = Salamander(shore=3.5)
    limb = {"forelimbs": 0, "hindlimbs": 2}
    muscles = [(i, muscle.name, limb[muscle.region] + (side == "right"))
               for i, (side, muscle, _) in enumerate(both_sides()) if muscle.region in limb]
    total, count = {name: np.zeros(bins) for _, name, _ in muscles}, np.zeros(bins)
    period = 1 / limb_response(WALK)[0]
    for step in range(round((6 + cycles * period) / DT)):
        animal.step(WALK)
        if step * DT < 6:
            continue
        parts = (animal.cord.step_phase / (2 * np.pi) + 0.5) % 1  # 0 to 0.5 is swing
        for i, name, leg in muscles:
            total[name][int(parts[leg] * bins)] += animal.data.act[i]
        for part in parts:
            count[int(part * bins)] += 1
    return {name: values / (count / 2) for name, values in total.items()}


def timing_plot():
    timing = muscle_timing()
    latin = {muscle.name: muscle.latin for _, muscle, _ in both_sides()}
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(9, 6.5))
    grid = np.array([values / values.max() for values in timing.values()])
    axis.imshow(grid, aspect="auto", cmap="Oranges", extent=(0, 100, len(grid), 0))
    axis.axvline(50, color="black", lw=1)
    axis.set_yticks(np.arange(len(grid)) + 0.5, [latin[name] for name in timing])
    axis.set_xlabel("one step (%): the leg swings forward, then pushes on the ground")
    axis.set_title("Simulated muscle activity while walking")
    fig.tight_layout()
    fig.savefig("docs/muscle_timing.png", dpi=130)
    for name, values in timing.items():
        swing = values[: len(values) // 2].sum() / values.sum()
        seen = "swing" if swing > 0.5 else "stance"
        recorded, source = RECORDED.get(name, ("", ""))
        verdict = "" if not recorded else "agrees" if seen == recorded else "DIFFERS"
        print(f"{name:22} {100 * swing:3.0f} % in swing   recorded: {recorded:7} {verdict:8} {source}")


def plot(bursts):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(bursts)) * DT
    rows = [*range(SEGMENTS), 2 * SEGMENTS, 2 * SEGMENTS + 2]
    names = [f"body {i + 1}" for i in range(SEGMENTS)] + ["front leg", "hind leg"]
    fig, axis = plt.subplots(figsize=(10, 5))
    for row, i in enumerate(rows):
        color = "#c2571a" if i < 2 * SEGMENTS else "#1f6f78"
        scale = bursts[:, :SEGMENTS].max() if i < 2 * SEGMENTS else bursts[:, 2 * SEGMENTS :].max()
        axis.plot(t, bursts[:, i] / scale * 0.85 - row, color=color)
    axis.set_yticks(-np.arange(len(rows)), names)
    axis.set_xlabel("time (s)")
    axis.set_title("Left side of the simulated spinal cord: walking, then swimming")
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("docs/spinal_cord.png", dpi=130)


def live():
    import mujoco.viewer

    animal, views, chosen = Salamander(drawn=True), list(VIEWS), [0]

    def key(code):
        if code == ord("V"):
            chosen[0] += 1

    print("Press V to change between skin, muscles, skeleton, nerves, blood and organs.")
    with mujoco.viewer.launch_passive(animal.model, animal.data, key_callback=key) as window:
        window.cam.distance, window.cam.elevation, window.cam.azimuth = 0.35, -32, 115
        while window.is_running():
            start = time.time()
            for _ in range(10):
                animal.step()
            with window.lock():
                animal.show(views[chosen[0] % len(views)], window.opt)
                window.cam.lookat[:] = animal.data.xpos[animal.trunk]
            window.sync()
            time.sleep(max(0, 10 * DT - (time.time() - start)))


if __name__ == "__main__":
    if "--live" in sys.argv:
        live()
    elif "--muscles" in sys.argv:
        timing_plot()
    elif "--video" in sys.argv:
        video()
    else:
        print("gait  drive  frequency (Hz)  speed (m/s)  body lengths/s  body lengths/cycle")
        drives = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        wet = [drive > LIMB_DRIVE_MAX for drive in drives]
        with ProcessPoolExecutor(4) as pool:
            speeds = list(pool.map(travel, drives, wet))
        for drive, in_water, speed in zip(drives, wet, speeds):
            f = (body_response if in_water else limb_response)(drive)[0]
            v = speed / LENGTH
            print(f"{'swim' if in_water else 'walk'}  {drive:<5}  {f:<14.2f}  {speed:<11.4f}  {v:<14.2f}  {v / f:.3f}")
