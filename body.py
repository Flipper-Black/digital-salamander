"""The physical body of an Iberian ribbed newt (Pleurodeles waltl): masses, joints, muscles and the shore.

What the animal looks like is in anatomy.py.
"""
import numpy as np

from muscles import both_sides
from outline import LINK, LINKS, outline

DT = 0.002
WATER = 1000.0  # kg/m3
WATER_LEVEL = -0.01  # m, land is at 0
POOL_DEPTH = 0.15
TRUNK_DENSITY = 1060.0  # the lungs balance this in water
LEGS = ("front_left", "front_right", "hind_left", "hind_right")

def lungs_xml():
    # A body of its own, high in the trunk: its lift keeps the back up like in the animal.
    sides = "".join(
        f'<geom name="lung_{name}" class="organ" type="ellipsoid" pos="0 {y} 0" size=".018 .003 .003" '
        'mass="5e-5" fluidshape="ellipsoid" rgba=".95 .75 .8 1"/>'
        for name, y in (("left", 0.005), ("right", -0.005))
    )
    return f'<body name="lungs" pos="{-LINK / 2} 0 .005" gravcomp="1">{sides}</body>'


def leg_xml(name, x):
    # Armature: without it the light legs tremble faster than the time step can follow.
    joint = 'damping="1e-4" armature="2e-6"'
    side = 1 if name.endswith("left") else -1
    foot = f"0 {side * 0.005} -.012"
    return (
        f'<body name="{name}" pos="{x} {side * 0.008} -.002" gravcomp="1">'
        f'<joint name="{name}_swing" axis="0 0 {-side}" range="-90 60" {joint}/>'
        f'<joint name="{name}_lift" axis="{side} 0 0" range="-30 45" {joint}/>'
        # Twist around the upper leg itself. Positive turns the foot back, on both sides.
        f'<joint name="{name}_roll" axis="0 1 {side / 13}" range="-50 110" {joint}/>'
        f'<geom class="leg" type="capsule" size=".0032" fromto="0 0 0 0 {side * 0.013} .001"/>'
        f'{attachments(name)}<body name="{name}_lower" pos="0 {side * 0.013} .001" gravcomp="1">'
        f'<joint name="{name}_bend" axis="{side} 0 0" range="-40 60" {joint}/>'
        f'<geom class="leg" type="capsule" size=".0024" fromto="0 0 0 {foot}"/>'
        f'{attachments(name + "_lower")}<body name="{name}_foot" pos="{foot}" gravcomp="1">'
        f'<joint name="{name}_ankle" axis="{side} 0 0" range="-90 60" {joint}/>'
        # The sole is loosely hinged, so that it settles flat on the ground.
        f'<joint name="{name}_tilt" axis="0 1 0" range="-60 60" stiffness="1e-4" damping="1e-5" armature="1e-7"/>'
        '<geom class="leg" type="ellipsoid" size=".0065 .006 .0015" friction="1.5 .005 .0001"/>'
        f'{attachments(name + "_foot")}</body></body></body>'
    )


def attachments(part):
    """Where muscles hold on to this body part."""
    xml = ""
    for side, muscle, points in both_sides():
        for n, (at, x, y, z) in enumerate(points):
            if at == part:
                xml += (f'<site name="{muscle.name}_{side}_{n}" pos="{x / 1000} {y / 1000} {z / 1000}" '
                        'size=".0003" group="5"/>')
    return xml


def mouth_xml():
    """Lower jaw and tongue skeleton.

    Damping stands for the soft tissue around them. Without it these light parts flap, because
    muscles answer with a delay.
    """
    inner = '<geom class="inner" type="ellipsoid" size="{}" pos="{}"/>'
    return (
        '<body name="jaw" pos="-.017 0 -.0015" gravcomp="1">'
        '<joint name="jaw" axis="0 1 0" range="-2 40" damping="1.3e-3" armature="1e-6"/>'
        + inner.format(".007 .008 .001", ".008 0 -.001") + attachments("jaw") + "</body>"
        # The floor of the mouth sinks down and back.
        '<body name="hyoid" pos="-.014 0 -.004" gravcomp="1">'
        '<joint name="hyoid" type="slide" axis="-.6 0 -.8" range="-.0015 .004" damping="10" armature="1e-3"/>'
        + inner.format(".006 .005 .001", "0 0 0") + attachments("hyoid") + "</body>"
    )


def spine_xml():
    xml = ""
    for i in range(LINKS):
        width, height = outline((i + 0.5) * LINK * 1000) / np.float64(1000)
        density = TRUNK_DENSITY if 1 <= i <= 4 else WATER
        # Each spine joint bends sideways and up and down. It hardly twists: the vertebrae interlock.
        joint = (f'<joint name="spine{i}" axis="0 0 -1" range="-60 60" damping="1e-4" armature="1e-6"/>'
                 f'<joint name="pitch{i}" axis="0 1 0" range="-35 35" stiffness="2e-3" damping="1e-4" armature="1e-6"/>'
                 f'<joint name="twist{i}" axis="1 0 0" range="-10 10" stiffness="5e-2" damping="1e-4" armature="1e-6"/>'
                 if i else '<freejoint name="root"/>')
        start = "0 0 .016" if i == 0 else f"{-LINK} 0 0"
        xml += (
            f'<body name="link{i}" pos="{start}" gravcomp="1">{joint}'
            f'<geom name="link{i}" class="bone" size="{LINK * 0.75} {width} {height}" '
            f'pos="{-LINK / 2} 0 0" density="{density}"/>'
            + attachments(f"link{i}")
        )
        if i == 0:
            xml += '<site name="nostrils" pos="-.002 0 .003" size=".0005" group="4"/>' + mouth_xml()
        if i == 1:
            xml += leg_xml("front_left", -0.012) + leg_xml("front_right", -0.012)
        if i == 2:
            xml += lungs_xml()
        if i == 4:
            xml += leg_xml("hind_left", -0.008) + leg_xml("hind_right", -0.008)
    return xml + "</body>" * LINKS


def shore_xml(shore):
    """Land for x < shore, then a ramp down into the pool."""
    ramp = 0.6
    slope = np.arctan2(POOL_DEPTH, ramp)
    length = np.hypot(POOL_DEPTH, ramp)
    t = 0.02  # half thickness
    cx = shore + ramp / 2 - t * np.sin(slope)
    cz = -POOL_DEPTH / 2 - t * np.cos(slope)
    return f"""
    <geom class="ground" type="box" size="2 1 {t}" pos="{shore - 2} 0 {-t}" material="soil"/>
    <geom class="ground" type="box" size="{length / 2} 1 {t}" pos="{cx} 0 {cz}" euler="0 {np.degrees(slope)} 0" material="soil"/>
    <geom class="ground" type="box" size="2 1 {t}" pos="{shore + ramp + 2} 0 {-POOL_DEPTH - t}" material="soil"/>
    <geom name="water" class="look" type="box" size="2.3 1 .0002" group="1" pos="{shore + 2.3 + ramp * -WATER_LEVEL / POOL_DEPTH} 0 {WATER_LEVEL}" rgba=".25 .6 .7 .09"/>"""


def model_xml(shore=0.15, looks=("", ""), world=None):
    """looks holds the materials and skins from anatomy.xml(), world the (materials, things, skins) of a habitat."""
    materials, skins = looks
    world_materials, things, *more_skins = world or ("", shore_xml(shore))
    tendons = motors = ""
    for side, muscle, points in both_sides():
        name = f"{muscle.name}_{side}"
        width = 0.0009 * muscle.force**0.5
        tendons += (f'<spatial name="{name}" width="{width}" rgba=".5 .12 .1 1">'
                    + "".join(f'<site site="{name}_{n}"/>' for n in range(len(points))) + "</spatial>")
        # Salamander.__init__ sets the real length range from the resting posture.
        motors += (f'<muscle name="{name}" tendon="{name}" force="{muscle.force}" ctrllimited="true" '
                   'ctrlrange="0 1" lengthrange=".01 .02" range=".75 1.25" lmin=".4" lmax="1.9" vmax="5" fpmax="1e-6"/>')
    return f"""
<mujoco>
  <option timestep="{DT}" density="{WATER}" viscosity="0.001" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="1920" offheight="1080"/><map znear="0.01" fogstart="30" fogend="212"/><quality shadowsize="4096"/><rgba fog=".76 .81 .80 1"/>
    <headlight ambient=".32 .32 .33" diffuse=".28 .28 .28" specular=".15 .15 .15"/>
  </visual>
  <statistic extent="0.4" center="0 0 0"/>
  <asset>
    <texture name="soil" type="2d" builtin="flat" mark="random" random="0.06" rgb1=".45 .39 .29" markrgb=".37 .31 .22" width="1024" height="1024"/>
    <material name="soil" texture="soil" texrepeat="6 6" texuniform="true"/>
    {materials}{world_materials}
    <texture type="skybox" builtin="gradient" rgb1=".52 .66 .76" rgb2=".80 .84 .82" width="512" height="512"/>
  </asset>
  <default>
    <default class="bone"><geom type="ellipsoid" fluidshape="ellipsoid" contype="3" conaffinity="0" friction=".3 .005 .0001" group="3"/></default>
    <default class="leg"><geom density="{WATER}" fluidshape="ellipsoid" contype="1" conaffinity="2" friction=".6 .005 .0001" group="3"/></default>
    <default class="organ"><geom mass="0" contype="0" conaffinity="0" group="3"/></default>
    <default class="inner"><geom density="{WATER}" fluidshape="ellipsoid" contype="0" conaffinity="0" group="3"/></default>
    <default class="look"><geom mass="0" contype="0" conaffinity="0"/></default>
    <default class="ground"><geom contype="0" conaffinity="1" friction=".3 .005 .0001"/></default>
  </default>
  <worldbody>
    <light pos="0 -.5 2" dir=".1 .25 -1" directional="true" diffuse=".75 .74 .68"/>
    {spine_xml()}
    {things}
  </worldbody>
  <deformable>{skins}{"".join(more_skins)}</deformable>
  <tendon>{tendons}</tendon>
  <actuator>{motors}</actuator>
</mujoco>"""
