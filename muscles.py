"""The muscles: where each one starts, where it ends, how strong it is and what it does.

Attachments and functions follow Francis, The Anatomy of the Salamander (1934), simplified to
straight lines. Layers that lie on each other and heads of one muscle are merged. Peak forces are
chosen here; their order of magnitude comes from the joint torques in Harischandra et al. (2010).

uv run muscles.py    print the table
"""
from dataclasses import dataclass

from outline import LINK, LINKS, outline


@dataclass
class Muscle:
    name: str
    latin: str
    action: str
    region: str  # which blood supply feeds it
    start: tuple  # (body, x, y, z) in mm in the frame of that body, for the left side
    end: tuple
    force: float  # N
    around: tuple = None  # a point the muscle wraps around, so that it never slips behind the joint


def axial():
    """Muscles of one side that cross spine joint i, from the middle of one link to the next."""
    for i in range(1, LINKS):
        def at(link, across, up):
            width, height = outline((link + 0.5) * LINK * 1000)
            return (f"link{link}", -LINK * 500, across * width, up * height)

        def beside(across, up):
            """Muscles lie along the spine, so they pass each joint at its side."""
            width, height = outline(i * LINK * 1000)
            return (f"link{i}", 0, across * width, up * height)

        region = "trunk" if i <= 4 else "tail"
        if i == 1:
            yield Muscle("neck_dorsal", "M. intertransversarius capitis superior",
                         "lifts the head and turns it to its side", region, at(0, .5, .5), at(1, .5, .5), 1.0, beside(.5, .5))
            yield Muscle("neck_ventral", "M. intertransversarius capitis inferior",
                         "lowers the head and turns it to its side", region, at(0, .5, -.5), at(1, .5, -.5), 1.0, beside(.5, -.5))
            continue
        fade = 1 if i <= 4 else 1 - 0.15 * (i - 4)  # the tail gets weaker towards its tip
        side = 0.55 if i <= 4 else 0.85  # muscle fills the thin tail out to the skin
        yield Muscle(f"dorsalis_{i}", "M. dorsalis trunci" if i <= 4 else "dorsal caudal muscle",
                     "bends the spine to its side", region, at(i - 1, side, .5), at(i, side, .5), 1.5 * fade, beside(side, .5))
        if i <= 4:
            yield Muscle(f"external_oblique_{i}", "M. obliquus externus",
                         "bends the trunk to its side, twists it, presses on the belly", region,
                         at(i - 1, .85, .3), at(i, .8, -.55), 2.0, beside(.85, -.1))
            yield Muscle(f"internal_oblique_{i}", "M. obliquus internus",
                         "bends the trunk to its side, twists it the other way", region,
                         at(i - 1, .8, -.55), at(i, .85, .3), 2.0, beside(.85, -.1))
            yield Muscle(f"rectus_{i}", "M. rectus abdominis", "curls the trunk downwards", region,
                         at(i - 1, .3, -.85), at(i, .3, -.85), 0.8, beside(.3, -.85))
        else:
            yield Muscle(f"ventral_caudal_{i}", "ventral caudal muscle", "bends the tail to its side",
                         region, at(i - 1, side, -.5), at(i, side, -.5), 1.5 * fade, beside(side, -.5))


# The shoulder sits at (-12, 8, -2) in link1 and the hip at (-8, 8, -2) in link4.
# Jaw joint at (-17, 0, -1.5) and tongue skeleton at (-14, 0, -4) in link0.
HEAD = [
    ("levator_mandibulae", "M. levator mandibulae", "closes the mouth",
     ("link0", -15.5, 5, 2.6), ("jaw", 3.5, 9, -.2), 1.0),
    ("depressor_mandibulae", "M. depressor mandibulae", "opens the mouth",
     ("link0", -20.5, 6, 2.5), ("jaw", -2.2, 9.6, -.6), 0.8),
    ("intermandibularis", "M. intermandibularis", "raises the floor of the mouth and pushes air into the lungs",
     ("jaw", 6, 8, -1), ("hyoid", 1, 1, -.6), 0.3),
    ("genio_hyoideus", "M. genio-hyoideus", "pulls the tongue skeleton forward",
     ("jaw", 13, 1.5, -1.3), ("hyoid", -3, 1, -.6), 0.4),
    ("rectus_cervicis", "M. rectus cervicis", "lowers the floor of the mouth and draws air in",
     ("link1", -14, 1.2, -6.3), ("hyoid", -2, 1.2, -.4), 0.5),
]
FORELIMB = [
    ("procoraco_humeralis", "M. procoraco-humeralis", "swings the arm forward",
     ("link1", -4, 5, -3), ("front_left", 1.2, 4.5, -.8), 1.0),
    ("dorsalis_scapulae", "M. dorsalis scapulae", "raises the arm",
     ("link1", -12, 4, 6), ("front_left", .8, 5, .8), 1.5),
    ("latissimus_dorsi", "M. dorso-humeralis (latissimus dorsi)", "pulls the arm back and up, turns the hand forward",
     ("link1", -21, 4, 6), ("front_left", 1.2, 5, .9), 1.0),  # crosses over the joint to the front edge
    ("subcoracoscapularis", "M. subcoracoscapularis", "pulls the arm back",
     ("link1", -8, 4, -4), ("front_left", -1.2, 3.5, .8), 1.0),
    ("pectoralis", "M. pectoralis, front part", "pulls the arm down and back, pushing the body forward",
     ("link1", -20, 1, -7), ("front_left", -.5, 4.5, -1.5), 4.5),
    ("pectoralis_abdominalis", "M. pectoralis, rear part", "pulls the arm back and turns the hand back",
     ("link2", -8, 2, -7.5), ("front_left", -.3, 4.5, -1.6), 1.5),
    ("supracoracoideus", "M. supracoracoideus", "pulls the arm down",
     ("link1", -12, 1, -7), ("front_left", -.5, 4.5, -1.5), 4.0),
    ("coraco_brachialis", "M. coraco-brachialis", "pulls the arm back and in",
     ("link1", -17, 3, -5), ("front_left", -1, 8, 0), 0.8),
    ("coraco_radialis", "M. coraco-radialis proprius", "pulls the arm to the body and bends the elbow",
     ("link1", -14, 2.5, -6), ("front_left_lower", .3, .2, -2.6), 1.0),
    ("anconaeus", "M. anconaeus", "stretches the elbow",
     ("front_left", 0, 3, 2), ("front_left_lower", 0, .5, 2.5), 4.0),
    ("humero_antibrachialis", "M. humero-antibrachialis", "bends the elbow",
     ("front_left", 0, 4, -1.5), ("front_left_lower", 0, 1, -3.5), 3.0),
    ("finger_flexor", "M. flexor primordialis communis", "presses hand and fingers down",
     ("front_left", 0, 12, -2), ("front_left_foot", 0, -2.2, -.3), 1.5),
    ("finger_extensor", "M. extensor digitorum communis (arm)", "raises hand and fingers",
     ("front_left", 0, 13.5, 2.4), ("front_left_foot", 0, 2.2, .9), 0.8),
]
HINDLIMB = [
    ("pifi", "M. pubo-ischio-femoralis internus", "swings the thigh forward",
     ("link4", 0, 4, -1), ("hind_left", .5, 5, 0), 1.2),
    ("caudofemoralis", "M. caudali-femoralis", "pulls the thigh back, or bends the tail",
     ("link5", -8, 1.5, -1), ("hind_left", -.5, 4.5, -1), 1.2),
    ("iliofemoralis", "M. ilio-femoralis", "pulls the thigh back and up",
     ("link4", -14, 4, 4), ("hind_left", -.5, 7, .5), 0.8),
    ("ischio_femoralis", "M. ischio-femoralis", "pulls the thigh down and back",
     ("link4", -14, 3, -5), ("hind_left", -1.3, 3, 0), 0.8),
    ("pife", "M. pubo-ischio-femoralis externus", "pulls the thigh down",
     ("link4", -8, 1, -7), ("hind_left", 0, 6, -1.5), 5.0),
    ("iliotibialis", "M. extensor iliotibialis", "stretches the knee and raises the leg",
     ("link4", -7, 4, 5), ("hind_left_lower", 0, .5, 2.5), 3.0),
    ("iliofibularis", "M. ilio-fibularis", "bends the knee",
     ("link4", -11, 4, 4), ("hind_left_lower", -1, 1, -3.5), 0.6),
    ("pubo_ischio_tibialis", "M. pubo-ischio-tibialis", "bends the knee and presses the foot down",
     ("link4", -9, 1, -7), ("hind_left_lower", 0, 1, -4), 4.0),
    ("ischio_flexorius", "M. ischio-flexorius", "bends the knee and pulls the leg back",
     ("link4", -15, 2, -6), ("hind_left_lower", -1, 2, -6), 1.2),
    ("toe_flexor", "M. flexor primordialis communis (leg)", "presses foot and toes down",
     ("hind_left", 0, 12, -2), ("hind_left_foot", 0, -2.2, -.3), 1.5),
    ("toe_extensor", "M. extensor digitorum communis", "raises foot and toes",
     ("hind_left", 0, 13.5, 2.4), ("hind_left_foot", 0, 2.2, .9), 0.8),
]

AROUND = {
    "procoraco_humeralis": ("link1", -6, 11, -2), "pifi": ("link4", -2, 11, -1.5),
    # Muscles of the chest and the pelvic floor curve under the joint.
    "subcoracoscapularis": ("link1", -17, 6.5, -3.5), "coraco_radialis": ("link1", -13, 8.5, -6),
    "pectoralis": ("link1", -14, 8.5, -6.5), "supracoracoideus": ("link1", -12, 8.5, -6.5),
    "pife": ("link4", -8, 8.5, -6.5), "pubo_ischio_tibialis": ("link4", -9, 8.5, -6.5),
}

LEFT = [*axial()] + [
    Muscle(name, latin, action, region, start, end, force, AROUND.get(name))
    for region, table in (("trunk", HEAD), ("forelimbs", FORELIMB), ("hindlimbs", HINDLIMB))
    for name, latin, action, start, end, force in table
]


def both_sides():
    """(side, muscle, points from start to end), mirrored for the right side."""
    for side, sign in (("left", 1), ("right", -1)):
        for muscle in LEFT:
            points = [p for p in (muscle.start, muscle.around, muscle.end) if p]
            yield side, muscle, [(part.replace("left", side), x, sign * y, z) for part, x, y, z in points]


if __name__ == "__main__":
    print("| Muscle | What it does | Supplied by | Pairs | Peak force (N) |\n|---|---|---|---|---|")
    groups = {}
    for m in LEFT:
        groups.setdefault((m.latin, m.action, m.region), []).append(m.force)
    for (latin, action, region), forces in groups.items():
        low, high = min(forces), max(forces)
        print(f"| {latin} | {action} | {region} | {len(forces)} | {low:.1f}{f'–{high:.1f}' if high > low else ''} |")
