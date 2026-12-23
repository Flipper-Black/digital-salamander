"""Measurements of the body that several files need."""
import numpy as np

from spinal_cord import SEGMENTS

LENGTH = 0.2  # m
LINKS = SEGMENTS + 1
LINK = LENGTH / LINKS

# Distance from the snout, half width, half height (mm). The tail is a tall thin paddle.
OUTLINE = np.array([
    (0, 1, 1), (2, 6, 3.2), (8, 10.5, 5), (17, 12, 6), (25, 9.5, 6.5), (45, 11, 8), (70, 12, 8.5),
    (92, 10, 8), (105, 6.5, 8), (125, 4, 9.5), (160, 2.5, 9.5), (185, 1.5, 6.5), (200, 0.3, 1),
])


def outline(s_mm):
    return np.interp(s_mm, OUTLINE[:, 0], OUTLINE[:, 1]), np.interp(s_mm, OUTLINE[:, 0], OUTLINE[:, 2])
