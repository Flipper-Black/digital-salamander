"""Turns simple shapes into smooth surfaces that bend with the body. Lengths in mm.

Shapes are described by their distance to the surface and melt into each other like clay.
Coordinates are those of the resting animal: x forward (the snout is at 0, the tail at -200),
y to its left, z up.
"""
import struct

import numpy as np


def cone(a, b, ra, rb, blend=0.0, flat=(1, 1, 1)):
    """A rod with round ends of radius ra and rb. flat squeezes it along x, y or z."""
    a, b, flat = (np.asarray(v, float) for v in (a, b, flat))
    reach = max(ra, rb) * flat.max() + blend

    def distance(p):
        middle = (a + b) / 2
        q, start, end = (p - middle) / flat, (a - middle) / flat, (b - middle) / flat
        axis = end - start
        t = np.clip((q - start) @ axis / max(axis @ axis, 1e-9), 0, 1)
        return (np.linalg.norm(q - start - t[..., None] * axis, axis=-1) - ra - t * (rb - ra)) * flat.min()

    return np.minimum(a, b) - reach, np.maximum(a, b) + reach, distance, blend


def ball(center, radii, blend=0.0):
    center, radii = np.asarray(center, float), np.broadcast_to(np.asarray(radii, float), 3)

    def distance(p):
        q = p - center
        k0 = np.linalg.norm(q / radii, axis=-1)
        return k0 * (k0 - 1) / np.maximum(np.linalg.norm(q / radii**2, axis=-1), 1e-6)

    return center - radii - blend, center + radii + blend, distance, blend


def slab(center, half, blend=0.0, edge=0.3):
    """A plate with rounded edges."""
    center, half = np.asarray(center, float), np.asarray(half, float)

    def distance(p):
        q = np.abs(p - center) - half + edge
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0) - edge

    return center - half - blend, center + half + blend, distance, blend


def rod(points, radii, blend=0.3, flat=(1, 1, 1)):
    """Several cones in a row."""
    radii = np.broadcast_to(radii, len(points))
    return [cone(points[i], points[i + 1], radii[i], radii[i + 1], blend, flat) for i in range(len(points) - 1)]


def melt(a, b, blend):
    """Smooth minimum of two distances."""
    if blend <= 0:
        return np.minimum(a, b)
    h = np.maximum(blend - np.abs(a - b), 0) / blend
    return np.minimum(a, b) - h * h * blend / 4


def sculpt(add, cut=(), cell=0.3):
    """Surface around all shapes in add, minus those in cut: (vertices, triangles)."""
    low = np.min([part[0] for part in add], axis=0) - 2 * cell
    high = np.max([part[1] for part in add], axis=0) + 2 * cell
    size = np.ceil((high - low) / cell).astype(int) + 1
    field = np.full(size, 1e3, np.float32)

    def stamp(part, combine):
        first = np.clip(np.floor((part[0] - low) / cell).astype(int) - 2, 0, size)
        last = np.clip(np.ceil((part[1] - low) / cell).astype(int) + 3, 0, size)
        if (last <= first).any():
            return
        box = tuple(slice(f, l) for f, l in zip(first, last))
        grid = np.stack(np.meshgrid(*[low[k] + cell * np.arange(first[k], last[k]) for k in range(3)],
                                    indexing="ij"), axis=-1)
        field[box] = combine(field[box], part[2](grid).astype(np.float32), part[3])

    for part in add:
        stamp(part, melt)
    for part in cut:
        stamp(part, lambda old, new, blend: -melt(-old, new, blend))
    vertices, faces = surface(field)
    return low + cell * vertices, faces


def surface(field):
    """Naive surface nets: one vertex in every grid cell that the surface crosses."""
    inside = field < 0
    count = np.zeros(np.array(field.shape) - 1, np.int8)
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for i, j, k in corners:
        count += inside[i:i + count.shape[0], j:j + count.shape[1], k:k + count.shape[2]]
    cells = np.argwhere((count > 0) & (count < 8))
    number = np.full(count.shape, -1, np.int64)
    number[tuple(cells.T)] = np.arange(len(cells))
    value = {c: field[tuple((cells + c).T)] for c in corners}
    total, crossings = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in corners:
        for axis in range(3):
            if a[axis]:
                continue
            b = tuple(1 if n == axis else v for n, v in enumerate(a))
            crossed = (value[a] < 0) != (value[b] < 0)
            t = value[a][crossed] / (value[a][crossed] - value[b][crossed])
            point = np.tile(np.array(a, float), (len(t), 1))
            point[:, axis] = t
            total[crossed] += point
            crossings[crossed] += 1
    vertices = cells + total / crossings[:, None]
    faces = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        here = np.moveaxis(inside, axis, 0)
        where = np.argwhere(np.moveaxis(here[:-1] != here[1:], 0, axis))
        where = where[(where[:, u] > 0) & (where[:, v] > 0)
                      & (where[:, u] < count.shape[u]) & (where[:, v] < count.shape[v])]
        solid = inside[tuple(where.T)]
        step_u, step_v = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[v]
        quad = np.stack([number[tuple((where - o).T)] for o in (0 * step_u, step_u, step_u + step_v, step_v)], axis=1)
        quad[~solid] = quad[~solid][:, ::-1]
        faces += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    return vertices, np.concatenate(faces)


def curve(points, step=1.0):
    """Smooth line through the points: (positions, place along the list of points)."""
    p = np.asarray(points, float)
    padded = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out, place = [], []
    for i in range(len(p) - 1):
        a, b, c, d = padded[i:i + 4]
        n = max(int(np.ceil(np.linalg.norm(c - b) / step)), 1)
        t = np.arange(n)[:, None] / n
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
        place.append(i + t[:, 0])
    return np.vstack([*out, p[-1:]]), np.append(np.concatenate(place), len(p) - 1.0)


def tube(center, wide, thick=None, across=None, sides=8):
    """Skin around a line. wide and thick are half axes for every point, across is where wide points to.

    Returns vertices, triangles and texture coordinates (along the line, around it).
    """
    center = np.asarray(center, float)
    n = len(center)
    wide = np.broadcast_to(np.asarray(wide, float), n)
    thick = wide if thick is None else np.broadcast_to(np.asarray(thick, float), n)
    along = np.gradient(center, axis=0)
    along /= np.linalg.norm(along, axis=1)[:, None] + 1e-12
    if across is None:
        across = np.eye(3)[np.argmin(np.abs(along).sum(axis=0))]
    first = np.broadcast_to(np.asarray(across, float), (n, 3))
    first = first - (first * along).sum(axis=1)[:, None] * along
    first /= np.linalg.norm(first, axis=1)[:, None] + 1e-12
    second = np.cross(along, first)
    angle = np.linspace(0, 2 * np.pi, sides + 1)
    ring = (np.cos(angle)[None, :, None] * (wide[:, None] * first)[:, None]
            + np.sin(angle)[None, :, None] * (thick[:, None] * second)[:, None])
    vertices = np.concatenate([(center[:, None] + ring).reshape(-1, 3), center[[0, -1]]])
    length = np.linspace(0, 1, n)
    uv = np.stack(np.broadcast_arrays(length[:, None], angle / (2 * np.pi)), axis=-1).reshape(-1, 2)
    uv = np.concatenate([uv, [[0, 0.5], [1, 0.5]]])
    a = (np.arange(n - 1)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    b = a + sides + 1
    start, end, last = n * (sides + 1), n * (sides + 1) + 1, (n - 1) * (sides + 1)
    k = np.arange(sides)
    faces = np.concatenate([np.stack([a, a + 1, b], 1), np.stack([a + 1, b + 1, b], 1),
                            np.stack([k + 1, k, np.full(sides, start)], 1),
                            np.stack([last + k, last + k + 1, np.full(sides, end)], 1)])
    return vertices, faces, uv


def noise(points, size, seed=0):
    """Smooth random values between -1 and 1 that change over the given size."""
    table = np.random.default_rng(seed).uniform(-1, 1, 4096)
    q = points / size
    cell = np.floor(q).astype(np.int64)
    f = q - cell
    f = f * f * (3 - 2 * f)
    value = 0
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                c = cell + (i, j, k)
                weight = np.prod(np.where((i, j, k), f, 1 - f), axis=1)
                value = value + weight * table[(c @ np.array([73856093, 19349663, 83492791])) % 4096]
    return value


def grains(points, size, seed=0):
    """Distance to the nearest of many scattered points, in units of size. Used for warts."""
    table = np.random.default_rng(seed).uniform(0, 1, (4096, 3))
    q = points / size
    cell = np.floor(q).astype(np.int64)
    nearest = np.full(len(q), 9.0)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                c = cell + (i, j, k)
                seedling = c + table[(c @ np.array([73856093, 19349663, 83492791])) % 4096]
                nearest = np.minimum(nearest, np.linalg.norm(q - seedling, axis=1))
    return nearest


def normals(vertices, faces):
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    out = np.stack([sum(np.bincount(faces[:, k], face[:, n], len(vertices)) for k in range(3)) for n in range(3)], 1)
    return out / (np.linalg.norm(out, axis=1)[:, None] + 1e-12)


def skn(vertices, faces, uv, weights, bodies, origins):
    """MuJoCo's binary skin format, in metres. weights has one column for every body."""
    used = [k for k in range(len(bodies)) if (weights[:, k] > 0).any()]
    data = struct.pack("<4i", len(vertices), len(vertices), len(faces), len(used))
    data += np.float32(vertices / 1000).tobytes() + np.float32(uv).tobytes() + np.int32(faces).tobytes()
    for k in used:
        ids = np.flatnonzero(weights[:, k])
        data += bodies[k].encode().ljust(40, b"\0") + np.float32([*(origins[k] / 1000), 1, 0, 0, 0]).tobytes()
        data += struct.pack("<i", len(ids)) + np.int32(ids).tobytes() + np.float32(weights[ids, k]).tobytes()
    return data
