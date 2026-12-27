"""Geometry generation: every object is a set of curved sheets.

A sheet stack is an array P[n, nu, nv, 3]: n sheets, each a grid of
3D points. Axis u is the direction text runs, axis v stacks rows.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Part:
    """One kind of component (petals, stem, wings...)."""

    name: str
    material: int          # row of the episode palette
    glyph: float = 0.034   # character height in world units
    density: float = 1.0   # >1 packs characters tighter
    lift: float = 1.0      # brightness multiplier
    gloss: float = 0.0     # brushed-metal reflection
    relief: float = 0.0    # lit cloth behind large characters
    single: bool = False   # one character per sheet (petals, stars)
    thin: bool = False     # hair-thin tubes: keep at least two rows
    even: bool = False     # evenly spaced rows, none ever skipped
    ramp: float = 0.0      # 1: light picks each character, . to @
    chars: str = ""        # fixed vocabulary instead of code


def lerp(a, b, k):
    return a + (b - a) * k


def smooth(a, b, x):
    k = np.clip((x - a) / (b - a), 0.0, 1.0)
    return k * k * (3 - 2 * k)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def rotate(p, axis, angle):
    """Rotate points around a principal axis ('x', 'y' or 'z')."""
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    if axis == "x":
        return np.stack([x, c * y - s * z, s * y + c * z], -1)
    if axis == "y":
        return np.stack([c * x + s * z, y, -s * x + c * z], -1)
    return np.stack([c * x - s * y, s * x + c * y, z], -1)


def tube(path, radius, sides=18):
    """Sweep a circle along path[nu, 3]; text runs along the tube."""
    tangent = unit(np.gradient(path, axis=0))
    helper = np.where(np.abs(tangent[:, :1]) > 0.9,
                      [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]])
    side = unit(np.cross(tangent, helper))
    other = np.cross(tangent, side)
    a = np.linspace(0, 2 * np.pi, sides)[None, :, None]
    radius = np.broadcast_to(radius, len(path))[:, None, None]
    ring = np.cos(a) * side[:, None] + np.sin(a) * other[:, None]
    return path[:, None] + radius * ring


def tubes(paths, radius, sides, helper):
    """Sweep a whole stack of paths[n, nu, 3] at once.

    radius is [n, nu] or, for bark relief, [n, nu, sides]; helper[n, 3]
    is any fixed direction across each path, so tubes never twist.
    """
    tangent = unit(np.gradient(paths, axis=1))
    side = unit(np.cross(tangent, helper[:, None]))
    other = np.cross(tangent, side)
    a = np.linspace(0, 2 * np.pi, sides)[:, None]
    ring = np.cos(a) * side[:, :, None] + np.sin(a) * other[:, :, None]
    radius = radius if radius.ndim == 3 else radius[:, :, None]
    return paths[:, :, None] + radius[..., None] * ring


def ellipsoid(center, radii, nu=40, nv=24):
    """Closed ellipsoid; rows of text are its parallels."""
    a = np.linspace(-np.pi, np.pi, nu)[:, None]
    b = np.linspace(-np.pi / 2, np.pi / 2, nv)[None, :]
    p = np.stack([np.cos(b) * np.sin(a),
                  np.sin(b) * np.ones_like(a),
                  np.cos(b) * np.cos(a)], -1)
    return np.asarray(center) + p * np.asarray(radii)


def rounded_box(center, half, power=5.0, nu=64, nv=36):
    """Box with soft corners; rows of text are its parallels."""
    half = np.asarray(half, float)
    ball = ellipsoid([0, 0, 0], half, nu, nv)
    size = (np.abs(ball / half) ** power).sum(-1, keepdims=True)
    return np.asarray(center) + ball * size ** (-1 / power)


def frames(P):
    """Unit tangent and normal at every grid point of a stack."""
    du = np.gradient(P, axis=1)
    dv = np.gradient(P, axis=2)
    return unit(du), unit(np.cross(du, dv))


def curvature(P):
    """How fast the normal turns per unit of length, per vertex."""
    _, N = frames(P)
    bend = 0.0
    for axis in (1, 2):
        dn = np.linalg.norm(np.gradient(N, axis=axis), axis=-1)
        dp = np.linalg.norm(np.gradient(P, axis=axis), axis=-1)
        bend = bend + dn / np.maximum(dp, 1e-3)
    return bend


def triangles(n, nu, nv):
    """Index buffer for a stack of n grids."""
    i = np.arange(n * nu * nv, dtype="i4").reshape(n, nu, nv)
    a, b = i[:, :-1, :-1], i[:, 1:, :-1]
    c, d = i[:, 1:, 1:], i[:, :-1, 1:]
    return np.stack([a, b, c, a, c, d], -1).reshape(-1, 3)
