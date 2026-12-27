"""Movement states of a character: typed, flying, placed, adrift."""
import numpy as np

from .geometry import lerp, smooth

FLIGHT = 0.95   # seconds from below the picture to the surface


def curl(p, t):
    """Cheap divergence-free wind used for loose characters."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return np.stack([np.sin(1.7 * y + t) + np.cos(2.3 * z - t),
                     np.sin(1.9 * z + t) + np.cos(1.5 * x + t),
                     np.sin(2.1 * x - t) + np.cos(1.8 * y + t)], -1)


def assemble(t, home, birth, source, seed):
    """Fly each character from where it is typed to its 3D home."""
    k = np.clip((t - birth) / FLIGHT, 0, 1)[:, None]
    ease = 1 - (1 - k) ** 3
    arc = np.sin(np.pi * k) * (0.02 + 0.14 * seed[:, None])
    # one in five crosses the screen, the rest condense nearby
    near = home + 0.13 * curl(home * 1.3 + seed[:, None] * 9, t)
    start = np.where(seed[:, None] < 0.2, source, near)
    path = start + (home - start) * ease
    path = path + arc * curl(home * 1.3 + seed[:, None] * 2, t)
    glow = np.where(seed < 0.2, 0.40, 0.03)
    alpha = smooth(0.0, 0.3, k[:, 0]) * lerp(glow, 1.0, k[:, 0] ** 7)
    return path, alpha, k[:, 0]


def drift(age, home, normal, seed, t):
    """Detach characters: they peel off, rise and dissolve."""
    a = np.maximum(age, 0)[:, None]
    push = normal * (0.25 * a + 0.05 * a ** 2)
    rise = np.array([0.0, 0.16, 0.0]) * a ** 1.5
    wind = 0.10 * a * curl(home * 1.6 + seed[:, None] * 3, 0.6 * t)
    alpha = smooth(3.4, 1.2, age)
    return home + push + rise + wind, np.where(age > 0, alpha, 1.0)
