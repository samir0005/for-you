"""FORM//FLUX 01: a rose, typed petal by petal."""
import numpy as np

from engine import particles, renderer, sampling
from engine.episode import Episode
from engine.geometry import Part, lerp, smooth, tube, unit
from engine.lighting import Lights
from engine.timeline import Cue

PETALS = 42
GOLDEN = np.pi * (3 - np.sqrt(5))


def grow_petals(bloom, t):
    """Petals on a golden-angle spiral, from bud to bloom."""
    k = np.linspace(0, 1, PETALS)[:, None, None]
    s = np.linspace(-1, 1, 44)[None, :, None]
    v = np.linspace(0, 1, 36)[None, None, :]
    # every petal leans out from the bud, outer ones first
    opening = smooth(0.0, 0.55, bloom - 0.45 * (1 - k))
    lean = lerp(0.02, 0.98, k ** 1.5) * lerp(0.20, 1.0, opening)
    cup = 1.45 * np.exp(-v * lerp(15.0, 4.6, k ** 0.8))
    lip = smooth(0.55, 1.0, v) * lerp(0.10, 1.75, k) * opening
    lip = lip * (0.55 + 0.75 * s ** 2)
    shut = 0.62 * smooth(0.25, 1.0, v) * k ** 0.5 * (1 - opening)
    angle = lean + (1 - lean / 1.6) * cup + lip - shut
    # walk up the petal: integrate its profile
    length = lerp(0.98, 1.06, k) * (1 - 0.34 * np.abs(s) ** 2.8)
    step = length / v.size
    radius = np.cumsum(np.sin(angle) * step, axis=2)
    height = np.cumsum(np.cos(angle) * step, axis=2)
    # wrap it around the heart, one edge under its neighbour
    spread = lerp(1.75, 0.80, k ** 0.7)
    turn = np.arange(PETALS)[:, None, None] * GOLDEN
    azimuth = turn + s * spread
    ruffle = np.sin(5 * s + 9 * k + 0.9 * t) * v ** 3 * k
    radius = radius * (1 + 0.07 * s) + 0.022 * ruffle
    radius = radius + 0.20 * k * smooth(0, 0.3, v) * (1 - opening)
    height = height + 0.030 * ruffle - 0.10 * k
    return np.stack([radius * np.sin(azimuth),
                     height,
                     radius * np.cos(azimuth)], -1)


def grow_stem(t):
    """A bent tube: lines of code climbing towards the flower."""
    y = np.linspace(-1.95, 0.03, 90)
    bend = 0.16 * np.sin(1.1 * y) + 0.012 * np.sin(0.8 * t) * y
    path = np.stack([bend, y, 0.05 * np.cos(1.4 * y) - 0.05], -1)
    radius = 0.040 + 0.055 * smooth(-0.22, 0.03, y)
    return tube(path, radius)[None]


def grow_leaves(t):
    """Serrated blades: (height, heading, length, lift) each."""
    blades = np.array([[-0.78, 1.30, 0.80, 0.50],
                       [-1.10, -1.25, 0.88, 0.46],
                       [-1.45, 0.70, 0.62, 0.62]])
    y0, heading, size, lift = blades.T[:, :, None, None]
    u = np.linspace(0, 1, 70)[None, :, None]
    s = np.linspace(-1, 1, 25)[None, None, :]
    width = 0.27 * np.sin(np.pi * u ** 0.75) ** 0.85
    width = width * (1 + 0.10 * np.abs((u * 11) % 1 - 0.5))
    out = u + 0.05 * np.abs(s) * (1 - u)
    up = lift * np.sin(1.9 * u) - 0.62 * u ** 2.6
    up = up + 0.30 * width * np.abs(s)
    up = up + 0.02 * np.sin(1.3 * t + 4 * u)
    sin, cos, side = np.sin(heading), np.cos(heading), s * width
    x = size * (out * sin + side * cos) + 0.16 * np.sin(1.1 * y0)
    z = size * (out * cos - side * sin)
    return np.stack([x, y0 + size * up, z], -1)


def grow_sepals(bloom):
    """Five small green blades holding the flower."""
    a = np.arange(5)[:, None, None] * 2 * np.pi / 5 + 0.3
    u = np.linspace(0, 1, 30)[None, :, None]
    s = np.linspace(-1, 1, 11)[None, None, :]
    width = 0.15 * np.sin(np.pi * (0.16 + 0.84 * u)) ** 0.9
    r = 0.06 + 0.50 * u * lerp(0.75, 1.0, bloom)
    y = -0.08 - 0.10 * np.sin(np.pi * u) - 0.22 * u ** 2 * bloom
    x = r * np.sin(a) + s * width * np.cos(a)
    z = r * np.cos(a) - s * width * np.sin(a)
    return np.stack([x, y + 0 * x, z], -1)


class Rose(Episode):
    title = "rose"
    parts = [Part("petals", "petal", glyph=0.031),
             Part("stem", "leaf", glyph=0.030, lift=1.5),
             Part("leaves", "leaf", glyph=0.031),
             Part("sepals", "leaf", glyph=0.027)]
    palette = {"petal": ((0.30, 0.00, 0.09), (1.00, 0.02, 0.33),
                         (1.00, 0.47, 0.75)),
               "leaf": ((0.00, 0.10, 0.07), (0.02, 0.30, 0.17),
                        (0.16, 0.56, 0.36))}
    lights = Lights(key=(-0.50, 0.95, 0.70), ambient=0.42)
    light_target = (0.0, -0.3, 0.0)

    def cues(self):
        return [Cue(0.0, grow_stem, "growing stem"),
                Cue(1.3, grow_leaves, "growing leaves"),
                Cue(2.8, grow_petals, "forming petals"),
                Cue(6.0, sampling.lay_text, "typesetting surface"),
                Cue(8.0, Rose.pose, "blooming"),
                Cue(10.0, particles.drift, "releasing glyphs"),
                Cue(12.2, renderer.Studio.render_frame, "rendering")]

    def pose(self, t):
        """The whole flower at time t."""
        bloom = 0.16 + 0.84 * smooth(5.6, 11.4, t)
        breath = 0.012 * np.sin(1.6 * t)
        sway = 0.030 * np.sin(0.9 * t)
        parts = {
            "petals": grow_petals(bloom + breath, t),
            "stem": grow_stem(t),
            "leaves": grow_leaves(t),
            "sepals": grow_sepals(bloom),
        }
        for name, points in parts.items():
            lever = smooth(-2.4, 0.6, points[..., 1])
            points[..., 0] += sway * lever
        return parts

    def births(self):
        k = np.linspace(0, 1, PETALS)[:, None, None]
        s = np.linspace(-1, 1, 44)[None, :, None]
        v = np.linspace(0, 1, 36)[None, None, :]
        u = np.linspace(0, 1, 90)[None, :, None]
        w = np.linspace(0, 1, 70)[None, :, None]
        q = np.linspace(0, 1, 30)[None, :, None]
        return {
            "petals": 1.9 + 3.3 * k ** 0.9 + 0.9 * v + 0.15 * np.abs(s),
            "stem": -1.1 + 1.7 * u + np.zeros((1, 90, 18)),
            "leaves": np.array([1.2, 0.9, 0.6])[:, None, None]
            + 1.2 * w + np.zeros((3, 70, 25)),
            "sepals": 1.7 + 0.8 * q + np.zeros((5, 30, 11))}

    def tones(self):
        k = np.linspace(0, 1, PETALS)[:, None, None]
        s = np.linspace(-1, 1, 44)[None, :, None]
        v = np.linspace(0, 1, 36)[None, None, :]
        rim = smooth(0.80, 1.0, v) + 0.5 * smooth(0.75, 1.0, np.abs(s))
        edge = np.abs(np.linspace(-1, 1, 25))[None, None, :]
        vein = smooth(0.12, 0.0, edge) + 0.5 * smooth(0.8, 1.0, edge)
        return {
            "petals": np.clip(0.06 + 0.62 * k * v + 0.55 * rim, 0, 1),
            "stem": np.full((1, 90, 18), 0.25),
            "leaves": np.clip(0.15 + vein, 0, 1)
            + np.zeros((3, 70, 25)),
            "sepals": np.full((5, 30, 11), 0.35)}

    def camera(self, t):
        turn = -0.55 + 1.05 * smooth(-3, 16, t) + 0.10 * np.sin(0.4 * t)
        rise = lerp(0.12, 0.50, smooth(3.0, 11.0, t))
        dist = lerp(8.6, 9.4, smooth(0.5, 4.5, t))
        dist = lerp(dist, 9.5, smooth(6.0, 12.5, t))
        aim = lerp(-0.70, -0.22, smooth(0.6, 3.2, t))
        aim = lerp(aim, -0.36, smooth(6.0, 12.0, t))
        aim = np.array([0.0, aim, 0.0])
        way = unit(np.array([np.sin(turn), np.tan(rise), np.cos(turn)]))
        return aim + way * dist, aim, 0.0
