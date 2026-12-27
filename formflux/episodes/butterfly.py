"""FORM//FLUX 02: a swallowtail that flies on its own source."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from engine import particles, renderer
from engine.episode import Episode
from engine.geometry import (Part, ellipsoid, lerp, rotate, smooth,
                             tube, unit)
from engine.lighting import Lights
from engine.timeline import Cue

# wing outlines: angle from the body (degrees), reach
FORE = np.array([[-14, .84], [2, .98], [18, 1.10], [32, 1.30],
                 [43, 1.58], [49, 1.62], [56, 1.44], [66, 1.12]])
HIND = np.array([[-88, .60], [-76, .92], [-68, 1.22], [-63, 1.44],
                 [-58, 1.20], [-46, 1.00], [-28, 1.02], [-8, .98],
                 [10, .84]])
NU, NV = 96, 40


def wing_shape(outline):
    """Flat wing: arcs of text fanning out from the shoulder."""
    degrees, reach = outline.T
    curve = PchipInterpolator(np.radians(degrees), reach)
    a = np.linspace(*np.radians(degrees[[0, -1]]), NU)[:, None]
    v = np.linspace(0.10, 1.0, NV)[None, :]
    scallop = 0.018 * np.abs(np.sin(9 * a)) * v ** 6
    r = curve(a) * v - scallop
    return np.stack([r * np.cos(a), r * np.sin(a), 0 * r], -1)


def flap(wing, beat, lag, t, power):
    """Hinge a wing on the body; its tip follows the root late."""
    x, y = wing[..., 0], wing[..., 1]
    phase = 2 * np.pi * beat * t
    delay = lag * x + 0.10 * np.abs(y)
    stroke = np.sin(phase - delay)
    angle = 0.30 + power * (0.62 * stroke + 0.10)
    bow = 0.10 * x ** 2 * power * np.cos(phase - delay)
    right = np.stack([x * np.cos(angle) + 0.05, y,
                      x * np.sin(angle) - bow], -1)
    left = right[::-1] * [-1, 1, 1]
    return np.stack([left, right])


def make_body():
    """Abdomen, thorax and head, each a closed ellipsoid."""
    return np.stack([
        ellipsoid([0, -0.42, 0.00], [0.066, 0.46, 0.066]),
        ellipsoid([0, 0.10, 0.02], [0.098, 0.23, 0.095]),
        ellipsoid([0, 0.38, 0.03], [0.074, 0.080, 0.074])])


def make_antennae(t):
    """Two thin curved tubes ending in a club."""
    u = np.linspace(0, 1, 50)
    wave = 0.03 * np.sin(2.1 * t + 3 * u) * u
    path = np.stack([0.03 + 0.42 * u ** 1.4 + wave,
                     0.43 + 0.66 * u - 0.10 * u ** 2,
                     0.05 + 0.20 * u], -1)
    thick = 0.011 + 0.020 * smooth(0.86, 0.95, u)
    return np.stack([tube(path * [-1, 1, 1], thick, 8),
                     tube(path, thick, 8)])


def wing_pattern(cells, spots, seed):
    """Cyan field, pale veins, black margin with bright spots."""
    a = np.linspace(0, 1, NU)[:, None]
    v = np.linspace(0, 1, NV)[None, :]
    wobble = 0.10 * np.sin(4 * v + seed)
    vein = np.abs((a * cells + wobble) % 1 - 0.5)
    tone = 0.62 - 0.55 * smooth(0.15, 0.75, v)
    line = smooth(0.10, 0.03, vein) * smooth(0, 0.2, v)
    tone = tone + 0.75 * line
    margin = smooth(0.70, 0.78, v)
    tone = lerp(tone, -0.78, margin)
    dot = np.hypot(((a * spots) % 1 - 0.5) * 1.1, (v - 0.87) * 7.5)
    return lerp(tone, 1.0, smooth(0.42, 0.30, dot))


class Butterfly(Episode):
    title = "butterfly"
    parts = [Part("fore", "wing", glyph=0.029),
             Part("hind", "wing", glyph=0.029),
             Part("body", "gold", glyph=0.028),
             Part("antennae", "gold", glyph=0.024, lift=1.4)]
    palette = {"wing": ((0.00, 0.07, 0.26), (0.00, 0.34, 1.00),
                        (0.42, 0.93, 1.00)),
               "gold": ((0.22, 0.10, 0.00), (0.95, 0.55, 0.12),
                        (1.00, 0.86, 0.52))}
    fill = 0.13
    lights = Lights(key=(-0.35, 0.75, 0.95), ambient=0.42, through=0.6)
    rest_time = 0.0
    drift_from, drift_until, drift_share = 8.8, 10.4, 0.16

    def cues(self):
        return [Cue(0.0, make_body, "building body"),
                Cue(1.0, make_antennae, "growing antennae"),
                Cue(2.0, wing_shape, "drawing wings"),
                Cue(3.8, wing_pattern, "painting scales"),
                Cue(5.4, flap, "flapping"),
                Cue(8.6, particles.drift, "detaching glyphs"),
                Cue(10.4, renderer.Studio.place_letters, "reassembling"),
                Cue(12.8, renderer.Studio.render_frame, "rendering")]

    def pose(self, t):
        """Wings beat, the body answers by bobbing."""
        power = smooth(4.2, 6.4, t)
        beat = 0.85
        fore = flap(wing_shape(FORE), beat, 0.55, t, power)
        hind = flap(wing_shape(HIND), beat, 0.75, t - 0.05, power)
        hind[..., 2] -= 0.03
        parts = {"fore": fore, "hind": hind, "body": make_body(),
                 "antennae": make_antennae(t)}
        bob = -0.09 * power * np.sin(2 * np.pi * beat * t - 0.4)
        roll = 0.10 * np.sin(0.7 * t)
        for name, p in parts.items():
            p = rotate(rotate(p, "x", -0.42), "z", roll - 0.12)
            parts[name] = p + [0.05 * np.sin(0.8 * t), bob, 0]
        return parts

    def births(self):
        v = np.linspace(0, 1, NV)[None, None, :]
        a = np.linspace(0, 1, NU)[None, :, None]
        side = np.array([0.25, 0.0])[:, None, None]
        rows = np.linspace(0, 1, 24)[None, None, :]
        u = np.linspace(0, 1, 50)[None, :, None]
        order = np.array([-0.9, -0.5, 0.0])[:, None, None]
        return {"fore": 1.3 + 2.6 * v + 0.5 * a + side,
                "hind": 1.9 + 2.6 * v + 0.5 * (1 - a) + side,
                "body": order + 0.9 * rows + np.zeros((3, 40, 24)),
                "antennae": 0.7 + 0.9 * u + np.zeros((2, 50, 8))}

    def tones(self):
        fore, hind = wing_pattern(8, 9, 0), wing_pattern(7, 8, 2)
        ring = np.sin(np.linspace(0, 1, 24) * 40) * 0.5 + 0.4
        return {"fore": np.stack([fore[::-1], fore]),
                "hind": np.stack([hind[::-1], hind]),
                "body": np.zeros((3, 40, 24)) + ring,
                "antennae": np.full((2, 50, 8), 0.7)}

    def camera(self, t):
        turn = lerp(-0.50, 0.42, smooth(-1, 15.5, t))
        dist = lerp(7.0, 11.6, smooth(0.6, 5.0, t))
        dist = lerp(dist, 11.9, smooth(9.0, 14.5, t))
        way = unit(np.array([np.sin(turn), 0.10, np.cos(turn)]))
        aim = np.array([0.0, 0.10, 0.0])
        return aim + way * dist, aim, 0.05 * np.sin(0.5 * t)
