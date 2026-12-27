"""FORM//FLUX 03: a skeleton watch and its working gear train."""
import numpy as np

from engine import renderer
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, smooth, tube, unit
from engine.lighting import Lights
from engine.timeline import Cue

TAU = 2 * np.pi
MODULE = 0.036          # tooth size, shared by every gear
THICK = 0.05
BEATS = 2.5             # ticks per second

# teeth, bore, arbor, layer (wheels and pinions share arbors)
WHEELS = [(30, 0.70, 0, 0), (18, 0.62, 1, 0), (12, 0.36, 1, 1),
          (22, 0.66, 2, 1), (12, 0.36, 2, 2), (20, 0.66, 3, 2)]
LAYERS = [-0.10, -0.02, 0.06]
SPOKED = [0, 1, 3, 5]
BALANCE = np.array([0.33, 0.34, 0.13])
NU, NV = 433, 7


def polar(r, a, z):
    """Clock coordinates: angle 0 is twelve, turning clockwise."""
    r, a, z = np.broadcast_arrays(r, a, z)
    return np.stack([r * np.sin(a), r * np.cos(a), z], -1)


def cut_gear(teeth, bore):
    """One gear: a toothed ring and the wall of its teeth."""
    a = np.linspace(0, TAU, NU)[:, None]
    v = np.linspace(0, 1, NV)[None, :]
    pitch = teeth * MODULE / 2
    tooth = np.clip(2.0 * np.cos(teeth * a) - 0.62, -1, 1)
    edge = pitch + MODULE * (0.88 * tooth - 0.06)
    face = polar(lerp(bore * pitch, edge, v), a, THICK / 2)
    wall = polar(edge, a, THICK * (0.5 - v))
    return np.stack([face, wall])


def place_arbors():
    """Axes stand exactly one pitch distance apart."""
    seconds = np.zeros(2)
    reach = MODULE / 2 * np.array([12 + 20, 12 + 22, 18 + 30])
    bearing = np.radians([200, 80, -45])
    step = reach[:, None] * np.stack(
        [np.sin(bearing), np.cos(bearing)], -1)
    third = seconds + step[0]
    centre = third + step[1]
    barrel = centre + step[2]
    return np.stack([barrel, centre, third, seconds])


def mesh(angle, teeth, other, axis, towards):
    """Rotation of a gear whose teeth fill its neighbour's gaps."""
    dx, dy = towards - axis
    line = np.arctan2(dx, dy)
    phase = teeth * (line - angle) - np.pi
    return line + np.pi + phase / other


def gear_angles(turn):
    """Drive the train: tooth counts set every speed."""
    barrel, centre, third, seconds = place_arbors()
    fourth = turn
    c = mesh(fourth, 20, 12, seconds, third)
    b = mesh(c, 22, 12, third, centre)
    a = mesh(b, 18, 30, centre, barrel)
    return np.array([a, b, c, fourth])


def tick(t):
    """Escapement time: it advances in small, quick steps."""
    beat = np.maximum(t, 0) * BEATS
    return (beat // 1 + smooth(0.0, 0.45, beat % 1)) / BEATS


def wind_spring(t):
    """Hairspring: a spiral that breathes with the balance."""
    a = np.linspace(0, 4.5 * TAU, 420)
    swing = np.sin(np.pi * BEATS * t)
    r = lerp(0.040, 0.165, a / a[-1])
    r = r * (1 + 0.10 * swing * np.sin(np.pi * a / a[-1]))
    return tube(polar(r, a + 0.9 * swing, 0.0), 0.0085, 6)


def lathe(profile, flutes=0, depth=0.0, nu=361):
    """Turn a (radius, height) profile around the watch axis."""
    r, z = np.asarray(profile, float).T
    fine = np.linspace(0, len(r) - 1, 14)
    r = np.interp(fine, np.arange(len(r)), r)[None, :]
    z = np.interp(fine, np.arange(len(z)), z)[None, :]
    a = np.linspace(0, TAU, nu)[:, None]
    return polar(r + depth * np.cos(flutes * a), a, z)


def baton(start, end, width, height, tip=1.0, nu=40):
    """A bevelled bar: hour marker or hand."""
    y = np.linspace(start, end, nu)[:, None]
    w = np.linspace(1, -1, 7)[None, :]
    taper = lerp(1.0, tip, smooth(0, end, y))
    return np.stack([width * taper * w, y + 0 * w,
                     height * (1 - np.abs(w)) + 0 * y], -1)


def set_hands(t):
    """Sweep to 10:10; the hour hand obeys the minute hand."""
    ease = smooth(8.6, 12.0, t)
    minutes = lerp(610 - 190, 610, ease)
    hour = rotate(baton(-0.12, 0.56, 0.062, 0.030, 0.25), "z",
                  -minutes / 720 * TAU)
    minute = rotate(baton(-0.14, 0.86, 0.050, 0.030, 0.22), "z",
                    -minutes / 60 * TAU)
    second = rotate(baton(-0.26, 0.92, 0.013, 0.016), "z",
                    -(22 + tick(t)) / 60 * TAU)
    return np.stack([hour, minute + [0, 0, 0.035],
                     second + [0, 0, 0.075]])


def assemble_watch(t, height, start):
    """Lower one floating part into place."""
    k = smooth(start, start + 1.15, t)
    float_ = 0.03 * np.sin(1.3 * t + 5 * height)
    return (height + float_) * (1 - k)


class Watch(Episode):
    title = "watch"
    parts = [Part("plate", "bronze", 0.030, gloss=0.35),
             Part("gears", "gold", 0.0245, lift=0.78, gloss=0.6),
             Part("spokes", "gold", 0.0245, lift=0.7, gloss=0.3),
             Part("hubs", "ivory", 0.024, gloss=0.4),
             Part("balance", "gold", 0.022, lift=1.2, gloss=0.5),
             Part("spring", "ivory", 0.018, lift=1.1),
             Part("dial", "enamel", 0.027, lift=0.8, gloss=0.55),
             Part("markers", "gold", 0.024, lift=1.2, gloss=0.4),
             Part("hands", "ivory", 0.023, lift=1.9, gloss=0.4),
             Part("case", "gold", 0.029, gloss=0.6),
             Part("bezel", "gold", 0.027, gloss=0.8),
             Part("lugs", "gold", 0.028, gloss=0.4),
             Part("crown", "gold", 0.025, gloss=0.4),
             Part("strap", "leather", 0.031, lift=0.85)]
    palette = {"gold": ((0.17, 0.075, 0.01), (0.93, 0.53, 0.13),
                        (1.00, 0.84, 0.47)),
               "ivory": ((0.15, 0.11, 0.075), (0.80, 0.70, 0.55),
                         (1.00, 0.95, 0.84)),
               "enamel": ((0.12, 0.09, 0.055), (0.58, 0.48, 0.33),
                          (1.00, 0.90, 0.71)),
               "bronze": ((0.06, 0.035, 0.015), (0.34, 0.22, 0.11),
                          (0.62, 0.46, 0.28)),
               "leather": ((0.07, 0.045, 0.03), (0.34, 0.25, 0.17),
                           (1.00, 0.93, 0.80))}
    lights = Lights(key=(-0.45, 0.80, 0.95), key_gain=0.85,
                    ambient=0.34)
    rest_time = 14.0
    fill = 0.14
    drift_from, drift_until, drift_share = 11.0, 15.0, 0.012

    def cues(self):
        return [Cue(0.0, cut_gear, "cutting gears"),
                Cue(2.0, gear_angles, "meshing teeth"),
                Cue(3.9, wind_spring, "winding spring"),
                Cue(5.2, lathe, "turning case"),
                Cue(6.6, assemble_watch, "assembling"),
                Cue(8.6, set_hands, "setting the time"),
                Cue(11.0, Watch.pose, "running"),
                Cue(13.0, renderer.Studio.render_frame, "rendering")]

    def pose(self, t):
        """Every component at time t, floating or assembled."""
        turn = 0.45 * tick(t)
        parts = self.movement(gear_angles(turn), t)
        parts.update(self.housing(t))
        tilt = lerp(-1.02, -0.16, smooth(7.2, 11.6, t))
        yaw = lerp(-0.42, 0.13, smooth(1.0, 14.0, t))
        for name, p in parts.items():
            p = rotate(p, "z", yaw * smooth(12.0, 7.0, t))
            parts[name] = rotate(rotate(p, "x", tilt), "y", yaw)
        return parts

    def movement(self, angles, t):
        """Gears, balance and hairspring."""
        arbors = place_arbors()
        rise = [assemble_watch(t, h, s) for h, s in
                ((-0.66, 6.6), (-0.28, 6.9), (0.10, 7.2))]
        gears, spokes, hubs = [], [], []
        for i, (teeth, bore, arbor, layer) in enumerate(WHEELS):
            spot = [*arbors[arbor], LAYERS[layer] + rise[layer]]
            turn = -angles[arbor]
            gears.extend(rotate(cut_gear(teeth, bore), "z", turn) + spot)
            pitch = teeth * MODULE / 2
            if i in SPOKED:
                arm = self.arm(0.16 * pitch, bore * pitch, 0.085 * pitch)
                for k in range(5):
                    spokes.append(
                        rotate(arm, "z", turn + k * TAU / 5) + spot)
                hubs.append(self.dome(0.20 * pitch) + spot)
        swing = 1.9 * np.sin(np.pi * BEATS * t)
        spot = BALANCE + [0, 0, assemble_watch(t, 0.42, 7.5)]
        for k in range(2):
            arm = self.arm(0.03, 0.22, 0.020)
            spokes.append(rotate(arm, "z", swing + k * np.pi) + spot)
        hubs.append(self.dome(0.045) + spot)
        cap = 0.32 + assemble_watch(t, 1.12, 8.1)
        hubs.append(self.dome(0.055) + [0, 0, cap])
        a = np.linspace(0, TAU, 160) - swing
        ring = tube(polar(0.228 + 0 * a, a, 0.0), 0.024, 12) + spot
        coil = wind_spring(t) + spot + [0, 0, 0.03]
        return {"gears": np.stack(gears), "spokes": np.stack(spokes),
                "hubs": np.stack(hubs), "balance": ring[None],
                "spring": coil[None]}

    def housing(self, t):
        """Plate, dial, hands, case, crown and strap."""
        plate = lathe([(0.03, -0.17), (1.05, -0.17)])
        plate[..., 2] += assemble_watch(t, -1.02, 6.6)
        case = lathe([(1.05, -0.25), (1.14, -0.20), (1.17, -0.04),
                      (1.16, 0.12), (1.12, 0.20)])
        case[..., 2] += assemble_watch(t, -1.02, 6.6)
        up = assemble_watch(t, 0.80, 7.8)
        dial = lathe([(0.74, 0.21), (1.06, 0.21)]) + [0, 0, up]
        bars = [baton(0.79, 0.93, 0.026, 0.035, nu=14)] * 11
        bars = [rotate(b, "z", -(k + 1) * TAU / 12)
                for k, b in enumerate(bars)]
        twin = baton(0.79, 0.93, 0.022, 0.035, nu=14)
        bars += [twin + [-0.034, 0, 0], twin + [0.034, 0, 0]]
        high = assemble_watch(t, 1.12, 8.1)
        bezel = lathe([(1.18, 0.17), (1.17, 0.25), (1.11, 0.31),
                       (1.05, 0.29), (1.03, 0.22)])
        top = assemble_watch(t, 1.42, 8.4)
        stem = assemble_watch(t, 0.60, 8.7)
        low = assemble_watch(t, -1.02, 6.6)
        crown = lathe([(0.05, 0), (0.105, 0.01), (0.11, 0.07),
                       (0.105, 0.13), (0.01, 0.15)], 20, 0.006, 121)
        crown = rotate(crown, "y", np.pi / 2)
        return {"plate": plate[None], "case": case[None],
                "dial": dial[None],
                "markers": np.stack(bars) + [0, 0, 0.215 + up],
                "hands": set_hands(t) + [0, 0, 0.25 + high],
                "bezel": bezel[None] + [0, 0, top],
                "crown": crown[None] + [1.18 + stem, 0, -0.02 + low],
                "lugs": self.lugs() + [0, 0, low],
                "strap": self.strap()}

    @staticmethod
    def arm(start, end, width):
        y = np.linspace(start, end, 16)[:, None]
        w = np.linspace(1, -1, 5)[None, :]
        x = width * w + 0 * y
        return np.stack([x, y + 0 * w, 0.02 + 0 * x], -1)

    @staticmethod
    def dome(radius):
        a = np.linspace(0, TAU, 40)[:, None]
        v = np.linspace(1, 0, 8)[None, :]
        return polar(radius * v, a, 0.03 + 0.5 * radius * (1 - v ** 2))

    @staticmethod
    def lugs():
        k = np.linspace(0, 1, 18)
        out = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                path = np.stack([sx * (0.52 - 0.02 * k),
                                 sy * lerp(0.98, 1.36, k),
                                 0.02 - 0.22 * k ** 2], -1)
                out.append(tube(path, lerp(0.095, 0.055, k), 14))
        return np.stack(out)

    @staticmethod
    def strap():
        w = np.linspace(-1, 1, 40)[:, None]
        d = np.linspace(0, 3, 118)[None, :]      # runs out of the picture
        width = lerp(0.43, 0.37, np.minimum(d, 1))
        y = 1.15 + 0.80 * d
        z = -0.10 - 0.42 * np.minimum(d, 1) ** 1.8 + 0.05 * (1 - w ** 4)
        z = z - 0.756 * np.maximum(d - 1, 0)
        upper = np.stack([width * w, y + 0 * w, z + 0 * w], -1)
        lower = upper[:, ::-1] * [1, -1, 1]
        return np.stack([upper, lower])

    def births(self):
        def sweep(n, nu, nv, start, along_u, along_v):
            u = np.linspace(0, 1, nu)[None, :, None]
            v = np.linspace(0, 1, nv)[None, None, :]
            start = np.reshape(start, (-1, 1, 1))
            return start + along_u * u + along_v * v + np.zeros((n, nu, nv))
        order = np.array([-1.3, -0.1, 0.9, 1.0, 1.8, 1.9])
        arms = np.r_[np.repeat(order[SPOKED] + 0.5, 5), 3.4, 3.4]
        strap = sweep(2, 40, 118, 8.6, 0.1, 2.6)
        strap[1] = strap[1, :, ::-1]
        return {
            "plate": sweep(1, 361, 14, 2.6, 0.5, 1.0),
            "gears": sweep(12, NU, NV, np.repeat(order, 2), 0.9, 0.3),
            "spokes": sweep(22, 16, 5, arms, 0.5, 0.1),
            "hubs": sweep(6, 40, 8, [*(order[SPOKED] + .4), 3.3, 5.9],
                          0.3, 0.2),
            "balance": sweep(1, 160, 12, 3.2, 0.9, 0.1),
            "spring": sweep(1, 420, 6, 3.7, 1.3, 0.0),
            "dial": sweep(1, 361, 14, 4.3, 1.1, 0.2),
            "markers": sweep(13, 14, 7, 4.9 + 0.08 * np.arange(13), .2, .1),
            "hands": sweep(3, 40, 7, [5.2, 5.5, 5.8], 0.6, 0.1),
            "case": sweep(1, 361, 14, 4.6, 1.0, 0.4),
            "bezel": sweep(1, 361, 14, 5.4, 1.0, 0.3),
            "lugs": sweep(4, 18, 14, 5.6, 0.6, 0.1),
            "crown": sweep(1, 121, 14, 5.9, 0.4, 0.3),
            "strap": strap}

    def tones(self):
        n = np.linspace(0, 1, 361)[:, None]
        v = np.linspace(0, 1, 14)[None, :]
        minute = np.abs((n * 60 + 0.5) % 1 - 0.5)
        track = smooth(0.20, 0.10, minute) * smooth(0.66, 0.72, v)
        dial = lerp(0.35 + 0.4 * v, -0.80, track)
        stripes = 0.35 + 0.35 * np.sin(n * TAU * 9 + 6 * v)
        w = np.abs(np.linspace(-1, 1, 40))[:, None]
        d = np.linspace(0, 3, 118)[None, :]
        seam = smooth(0.09, 0.05, np.abs(w - 0.80))
        stitch = seam * ((d * 14) % 1 < 0.62)
        strap = 0.15 + 0.85 * stitch
        gears = np.repeat([0.15, 0.55, 0.95, 0.35, 0.95, 0.70], 2)
        edge = 0.35 * np.linspace(0, 1, NV)
        gears = gears[:, None, None] + np.tile(edge, (12, NU, 1))
        flat = {"spokes": (22, 16, 5, 0.45), "hubs": (6, 40, 8, 0.8),
                "balance": (1, 160, 12, 0.8), "spring": (1, 420, 6, 0.9),
                "markers": (13, 14, 7, 0.8), "hands": (3, 40, 7, 0.9),
                "case": (1, 361, 14, 0.25), "lugs": (4, 18, 14, 0.3),
                "crown": (1, 121, 14, 0.5)}
        out = {k: np.full(s[:3], s[3]) for k, s in flat.items()}
        flutes = 0.5 + 0.5 * np.sign(np.sin(n * TAU * 60))
        out.update(plate=stripes[None], dial=dial[None],
                   gears=np.clip(gears, 0, 1),
                   bezel=(0.15 + 0.7 * flutes + 0 * v)[None],
                   strap=np.stack([strap, strap[:, ::-1]]))
        return out

    def camera(self, t):
        dist = lerp(5.6, 13.2, smooth(0.2, 5.4, t))
        dist = lerp(dist, 11.6, smooth(8.0, 13.0, t))
        aim = lerp(-0.45, 0.10, smooth(0.5, 5.0, t))
        aim = np.array([0.0, lerp(aim, 0.0, smooth(7, 10, t)), 0.0])
        way = unit(np.array([0.05 * np.sin(0.5 * t), 0.06, 1.0]))
        return aim + way * dist, aim, 0.0
