"""A human being, alone in the infinite universe."""
import numpy as np
from scipy.ndimage import gaussian_filter

from engine.episode import Episode
from engine.geometry import (Part, ellipsoid, lerp, rotate, rounded_box,
                             smooth, tubes, unit)
from engine.glyphs import SYMBOLS
from engine.lighting import Lights
from engine.pixels import bayer, dither, hexes
from engine.timeline import Cue

STUDIO = "FORM//FLUX"
TITLE = "OBJECT_005 // THE LOST ASTRONAUT"
MOTTO = "Somewhere between code and infinity."


def create_astronaut_geometry(joints, t):
    """The whole suit, limb by limb, before it drifts."""
    arms, legs, head = joints
    limbs = [limb(*a, ARM) for a in arms]
    limbs += [limb(*a, LEG) for a in legs]
    suit = {"cloth": np.stack([p for p, _ in limbs])}
    suit["body"] = make_torso()
    suit["helmet"], suit["visor"], face = make_helmet(head)
    suit["pack"] = make_backpack()
    suit["gear"], suit["lights"] = make_instruments(head)
    suit["screen"] = make_screen()
    bones = [bone for _, bone in limbs]
    suit["rings"], suit["stripes"] = make_rings(bones, face)
    suit["gloves"], suit["fingers"] = make_gloves(bones[:2], t)
    suit["boots"] = make_boots(bones[2:])
    suit["cables"], suit["tether"] = make_cables(t)
    return suit


# ---- proportions -----------------------------------------------------------
# bone lengths, then the radius from the joint to the end of the limb
ARM = (0.57, 0.47, [.200, .172, .150, .140, .125, .108])
LEG = (0.62, 0.60, [.215, .205, .180, .172, .165, .140])
SHOULDER = np.array([0.36, 0.56, -0.02])
HIP = np.array([0.185, -0.27, 0.00])
NECK = np.array([0.0, 0.76, 0.02])
SUN = unit(np.array([-0.58, 0.60, 0.56]))

# ---- pixel-art palettes ----------------------------------------------------
PLANET = hexes("#04050d", "#090d20", "#10183a", "#1c1e56", "#322876",
               "#523a9a", "#7a5cc0", "#a48ae0", "#cfc4f6")
VIOLET = hexes("#010207", "#05061a", "#0c0a2a", "#170f3e", "#251654",
               "#38206e")
BLUE = hexes("#010207", "#040919", "#081230", "#0d1f48", "#143062",
             "#1f4880")
AIR = hexes("#060a1c", "#0e2450", "#1c4c8c", "#3f8cc4", "#93dcf0")
ROCK = hexes("#07070f", "#151428", "#2a2745", "#4a4668", "#7d7a9c",
             "#bdbcd6")
STAR = hexes("#ffffff", "#cfd4ff", "#a5e4ff", "#c9a8ff", "#ffe9c8")
WIDE, TALL, EDGE = 216, 384, 24     # picture in pixels, spare border


# ---- the suit --------------------------------------------------------------
def aim(side, spread, forward):
    """Direction of a bone from two angles in degrees."""
    a, b = np.radians(spread), np.radians(forward)
    return np.array([side * np.sin(a) * np.cos(b),
                     -np.cos(a) * np.cos(b), np.sin(b)])


def limb(root, first, second, shape):
    """Pressurised sleeve or trouser leg, bent at its joint."""
    long, short, radius = shape
    s = np.linspace(0, long + short, 84)
    soft = 0.15
    x = np.clip((s - long) / soft, -1, 1)
    k = (x[:, None] + 1) / 2
    before = np.minimum(s, long - soft)[:, None] * first
    after = np.maximum(s - long - soft, 0)[:, None] * second
    curve = soft * ((2 * k - k ** 2) * first + k ** 2 * second)
    path = root + before + curve + after
    u = s / s[-1]
    size = np.interp(u, np.linspace(0, 1, 6), radius)
    joint = np.exp(-((s - long) / 0.13) ** 2)
    top = np.exp(-(s / 0.12) ** 2)
    ridge = np.cos(2 * np.pi * s / 0.052) * (0.055 * joint + 0.035 * top)
    a = np.linspace(0, 2 * np.pi, 34)[None, :]
    fold = 0.012 * np.sin(3 * a + 23 * u[:, None])
    fold = fold + 0.011 * np.sin(2 * a - 41 * u[:, None] + 1)
    size = size[:, None] * (1 + ridge[:, None] + fold)
    cap = np.clip(1 - s / (0.9 * radius[0]), 0, 1)
    size = size * np.sqrt(1 - cap ** 2 + 1e-4)[:, None]
    helper = unit(np.cross(first, second) + 1e-4)
    skin = tubes(path[None], size[None], 34, helper[None])[0]
    skin = np.concatenate([skin[:, 14:-1], skin[:, :15]], axis=1)
    return skin, (path, size.mean(axis=1), helper)


def make_torso():
    """Hard upper torso above soft, folded hips."""
    chest = rounded_box([0, 0.37, 0], [0.42, 0.42, 0.29], 3.2, 96, 48)
    chest[..., 0] *= lerp(0.84, 1.04, smooth(-0.05, 0.6, chest[..., 1]))
    hips = rounded_box([0, -0.16, 0], [0.375, 0.27, 0.265], 2.7, 96, 48)
    fold = np.cos(hips[..., 1] * 105) * 0.010
    hips[..., 0] *= 1 + fold
    hips[..., 2] *= 1 + fold
    return np.stack([chest, hips])


def turn_head(p, head):
    """Small rotation of the helmet around the neck."""
    p = rotate(rotate(p - NECK, "x", head[1]), "y", head[0])
    return p + NECK


def make_helmet(head):
    """White shell, bulging visor and the line where they meet."""
    centre = NECK + [0, 0.33, 0.02]
    shell = ellipsoid(centre, [0.365, 0.385, 0.375], 96, 52)

    def face(x, y, bulge):
        x, y = (x * np.sqrt(1 - 0.36 * y ** 2),
                y * np.sqrt(1 - 0.36 * x ** 2))
        a, b = 1.16 * x, 0.76 * y - 0.04
        ray = np.stack([np.sin(a) * np.cos(b), np.sin(b),
                        np.cos(a) * np.cos(b)], -1)
        return centre + ray * [0.375, 0.39, 0.385] * bulge[..., None]

    x = np.linspace(-1, 1, 92)[:, None] + np.zeros((1, 60))
    y = np.linspace(-1, 1, 60)[None, :] + np.zeros((92, 1))
    visor = face(x, y, 1.012 + 0.075 * (1 - x ** 4) * (1 - y ** 4))
    k = np.linspace(0, 2 * np.pi, 72)
    c, s = np.cos(k), np.sin(k)
    square = np.maximum(np.abs(c), np.abs(s)) * 0.995
    edge = face(c / square * 0.99, s / square * 0.99, 1.02 + 0 * k)
    shell, visor, edge = (turn_head(p, head)
                          for p in (shell, visor, edge))
    return shell[None], visor[None], edge


def make_backpack():
    """Life support: main case, radio block, oxygen bottles."""
    return np.stack([
        rounded_box([0, 0.36, -0.49], [0.41, 0.56, 0.20], 7, 72, 44),
        rounded_box([0, 1.02, -0.47], [0.27, 0.13, 0.15], 6, 72, 44),
        rounded_box([-0.50, 0.24, -0.50], [0.105, 0.44, 0.105], 3, 72, 44),
        rounded_box([0.50, 0.24, -0.50], [0.105, 0.44, 0.105], 3, 72, 44)])


def make_instruments(head):
    """Chest unit, helmet lamps, pouches, valves and their lights."""
    boxes = [([0, 0.36, 0.335], [0.235, 0.150, 0.085]),
             ([0, 0.36, 0.430], [0.200, 0.118, 0.020]),
             ([-0.265, 0.03, 0.20], [0.075, 0.090, 0.055]),
             ([0.265, 0.03, 0.20], [0.075, 0.090, 0.055]),
             ([-0.27, 0.63, 0.235], [0.045, 0.045, 0.045]),
             ([0.27, 0.63, 0.235], [0.045, 0.045, 0.045]),
             ([0, -0.26, -0.49], [0.30, 0.075, 0.13]),
             ([0.17, 1.20, -0.47], [0.020, 0.150, 0.020])]
    boxes = [rounded_box(c, h, 5, 40, 22) for c, h in boxes]
    for side in (-1, 1):
        lamp = rounded_box([side * 0.375, 1.20, 0.09],
                           [0.055, 0.060, 0.095], 4, 40, 22)
        boxes.append(turn_head(lamp, head))
    # rows of small signal lights on the chest unit
    spots = [[x, 0.283, 0.466] for x in np.linspace(-0.15, 0.15, 6)]
    spots += [[x, 0.445, 0.466] for x in (0.06, 0.105, 0.15)]
    spots = np.array(spots)
    spots = np.concatenate([spots, turn_head(np.array(
        [[-0.375, 1.20, 0.190], [0.375, 1.20, 0.190]]), head)])
    size = np.r_[np.full(9, 0.010), 0.020, 0.020][:, None]
    grid = [[spots + size * [a, b, 0] for b in (-1, 1)] for a in (-1, 1)]
    return np.stack(boxes), np.array(grid).transpose(2, 0, 1, 3)


def make_screen():
    """The little display that still runs, on the chest unit."""
    x = np.linspace(-0.165, 0.02, 24)[:, None] + np.zeros((1, 10))
    y = np.linspace(0.322, 0.462, 10)[None, :] + np.zeros((24, 1))
    return np.stack([x, y, 0 * x + 0.470], -1)[None]


def make_rings(bones, face):
    """Metal couplings, and the coloured bands of the suit."""
    a = np.linspace(0, 2 * np.pi, 72)

    def loop(centre, side, other, thick):
        path = centre + np.outer(np.cos(a), side) + np.outer(
            np.sin(a), other)
        return path, thick, np.cross(side, other)

    x, z = np.eye(3)[[0, 2]]
    metal = [loop(NECK + [0, 0.005, 0], 0.295 * x, 0.285 * z, 0.036),
             loop([0, 0.02, 0], 0.355 * x, 0.262 * z, 0.026),
             (face, 0.024, np.array([0.0, 0.25, 1.0]))]
    bands = []
    for i, (path, size, helper) in enumerate(bones):
        go = unit(np.gradient(path, axis=0))

        def around(k, grow, thick):
            side = helper * size[k] * grow
            return loop(path[k], side, np.cross(go[k], side), thick)

        metal += [around(79, 1.06, 0.022), around((17, 13)[i > 1], 0.98, 0.016)]
        bands += [around(k, 0.97, 0.017) for k in ((30, 34), (24, 28))[i > 1]]

    def sweep(loops):
        paths, thick, axis = zip(*loops)
        thick = np.array(thick)[:, None] + np.zeros((1, 72))
        return tubes(np.stack(paths), thick, 12, unit(np.stack(axis)))

    return sweep(metal), sweep(bands)


def make_gloves(bones, t):
    """Palms and relaxed fingers that breathe a little."""
    palms, fingers = [], []
    for side, (path, _, helper) in zip((-1, 1), bones):
        go = unit(path[-1] - path[-4])
        up = unit(np.cross(go, helper) + 0.4 * np.array([0, 0, 1.0]))
        wide = unit(np.cross(go, up))
        up = np.cross(wide, go)
        frame = np.stack([wide, go, up])
        palm = rounded_box([0, 0.105, 0], [0.098, 0.112, 0.058], 3, 44, 26)
        palms.append(palm @ frame + path[-1])
        u = np.linspace(0, 1, 22)
        for f in range(5):
            thumb = f == 4
            curl = 0.75 + 0.22 * f + 0.07 * np.sin(0.7 * t + f + side)
            bend = np.cumsum(curl * u) / u.sum() * 1.1 + 0.12
            length = (0.175, 0.195, 0.185, 0.150, 0.150)[f]
            step = np.stack([0 * u, np.cos(bend), -np.sin(bend)], -1)
            start = [-0.070 + 0.047 * f, 0.195, 0.0]
            if thumb:
                step = step @ rot_z(-0.75 * side)
                start = [0.085 * side, 0.075, 0.0]
            line = np.cumsum(step, axis=0) * length / 22 + start
            fat = 0.030 * (1 - 0.25 * u) * (1 - u ** 12) ** 0.5 + 0.002
            skin = tubes(line[None], fat[None], 12, np.eye(3)[:1])[0]
            fingers.append(skin @ frame + path[-1])
    return np.stack(palms), np.stack(fingers)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def make_boots(bones):
    """Ankle, foot and a thick ribbed sole for each leg."""
    parts = []
    for path, _, helper in bones:
        go = unit(path[-1] - path[-4])
        front = np.array([0, -0.35, 1.0])
        front = unit(front - go * (front @ go))
        frame = np.stack([np.cross(-go, front), -go, front])
        for centre, half, power in (
                ([0, -0.03, 0.00], [0.142, 0.105, 0.150], 2.6),
                ([0, -0.10, 0.095], [0.128, 0.090, 0.235], 2.8),
                ([0, -0.192, 0.095], [0.138, 0.036, 0.252], 4.5)):
            box = rounded_box(centre, half, power, 64, 28)
            parts.append(box @ frame + path[-1])
    return np.stack(parts)


def steady(paths, memory={}):
    """For each hose, a direction it never points to: no twisting."""
    if "helper" not in memory:
        k = np.arange(300)
        y = 1 - (k + 0.5) / 150
        side = np.sqrt(1 - y ** 2)
        ways = np.stack([side * np.cos(2.4 * k), y,
                         side * np.sin(2.4 * k)], -1)
        go = unit(np.gradient(paths, axis=1))
        worst = np.abs(go @ ways.T).max(axis=1)
        memory["helper"] = ways[worst.argmin(axis=1)]
    return memory["helper"]


def make_cables(t):
    """Oxygen hoses, and the tether that no longer holds."""
    u = np.linspace(0, 1, 60)[:, None]
    ends = [([-.17, .27, .40], [-.62, .08, .20], [-.60, .02, -.30],
             [-.34, -.02, -.50]),
            ([.17, .27, .40], [.62, .08, .20], [.60, .02, -.30],
             [.34, -.02, -.50]),
            ([-.10, .25, .41], [-.50, -.22, .42], [-.66, -.16, -.20],
             [-.40, .10, -.52]),
            ([.10, .25, .41], [.50, -.22, .42], [.66, -.16, -.20],
             [.40, .10, -.52]),
            ([.16, .47, .40], [.34, .66, .50], [.38, .80, .32],
             [.25, .765, .12]),
            ([-.22, 1.06, -.36], [-.52, 1.30, -.42], [-.56, .80, -.62],
             [-.50, .60, -.50])]
    hoses = []
    for i, (a, b, c, d) in enumerate(np.array(ends)):
        sway = np.array([np.sin(0.83 * t + 1.7 * i), np.sin(0.67 * t + i),
                         np.cos(0.74 * t + 2.3 * i)]) * 0.058
        b, c = b + sway, c + sway[::-1]
        hoses.append((1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * b
                     + 3 * u ** 2 * (1 - u) * c + u ** 3 * d)
    hoses = np.stack(hoses)
    rib = 0.021 + 0.0035 * np.cos(np.arange(60) * 1.9)
    hoses = tubes(hoses, rib + np.zeros((6, 1)), 10, steady(hoses))
    # the tether leaves the waist and wanders off, cut
    s = np.linspace(0, 1, 320)
    turn = -0.15 - 2.7 * s + 0.55 * s * np.sin(6.0 * s + 0.30 * t)
    lift = -0.45 + 0.5 * s * np.sin(4.4 * s - 0.25 * t + 0.8)
    step = np.stack([np.cos(turn) * np.cos(lift),
                     np.sin(turn) * np.cos(lift), np.sin(lift)], -1)
    line = np.cumsum(step, axis=0) * 2.0 / 320 + [0.31, 0.0, 0.02]
    thick = 0.0165 + 0.002 * np.cos(np.arange(320) * 1.3)
    tether = tubes(line[None], thick[None], 8, np.eye(3)[2:])
    return hoses, tether


# ---- life without weight ---------------------------------------------------
def wave(t, pace, phase):
    """Two slow sines that never meet again: alive, not mechanical."""
    return (0.78 * np.sin(pace * t + phase)
            + 0.22 * np.sin(1.73 * pace * t + 2.1 * phase + 0.7))


def simulate_zero_gravity(t):
    """Nothing pulls, nothing stops: slow waves, never in step."""
    drift = np.array([0.075 * wave(t, 0.41, 0.4) + 0.02,
                      0.170 * wave(t, 0.62, -0.9),
                      0.110 * wave(t, 0.37, 0.0)])
    yaw = -0.46 + 0.30 * wave(t, 0.36, -0.7)
    pitch = -0.05 + 0.115 * wave(t, 0.47, 1.1)
    roll = 0.15 + 0.125 * wave(t, 0.40, -0.4)
    # shoulders first, then the arms, then the legs
    pace = np.array([0.66, 0.58, 0.53, 0.48])
    limbs = wave(t, pace, np.array([0.0, 1.9, 3.6, 5.0]))
    limbs = limbs * [11.0, 13.0, 10.0, 12.0]
    lift = wave(t, pace[:2], np.array([0.6, 2.5])) * 0.034
    head = (0.17 * wave(t, 0.51, 2.0), 0.085 * wave(t, 0.60, 0.3))
    return drift, (yaw, pitch, roll), limbs, lift, head


def animate_astronaut(t):
    """Joint angles in, a floating body out."""
    drift, turns, swing, lift, head = simulate_zero_gravity(t)
    yaw, pitch, roll = turns
    a, b, c, d = swing
    left = np.array([-1, 1, 1])
    shrug = np.outer(lift, [0.25, 1.0, 0.5])
    roots = (SHOULDER + shrug[0]) * left, SHOULDER + shrug[1]
    arms = [(roots[0], aim(-1, 56 + a, 22 + 0.5 * a),
             aim(-1, 70 + 1.5 * a, 58 - a)),
            (roots[1], aim(1, 38 + b, 12 + 0.4 * b),
             aim(1, 28 + 1.2 * b, 52 + 1.4 * b))]
    legs = [(HIP * left, aim(-1, 11 + 0.4 * c, 34 + c),
             aim(-1, 8, -34 + 1.5 * c)),
            (HIP, aim(1, 15 + 0.4 * d, 14 + d),
             aim(1, 13, -44 + 1.2 * d))]
    suit = create_astronaut_geometry((arms, legs, head), t)
    for name, p in suit.items():
        p = rotate(rotate(p, "x", pitch), "y", yaw)
        suit[name] = rotate(p, "z", roll) + drift
    return suit


# ---- the pixel-art universe ------------------------------------------------
def clouds(shape, scales, seed, wrap=False):
    """Smooth random relief between 0 and 1."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for size in scales:
        noise = rng.normal(size=shape)
        noise = gaussian_filter(noise, size, mode="wrap")
        total = total + noise / noise.std() * size ** 0.8
    low, high = np.percentile(total, [1, 99])
    return np.clip((total - low) / (high - low), 0, 1)


def create_pixel_space_environment(sky, t):
    """Every pixel-art layer, from the deepest to the nearest."""
    planet = generate_planet(sky.ground, 0.0105 * t)
    layers = [(sky.nebula, 0, 0, 0.10),
              (render_stars(sky.faint, t), 0, 0, 0.16),
              (render_stars(sky.bright, t), 0, 0, 0.24)]
    layers += [(image, x, y, 0.32) for image, x, y in sky.worlds]
    layers += [(planet, 104, 185, 0.55)]
    for rock in sky.rocks:
        x, y = rock.start + rock.speed * t
        step = int(rock.spin * t * 3) % 24
        layers += [(rock.images[step], x, y, rock.depth)]
    return layers


def generate_planet(ground, turn, R=74, air=8):
    """A lit sphere of dithered pixels that turns very slowly."""
    y, x = np.mgrid[-R - air:R + air + 1, -R - air:R + air + 1] / R
    far = np.hypot(x, y)
    z = np.sqrt(np.clip(1 - far ** 2, 0, 1))
    up, side = -y * 0.94 + x * 0.34, x * 0.94 + y * 0.34
    row = np.arccos(np.clip(up, -1, 1)) / np.pi * 255
    column = (np.arctan2(side, z) + turn) / (2 * np.pi) * 512
    relief = ground[row.astype(int), column.astype(int) % 512]
    sun = np.clip(x * SUN[0] - y * SUN[1] + z * SUN[2], 0, 1)
    light = sun ** 1.1 * (0.14 + 0.62 * relief) + 0.05
    light += 0.20 * (1 - z) ** 3 * smooth(0.05, 0.6, sun)
    color = dither(light, PLANET, 0.8)
    toward = (x * SUN[0] - y * SUN[1]) / np.maximum(far, 1e-6)
    mist = np.clip(1 - (far - 1) * R / air, 0, 1) ** 1.5
    mist = mist * (0.10 + 0.72 * smooth(-0.5, 0.9, toward))
    inside = far < 1
    grain = np.tile(bayer(), (22, 22))[:len(x), :len(x)] * 0.7
    color = np.where(inside[..., None], color, dither(mist, AIR))
    alpha = np.where(inside, 1.0, mist > grain)
    return np.dstack([color, alpha])


def render_stars(stars, t):
    """Thousands of single pixels, a few of them twinkling."""
    image = np.zeros((TALL + 2 * EDGE, WIDE + 2 * EDGE, 4))
    pulse = 0.5 + 0.5 * np.sin(stars.rate * t + stars.phase)
    level = stars.light * (1 - stars.twinkle * pulse)
    level = np.ceil(level * 6) / 6
    image[stars.y, stars.x, :3] = stars.color
    image[stars.y, stars.x, 3] = level
    big = np.flatnonzero(stars.light > 0.97)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        y, x = stars.y[big] + dy, stars.x[big] + dx
        image[y, x, :3] = stars.color[big]
        image[y, x, 3] = np.round(level[big] * 3) / 7
    return image


def apply_parallax(layers, look, cell):
    """The nearer a layer, the more it slides with the camera."""
    turn, high = look
    slide = np.array([-560.0 * turn, 420.0 * high])
    placed = []
    for image, x, y, depth in layers:
        x, y = np.array([x, y]) * cell + slide * depth
        whole = image.shape[1] > WIDE
        border = EDGE * cell if whole else 0
        placed.append((image, x - border, y - border))
    return placed


class Stars:
    """Positions, colours and rhythm of one sheet of stars."""

    def __init__(self, count, gain, seed):
        rng = np.random.default_rng(seed)
        self.x = rng.integers(1, WIDE + 2 * EDGE - 1, count)
        self.y = rng.integers(1, TALL + 2 * EDGE - 1, count)
        self.light = np.clip(rng.pareto(2.2, count) * 0.28 * gain + 0.10
                             * gain, 0, 1)
        self.color = STAR[rng.choice(5, count, p=[.3, .3, .2, .14, .06])]
        self.twinkle = np.where(rng.random(count) < 0.3,
                                rng.uniform(0.4, 0.8, count), 0.08)
        self.rate = rng.uniform(0.5, 2.2, count)
        self.phase = rng.uniform(0, 6.28, count)


class Rock:
    """One tumbling piece of debris, drawn at 24 angles."""

    def __init__(self, x, y, size, depth, seed):
        rng = np.random.default_rng(seed)
        self.start = np.array([x, y], float)
        self.speed = rng.normal(size=2) * 0.16
        self.spin, self.depth = rng.choice([-1, 1]) * 0.35, depth
        n = int(size) + 2
        y, x = np.mgrid[-n:n + 1, -n:n + 1]
        a, r = np.arctan2(y, x), np.hypot(x, y)
        k = rng.uniform(0, 6.28, 4)
        self.images = []
        for step in range(24):
            b = a - step / 24 * 2 * np.pi
            edge = size * (0.76 + 0.15 * np.sin(2 * b + k[0]) + 0.10
                           * np.sin(3 * b + k[1]) + 0.05 * np.sin(5 * b))
            bump = 0.16 * np.sin(3 * b + r + k[2])
            light = (x * SUN[0] - y * SUN[1]) / size
            image = dither(0.42 + 0.50 * light + bump, ROCK, 0.6)
            self.images.append(np.dstack([image, r < edge]))


class Sky:
    """Everything in the background that is painted only once."""

    def __init__(self):
        shape = TALL + 2 * EDGE, WIDE + 2 * EDGE
        self.nebula = self.paint_nebula(shape)
        self.faint = Stars(3200, 0.60, 5)
        self.bright = Stars(445, 1.45, 6)
        bands = clouds((256, 512), (2, 5, 11), 12)
        lat = np.linspace(0, 1, 256)[:, None]
        swirl = 0.5 + 0.5 * np.sin(34 * lat + 5.5 * clouds(
            (256, 512), (9, 20), 13))
        self.ground = np.clip(0.62 * bands + 0.42 * swirl - 0.02, 0, 1)
        self.worlds = [(self.ringed(), 22, 95), (self.moon(), 170, 87),
                       (self.galaxy(), 158, 135)]
        spots = [(14, 211, 5, .8), (34, 275, 3, .7), (200, 157, 3, .7),
                 (186, 119, 2, .6), (58, 83, 2, .6), (10, 153, 2.4, .7),
                 (26, 247, 2, .6), (120, 73, 1.6, .6), (70, 297, 6, 1.1),
                 (4, 293, 9, 1.4), (196, 293, 4, 1.1), (96, 81, 1.5, .6),
                 (40, 352, 4, .9), (96, 368, 2.4, .7), (188, 361, 3, .8),
                 (30, 30, 3, .7), (150, 22, 2.2, .6), (201, 46, 1.6, .6)]
        self.rocks = [Rock(*s, 30 + i) for i, s in enumerate(spots)]

    @staticmethod
    def paint_nebula(shape):
        """Two dithered clouds, violet over blue, along a diagonal."""
        more = 61                    # rows mirrored above and below
        rows = shape[0] - 2 * more
        y, x = np.mgrid[:shape[0], 0:1:shape[1] * 1j]
        y = (y - more) / (rows - 1)
        veil, blue = (
            np.pad(clouds((rows, shape[1]), scales, seed),
                   ((more, more), (0, 0)), "reflect")
            for scales, seed in (((4, 9, 22, 40), 21), ((5, 14, 34), 22)))
        band = np.exp(-((y - 0.86 + 0.80 * x) / 0.30) ** 2)
        violet = dither(band * veil ** 1.5 * 1.05, VIOLET)
        cold = dither((0.18 + 0.75 * band) * blue ** 1.8 * 0.85, BLUE)
        image = np.where((veil > blue)[..., None], violet, cold)
        return np.dstack([image, np.ones(shape)])

    @staticmethod
    def ball(R, tone, seed):
        y, x = np.mgrid[-R - 6:R + 7, -R - 6:R + 7] / R
        far = np.hypot(x, y)
        z = np.sqrt(np.clip(1 - far ** 2, 0, 1))
        sun = np.clip(x * SUN[0] - y * SUN[1] + z * SUN[2], 0, 1)
        rough = clouds(x.shape, (1.2, 2.5), seed)
        return x, y, far, dither(sun * (0.5 + 0.5 * rough), tone, 0.7)

    def moon(self):
        _, _, far, color = self.ball(9, ROCK, 41)
        return np.dstack([color * 0.72, far < 1])

    def ringed(self):
        """A far world with a thin ring, seen almost edge-on."""
        x, y, far, color = self.ball(8, PLANET, 42)
        a, b = x * 0.94 - y * 0.34, y * 0.94 + x * 0.34
        ring = np.hypot(a, b * 4.2)
        ring = (ring > 1.32) & (ring < 1.74)
        ring = ring & ((far > 1) | (b > 0))
        color = np.where(ring[..., None], AIR[3] * 0.75, color * 0.85)
        return np.dstack([color, ring | (far < 1)])

    @staticmethod
    def galaxy():
        y, x = np.mgrid[-9:10, -13:14] / 9
        a, b = x * 0.86 - y * 0.5, (y * 0.86 + x * 0.5) * 2.4
        r, k = np.hypot(a, b), np.arctan2(b, a)
        arm = 0.6 + 0.4 * np.cos(2 * k - 5.5 * r)
        light = np.exp(-2.6 * r) * arm * 1.25
        return np.dstack([dither(light, VIOLET + 0.10), light > 0.13])


BITS = "█0█1{█}<█>#7█+=█*5█[]█"        # squares and characters


# ---- the episode -----------------------------------------------------------
class Astronaut(Episode):
    title, motto = TITLE, MOTTO
    duration = 20.0
    formed = True
    rest_time = 0.0
    drift_share = 0.0            # the suit never sheds a character
    symbols = SYMBOLS + "()._:,*-/"     # whole expressions, as written
    swap = (0.985, 0.90)          # nearly every character stays code
    parts = [Part("cloth", "suit", glyph=0.040, relief=0.26),
             Part("body", "suit", glyph=0.044, relief=0.26),
             Part("helmet", "suit", glyph=0.040, relief=0.27, lift=1.05),
             Part("visor", "visor", glyph=0.026, relief=0.05),
             Part("pack", "steel", glyph=0.040, relief=0.18),
             Part("gear", "steel", glyph=0.026, relief=0.16, lift=1.05),
             Part("rings", "metal", glyph=0.023, relief=0.12, gloss=0.7),
             Part("stripes", "violet", glyph=0.022),
             Part("gloves", "steel", glyph=0.029, relief=0.22),
             Part("fingers", "steel", glyph=0.022, relief=0.22),
             Part("boots", "suit", glyph=0.033, relief=0.26),
             Part("cables", "metal", glyph=0.020, relief=0.10),
             Part("tether", "metal", glyph=0.021, relief=0.10, lift=1.1),
             Part("screen", "cyan", glyph=0.0290, lift=1.15),
             Part("lights", "cyan", single=True, chars="█"),
             Part("fragments", "cyan", single=True, chars=BITS)]
    palette = {"suit": ((0.17, 0.14, 0.38), (0.78, 0.80, 0.92),
                        (1.00, 1.00, 1.00)),
               "steel": ((0.13, 0.12, 0.32), (0.56, 0.60, 0.76),
                         (0.90, 0.93, 1.00)),
               "metal": ((0.12, 0.12, 0.26), (0.58, 0.64, 0.76),
                         (0.95, 0.98, 1.00)),
               "violet": ((0.12, 0.05, 0.28), (0.45, 0.25, 0.86),
                          (0.74, 0.58, 1.00)),
               "visor": ((0.02, 0.02, 0.10), (0.42, 0.18, 0.95),
                         (0.55, 0.95, 1.00)),
               "cyan": ((0.05, 0.20, 0.32), (0.55, 0.40, 1.00),
                        (0.50, 0.92, 1.00))}
    lights = Lights(key=tuple(SUN), key_gain=1.22, ambient=0.33,
                    rim=0.80, through=0.10, span=2.6)
    fill, glow, halo = 0.12, 0.12, 0.92

    def __init__(self):
        self.sky = Sky()
        rng = np.random.default_rng(8)
        n = self.count = 64
        a = rng.uniform(0, 2 * np.pi, n)
        far = rng.uniform(1.0, 2.0, n)
        self.home = np.stack([far * np.cos(a), 0.1 + 1.45 * far
                              * np.sin(a), rng.uniform(-2, 3.2, n)], -1)
        self.speed = rng.normal(size=(n, 3)) * 0.022
        self.spin = rng.uniform(-0.35, 0.35, n)
        self.size = rng.choice([.008, .011, .014, .018], n,
                               p=[.35, .35, .2, .1])
        chars = np.resize(list(BITS), n)
        self.size[chars != "█"] *= 2.1      # letters need more room
        self.size[60] = 0.008               # it passes over the helmet
        self.glass = None

    def cues(self):
        here = Astronaut
        return [Cue(-0.1, create_astronaut_geometry, "suit geometry"),
                Cue(2.0, here.generate_ascii_surface, "ascii surface"),
                Cue(4.0, here.render_ascii_glyphs, "lighting glyphs"),
                Cue(5.8, create_pixel_space_environment, "pixel space"),
                Cue(7.8, generate_planet, "planet turning"),
                Cue(10.2, render_stars, "stars twinkling"),
                Cue(12.2, apply_parallax, "parallax"),
                Cue(13.9, simulate_zero_gravity, "zero gravity"),
                Cue(15.9, animate_astronaut, "astronaut drifting"),
                Cue(18.0, here.update_visor_reflections, "visor light")]

    # ---- pose and picture ------------------------------------------------
    def pose(self, t):
        self.now = t
        suit = animate_astronaut(t)
        eye, _, _ = self.camera(t)
        self.update_visor_reflections(t, suit["visor"], eye)
        centre = self.home + self.speed * (t - 10)
        turn = self.spin * t + 6 * self.speed[:, 0] * 40
        side = np.stack([np.cos(turn), np.sin(turn), 0.3 * np.sin(
            turn * 1.7)], -1) * self.size[:, None]
        up = np.stack([-np.sin(turn), np.cos(turn), 0 * turn], -1)
        up = up * self.size[:, None]
        grid = [[centre + 0.1 * a * side + b * up for b in (-1, 1)]
                for a in (-1, 1)]
        suit["fragments"] = np.array(grid).transpose(2, 0, 1, 3)
        self.shapes = {k: p.shape[:3] for k, p in suit.items()}
        return suit

    def backdrop(self):
        """Pixel layers for the same instant as the suit."""
        t = self.now
        layers = create_pixel_space_environment(self.sky, t)
        return apply_parallax(layers, self.look(t), self.cell)

    def update_visor_reflections(self, t, glass, eye):
        """What the curved glass sees: a far world, a sun."""
        across = np.gradient(glass, axis=1)
        N = unit(np.cross(across, np.gradient(glass, axis=2)))
        V = unit(eye - glass)
        R = 2 * (N * V).sum(-1, keepdims=True) * N - V
        # the edge of a world we cannot see slides across
        world = unit(np.array([0.75 - 0.035 * t, -0.8, 0.1]))
        far = np.linalg.norm(R - world, axis=-1)
        limb = np.exp(-((far - 1.02) / 0.055) ** 2)
        inside = smooth(1.05, 0.95, far) * smooth(0.45, 1.0, far)
        side = R @ unit(np.array([-0.6, 0.7, 0.3]))
        haze = R @ [3.1, -2.3, 0.6] + 0.17 * t
        haze = 0.5 + 0.5 * np.sin(haze)
        glint = np.linalg.norm(R - SUN, axis=-1)
        glint = np.exp(-(glint / 0.13) ** 2)
        light = 0.16 + 0.26 * haze + 0.75 * inside
        light += 1.3 * limb * smooth(-0.8, 0.4, side)
        light += 2.0 * glint
        hue = 0.10 + 0.8 * limb + glint + 0.4 * inside
        self.glass = light, hue

    # ---- characters ------------------------------------------------------
    def births(self):
        return {k: np.full(s, -9.0) for k, s in self.shapes.items()}

    def tones(self):
        return {name: self.generate_ascii_surface(name, shape)
                for name, shape in self.shapes.items()}

    def generate_ascii_surface(self, name, shape):
        """Seams, panels and wear, as light and dark characters."""
        n, nu, nv = shape
        u = np.linspace(0, 1, nu)[None, :, None]
        v = np.linspace(0, 1, nv)[None, None, :]
        tone = np.full(shape, SHADE.get(name, 0.6))
        wear = clouds((nu, nv), (1.5, 5), len(name))
        tone += 0.30 * (wear - 0.4)
        if name in PANELS:
            columns, rows = PANELS[name]
            seam = np.abs((u * columns + 0.5) % 1 - 0.5)
            joint = np.abs((v * rows + 0.5) % 1 - 0.5)
            seam, joint = seam * nu / columns, joint * nv / rows
            near = np.minimum(seam, joint)
            tone -= 0.60 * smooth(1.1, 0.4, near)
        if name == "boots":     # every third sheet is a sole
            tone[2::3] = 0.1 + 0.5 * np.sign(np.sin(u * 150))
        if name in ("lights", "fragments"):
            tone[:] = np.arange(n)[:, None, None] * 0.37 % 1
        return tone

    def render_ascii_glyphs(self, t, gain, loose):
        """Live brightness of every character of the sculpture."""
        gain, loose = gain.copy(), loose.copy()
        glass = self.at["visor"]
        gain[glass] = self.sheen[glass]
        gain[glass & (self.rare > 0.985)] += 0.6     # stars
        loose[glass] = 0.45
        lamps = np.flatnonzero(self.at["lights"])
        blink = np.sin(1.3 * t + 2.1 * np.arange(len(lamps)))
        gain[lamps] = 0.55 + 0.75 * smooth(-0.2, 0.5, blink)
        gain[lamps[-2:]] = 1.7       # helmet lamps never blink
        loose[lamps] = 0.6
        bits = np.flatnonzero(self.at["fragments"])
        breath = 0.5 + 0.5 * np.sin(0.8 * t + 1.9 * bits)
        gain[bits] = 0.35 + 0.55 * breath
        return gain, loose

    def spread(self, text, field):
        """Values computed on the visor, read by each character."""
        flat = [field.ravel() if p.name == "visor" else
                np.zeros(int(np.prod(self.shapes[p.name])))
                for p in self.parts]
        return text.gather(np.concatenate(flat)[:, None])[:, 0]

    def tint(self, t, tone, text):
        self.at = {p.name: text.part == i
                   for i, p in enumerate(self.parts)}
        self.rare = np.sin(np.arange(text.count) * 12.9898) * 43758.5
        self.rare = self.rare % 1
        light, hue = self.glass
        self.sheen = self.spread(text, light)
        return np.where(self.at["visor"], self.spread(text, hue), tone)

    def finish(self, t, gain, loose):
        return self.render_ascii_glyphs(t, gain, loose)

    # ---- camera ----------------------------------------------------------
    @staticmethod
    def look(t):
        """Camera angles, in radians: one long, calm move."""
        k = smooth(-4.0, 24.0, t)
        return lerp(-0.13, 0.13, k), lerp(-0.03, 0.07, k)

    def camera(self, t):
        turn, high = self.look(t)
        dist = lerp(13.1, 12.3, smooth(-4, 24, t))
        aim = np.array([-0.15, -0.02, 0.0])
        way = unit(np.array([np.sin(turn), high, np.cos(turn)]))
        return aim + way * dist, aim, 0.018 * np.sin(0.2 * t)


SHADE = {"cloth": 0.72, "body": 0.74, "helmet": 0.92, "pack": 0.45,
         "gear": 0.5, "rings": 0.6, "gloves": 0.7, "fingers": 0.75,
         "boots": 0.62, "cables": 0.75, "tether": 0.6, "screen": 0.95}
PANELS = {"pack": (8, 5), "body": (4, 3), "helmet": (2, 1)}
