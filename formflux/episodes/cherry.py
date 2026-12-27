"""FORM//FLUX OBJECT_001: a white cherry tree, alive at night."""
from types import SimpleNamespace

import numpy as np

from engine import renderer
from engine.camera import Camera
from engine.episode import Episode
from engine.geometry import Part, lerp, rotate, smooth, tubes, unit
from engine.lighting import Lights
from engine.particles import curl
from engine.timeline import Cue

GOLDEN = 2.39996
ATTACHED, FALLING, LANDED = 0, 1, 2
STEP = 1 / 30                  # simulation step, one video frame
PREROLL = 7.0                  # seconds of wind before the first frame

# how each generation forks: children, nodes, reach, first fork,
# spread (radians), wander, pull towards the sky
FORKS = [(9, 26, 1.00, 0.50, 1.02, 0.070, 0.30),
         (8, 16, 0.50, 0.26, 0.82, 0.085, 0.16),
         (6, 12, 0.54, 0.22, 0.80, 0.100, 0.02),
         (4, 8, 0.58, 0.25, 0.80, 0.110, -0.12)]
# how each generation bends: hertz, damping, radians per unit of wind
SPRINGS = [(0.22, 0.50, 0.012), (0.30, 0.26, 0.20),
           (0.48, 0.22, 0.42), (0.80, 0.18, 0.62),
           (1.30, 0.15, 0.85)]
SIDES = [44, 18, 10, 7, 5]
CLUSTERS, FLOWERS, PETALS = 2500, 5, 5
PETAL = 0.036                  # length of one petal
STARS = 640


def make_trunk():
    """An old trunk: a slow S-curve, roots and furrowed bark."""
    s = np.linspace(0, 1, 60)
    path = np.stack([0.17 * np.sin(4.4 * s) - 0.05 * s,
                     -0.10 + 1.55 * s,
                     0.07 * np.sin(2.6 * s + 0.6) - 0.04], -1)
    girth = lerp(0.150, 0.080, s ** 0.8)
    a = np.linspace(0, 2 * np.pi, SIDES[0])
    root = np.exp(-s / 0.11)[:, None]
    turn = a + 0.9 * s[:, None]
    lobes = 0.55 + 0.45 * np.sin(5 * turn) + 0.25 * np.sin(3 * a + 1)
    bark = 0.05 * np.sin(7 * turn + 5 * np.sin(6 * s)[:, None])
    bark = bark + 0.035 * np.sin(13 * turn - 9 * s[:, None])
    relief = girth[:, None] * (1 + bark + 1.55 * root * lobes)
    return SimpleNamespace(
        path=path[None], radius=girth[None], relief=relief[None],
        parent=np.array([0]), node=np.array([0]))


def fork(rng, old, count, nodes, reach, first, spread, wander, sky):
    """Every branch of one generation puts out its children."""
    n, k, _ = old.path.shape
    parent = np.repeat(np.arange(n), count)
    s = np.tile(np.linspace(first, 1, count), n)
    s = np.clip(s + rng.uniform(-0.05, 0.05, len(s)), 0, 1)
    node = np.round(s * (k - 1)).astype(int)
    # leave the parent at an angle, turning by the golden angle
    along = unit(np.gradient(old.path, axis=1))[parent, node]
    side = unit(np.cross(along, rng.normal(size=(n, 3))[parent]))
    other = np.cross(along, side)
    turn = GOLDEN * np.arange(len(s)) + rng.uniform(-0.5, 0.5, len(s))
    out = np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * other
    open_ = spread * lerp(1.15, 0.45, s) * rng.uniform(0.8, 1.2, len(s))
    heading = np.cos(open_)[:, None] * along + np.sin(open_)[:, None] * out
    # grow: the heading wanders while the light pulls it
    q = np.linspace(0, 1, nodes)[None, :, None]
    drift = np.cumsum(rng.normal(0, wander, (len(s), nodes, 3)), axis=1)
    heading = unit(heading[:, None] + drift + sky * q * [0, 1, 0])
    size = np.linalg.norm(np.diff(old.path, axis=1), axis=-1).sum(1)
    length = reach * size[parent] * lerp(1.15, 0.62, s)
    length = length * rng.uniform(0.75, 1.2, len(s))
    path = np.cumsum(heading, axis=1) - heading[:, :1]
    path = path * (length / (nodes - 1))[:, None, None]
    girth = 0.66 * old.radius[parent, node][:, None]
    return SimpleNamespace(
        path=old.path[parent, node][:, None] + path,
        radius=girth * lerp(1.0, 0.36, q[..., 0]),
        parent=parent, node=node)


def open_flowers(rng, levels):
    """Five-petal flowers in clusters along the two finest levels."""
    start = np.cumsum([0] + [v.path[..., 0].size for v in levels])
    n, k = levels[4].path.shape[:2]
    spots = [start[4] + np.arange(n) * k + k - 1,
             start[4] + rng.permutation(n * (k - 3)) // (k - 3) * k
             + rng.integers(2, k - 1, n * (k - 3)),
             start[3] + np.arange(len(levels[3].path)) * 12 + 11]
    node = np.concatenate(spots)[:CLUSTERS - len(spots[2])]
    node = np.repeat(np.r_[node, spots[2]], FLOWERS)
    # every flower faces out of its cluster
    out = unit(rng.normal(size=(len(node), 3)) + [0, 0.15, 0.1])
    heart = out * rng.uniform(0.035, 0.085, len(node))[:, None]
    side = unit(np.cross(out, rng.normal(size=out.shape)))
    a = 2 * np.pi * np.arange(PETALS) / PETALS
    ray = (np.cos(a)[None, :, None] * side[:, None]
           + np.sin(a)[None, :, None] * np.cross(out, side)[:, None])
    size = PETAL * rng.uniform(0.82, 1.14, len(node))[:, None, None]
    along = unit(ray + 0.45 * out[:, None])      # cupped petals
    across = np.cross(out[:, None], ray)
    return SimpleNamespace(
        node=np.repeat(node, PETALS),
        flower=np.repeat(np.arange(len(node)), PETALS),
        offset=(heart[:, None] + 0.66 * size * along).reshape(-1, 3),
        across=(0.36 * size * across).reshape(-1, 3),
        along=(0.46 * size * along).reshape(-1, 3))


def generate_cherry_tree(seed=17):
    """Trunk, limbs, boughs, sprigs, twigs, then the blossom."""
    rng = np.random.default_rng(seed)
    levels = [make_trunk()]
    for rule in FORKS:
        levels.append(fork(rng, levels[-1], *rule))
    for level, (hertz, damping, give) in zip(levels, SPRINGS):
        n = len(level.path)
        level.heading = unit(level.path[:, -1] - level.path[:, 0])
        level.tip = level.path[:, -1]
        side = np.cross(level.heading, [0.31, 0.2, 0.93])
        level.across = unit(side)
        # no two branches share the same rhythm
        tempo = rng.uniform(0.75, 1.3, (n, 1))
        level.rate = 2 * np.pi * hertz * tempo
        level.damping, level.give = damping, give
        level.angle, level.speed = np.zeros((2, n, 3))
    flowers = open_flowers(rng, levels)
    branches = sum(len(level.path) for level in levels)
    petals = len(flowers.node)
    return levels, flowers, branches, petals


def simulate_wind(p, t):
    """Air velocity at points p: swells, gusts and eddies."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    swell = np.sin(0.61 * t - 0.7 * x + 0.4 * z)
    gust = np.sin(1.33 * t - 1.6 * x - 0.5 * y + 1.0)
    flurry = np.sin(2.87 * t - 2.9 * x + 2.2 * z + 4.0)
    # gusts rise and die away as they cross the crown
    power = 0.5 + 0.5 * np.sin(0.52 * t - 0.6 * x - 1.9)
    blow = 0.01 + 0.13 * swell
    blow = blow + power * (0.10 + 0.15 * gust + 0.06 * flurry)
    depth = 0.10 * np.sin(0.43 * t + 0.9 * x) + 0.03 * swell
    noise = 0.028 * curl(1.7 * p, 0.8 * t)
    return np.stack([blow, 0.12 * blow, depth], -1) + noise


def ground_height(x, z):
    """Soft uneven soil, rising a little around the roots."""
    mound = 0.07 * np.exp(-(x ** 2 + z ** 2) / 0.45)
    return mound + 0.018 * np.sin(2.3 * x + 1) * np.cos(2.9 * z)


def spin_about(v, axis, angle):
    """Rodrigues rotation of vectors v."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    dot = (v * axis).sum(-1, keepdims=True)
    return v * c + np.cross(axis, v) * s + axis * dot * (1 - c)


class CherryTree(Episode):
    title = "object_001"
    duration = 20.0
    formed = True
    rest_time = 0.0
    parts = [Part("trunk", "bark", glyph=0.034, density=1.15, thin=True),
             Part("limbs", "bark", glyph=0.029, density=1.1, thin=True),
             Part("boughs", "bark", glyph=0.023, thin=True),
             Part("sprigs", "bark", glyph=0.018, thin=True),
             Part("twigs", "bark", glyph=0.015, thin=True),
             Part("blossom", "petal", single=True),
             Part("soil", "soil", glyph=0.040, density=0.75, lift=0.65),
             Part("stars", "star", single=True, chars="*+*x+*.+")]
    palette = {"bark": ((0.13, 0.11, 0.21), (0.66, 0.65, 0.76),
                        (1.00, 0.99, 1.00)),
               "petal": ((0.25, 0.22, 0.38), (0.80, 0.79, 0.90),
                         (1.00, 0.98, 0.94)),
               "soil": ((0.03, 0.03, 0.05), (0.16, 0.15, 0.22),
                        (0.30, 0.29, 0.38)),
               "star": ((0.00, 0.00, 0.00), (0.62, 0.60, 0.86),
                        (1.00, 0.98, 0.95))}
    lights = Lights(key=(-0.50, 0.95, 0.62), key_gain=0.95,
                    ambient=0.40, rim=0.45, through=0.60, span=2.7)
    light_target = (0.0, 1.6, 0.0)
    fill, glow, halo = 0.05, 0.13, 0.92

    tree = None

    def cues(self):
        here = CherryTree
        return [Cue(-0.8, generate_cherry_tree, "tree geometry"),
                Cue(3.1, simulate_wind, "wind blowing"),
                Cue(5.7, here.animate_branches, "branches swaying"),
                Cue(8.2, here.detach_petals, "petals detaching"),
                Cue(10.4, here.update_petals, "petals falling"),
                Cue(12.9, here.detect_ground_collision, "touching ground"),
                Cue(14.8, here.accumulate_fallen_petals, "carpet growing"),
                Cue(16.7, here.render_starfield, "stars twinkling"),
                Cue(18.5, renderer.Studio.render_frame, "rendering")]

    # ---- the living scene ------------------------------------------------
    def plant(self):
        """A finished tree, every petal on it, before any wind."""
        self.tree = generate_cherry_tree()
        self.levels, self.flowers, _, n = self.tree
        self.rng = rng = np.random.default_rng(3)
        self.clock = -PREROLL
        self.state = np.zeros(n, int)
        self.pos, self.vel = np.zeros((2, n, 3))
        self.age = np.zeros(n)
        self.across = self.flowers.across.copy()
        self.along = self.flowers.along.copy()
        self.spin = np.zeros(n)
        self.axis = unit(rng.normal(size=(n, 3)) * [1, 0.45, 1])
        self.whirl = rng.uniform(1.6, 4.6, n) * rng.choice([-1, 1], n)
        self.weight = rng.uniform(0.40, 0.66, n)
        self.sail = rng.uniform(0.7, 1.5, n)
        self.hang = rng.uniform(0.5, 2.6, n)      # gliding time
        self.phase = rng.uniform(0, 2 * np.pi, n)
        # how each petal will lie: nearly flat, any heading
        up = unit(rng.normal(size=(n, 3)) * [.30, 0, .26] + [0, 1, .22])
        yaw = rng.uniform(0, 2 * np.pi, n)
        ray = np.stack([np.cos(yaw), 0 * yaw, np.sin(yaw)], -1)
        side = unit(np.cross(up, ray))
        half = np.linalg.norm(self.along, axis=1)[:, None]
        self.flat_across = side * half * 0.80
        self.flat_along = np.cross(side, up) * half
        # strain a petal can take before it lets go
        self.grip = rng.exponential(165.0, n)
        self.strain = np.zeros(len(self.flowers.node) // PETALS)
        self.carpet = np.zeros((90, 90), int)
        self.stars = self.place_stars(rng)

    def advance(self, t):
        """Step the simulation up to time t; it never runs backwards."""
        if self.tree is None or t < self.clock - 1.5 * STEP:
            self.plant()
        while self.clock < t - 0.5 * STEP:
            self.clock += STEP
            self.animate_branches(STEP)
            self.detach_petals(STEP)
            self.update_petals(STEP)
            self.accumulate_fallen_petals(self.detect_ground_collision())

    def animate_branches(self, dt):
        """Damped springs: finer branches give more."""
        turns, shifts = [], []
        turn = shift = np.zeros((1, 1, 3))
        for level in self.levels:
            air = simulate_wind(level.tip, self.clock)
            push = np.cross(level.heading, air)
            aim = level.give * push
            pull = level.rate ** 2 * (aim - level.angle)
            drag = 2 * level.damping * level.rate
            pull = pull - drag * level.speed
            level.speed += pull * dt
            level.angle += level.speed * dt
            # carried by the parent, then bending by itself
            fork = level.parent, level.node
            root = turn[fork][:, None]
            base = shift[fork][:, None]
            s = np.linspace(0, 1, level.path.shape[1])
            bend = level.angle[:, None] * s[:, None] ** 1.4
            turn = root + bend
            bone = np.diff(level.path, axis=1,
                           prepend=level.path[:, :1])
            step = np.cross(turn, bone)
            shift = base + np.cumsum(step, axis=1)
            level.moved = level.path + shift
            turns.append(turn.reshape(-1, 3))
            shifts.append(level.moved.reshape(-1, 3))
        self.turn = np.concatenate(turns)
        self.node = np.concatenate(shifts)

    def hold(self, i):
        """Where the petals i sit while their flower holds them."""
        f = self.flowers
        node, home = f.node[i], f.flower[i]
        flutter = 0.10 * np.sin(5.1 * self.clock * self.sail[home]
                                + self.phase[home])
        turn = self.turn[node] * 1.5
        turn[:, 0] += flutter * 0.6
        turn[:, 2] += flutter
        bend = [v + np.cross(turn, v)
                for v in (f.offset[i], f.across[i], f.along[i])]
        return self.node[node] + bend[0], bend[1], bend[2]

    def detach_petals(self, dt):
        """Wind wears each flower until some petals let go."""
        home = self.node[self.flowers.node[::PETALS]]
        air = simulate_wind(home, self.clock)
        air = np.linalg.norm(air, axis=1)
        self.strain += (air / 0.20) ** 2 * dt
        worn = np.repeat(self.strain, PETALS) > self.grip
        worn = worn & (self.state == ATTACHED)
        free = np.flatnonzero(worn)
        place, across, along = self.hold(free)
        self.pos[free] = place
        self.across[free] = across
        self.along[free] = along
        self.vel[free] = 0.5 * simulate_wind(place, self.clock)
        self.state[free] = FALLING
        on_tree = int((self.state == ATTACHED).sum())
        return on_tree

    def update_petals(self, dt):
        """Gravity, drag, wind and tumbling, petal by petal."""
        i = np.flatnonzero(self.state == FALLING)
        self.age[i] += dt
        age, phase = self.age[i], self.phase[i]
        self.spin[i] += self.whirl[i] * smooth(0, 1.2, age) * dt
        # a petal lying flat on the air sinks more slowly
        flat = 1 - 0.45 * np.cos(self.spin[i]) ** 2
        glide = smooth(-0.2, self.hang[i], age)
        fall = self.weight[i] * flat * glide
        wind = simulate_wind(self.pos[i], self.clock)
        aim = wind * self.sail[i][:, None]
        aim[:, 0] += 0.13 * np.sin(1.9 * age + phase)
        aim[:, 1] -= fall
        aim[:, 2] += 0.11 * np.cos(1.5 * age + phase)
        aim[:, 2] -= np.maximum(self.pos[i, 2] - 0.95, 0)
        self.vel[i] += (aim - self.vel[i]) * min(dt / 0.28, 1)
        self.pos[i] += self.vel[i] * dt
        in_air = len(i)
        return in_air

    def floor(self, i):
        """Soil plus the petals already lying there."""
        x, _, z = self.pos[i].T
        cell = np.clip(np.stack([x, z]) * 15 + 45, 0, 89).astype(int)
        pile = np.minimum(self.carpet[cell[0], cell[1]], 12)
        return ground_height(x, z) + 0.014 + 0.003 * pile, cell

    def detect_ground_collision(self):
        """Which petals reached the soil during this step?"""
        i = np.flatnonzero(self.state == FALLING)
        # slide around the trunk and its roots
        x, y, z = self.pos[i].T
        trunk = self.levels[0].moved[0]
        x = x - np.interp(y, trunk[:, 1], trunk[:, 0])
        z = z - np.interp(y, trunk[:, 1], trunk[:, 2])
        bark = 0.15 + 0.23 * np.exp(-np.maximum(y, 0) / 0.13)
        away = np.maximum(np.hypot(x, z), 1e-4)
        inside = np.where(y < 1.2, bark - away, 0)
        push = np.clip(inside, 0, 0.018) / away
        self.pos[i, 0] += x * push
        self.pos[i, 2] += z * push
        height, _ = self.floor(i)
        hit = i[self.pos[i, 1] <= height]
        return hit

    def accumulate_fallen_petals(self, hit):
        """A landed petal stays exactly where it fell, forever."""
        height, cell = self.floor(hit)
        self.pos[hit, 1] = height
        self.vel[hit] = 0
        self.across[hit] = self.flat_across[hit]
        self.along[hit] = self.flat_along[hit]
        self.state[hit] = LANDED
        np.add.at(self.carpet, tuple(cell), 1)

    def petals_now(self):
        """Centre and two half axes of every petal, in any state."""
        held = np.flatnonzero(self.state == ATTACHED)
        air = np.flatnonzero(self.state == FALLING)
        pos, across, along = (self.pos.copy(), self.across.copy(),
                              self.along.copy())
        pos[held], across[held], along[held] = self.hold(held)
        for half, flat in ((across, self.flat_across),
                           (along, self.flat_along)):
            v = spin_about(half[air], self.axis[air], self.spin[air])
            size = np.linalg.norm(v, axis=1, keepdims=True)
            # settle flat over the last few centimetres
            low = self.pos[air, 1] - self.floor(air)[0]
            k = smooth(0.16, 0.0, low)[:, None]
            half[air] = unit(lerp(v, flat[air], k)) * size
        return pos, across, along

    # ---- sky and soil ----------------------------------------------------
    def place_stars(self, rng):
        """Stars scattered in depth behind the whole picture."""
        lens = Camera(1080, 1920, 960, self.fov)
        lens.look(*self.camera(self.duration / 2))
        x = rng.uniform(-60, 1140, STARS)
        y = 1317 * rng.uniform(0, 1, STARS) ** 1.15
        depth = rng.uniform(17, 30, STARS)
        size = (4.5 + 9 * rng.random(STARS) ** 5) / lens.focal * depth
        self.glimmer = SimpleNamespace(
            rate=rng.uniform(0.5, 2.4, STARS),
            phase=rng.uniform(0, 2 * np.pi, STARS),
            level=0.20 + 0.95 * rng.random(STARS) ** 3.2,
            haze=smooth(1317, 947, y))
        half = size[:, None] / 2
        across, along = half * lens.right, half * lens.up
        return self.sheets(lens.unproject(x, y, depth), across, along)

    def render_starfield(self, t):
        """Brightness of each star: slow, independent twinkling."""
        star = self.glimmer
        slow = np.sin(star.rate * t + star.phase)
        fast = np.sin(2.7 * star.rate * t + 5 * star.phase)
        twinkle = 0.68 + 0.24 * slow + 0.08 * fast
        shine = star.level * twinkle * star.haze
        return shine

    @staticmethod
    def sheets(pos, across, along):
        """Tiny square sheets, one per character."""
        row = np.stack([pos - across, pos + across], 1)[:, :, None]
        return row + np.stack([-along, along], 1)[:, None]

    def make_soil(self):
        """Rings of dim text around the trunk."""
        a = np.linspace(0, 2 * np.pi, 180)[:, None]
        reach = np.linspace(0.08, 1.0, 60)[None, :]
        x = 2.5 * reach * np.sin(a)
        z = 2.1 * reach * np.cos(a)
        return np.stack([x, ground_height(x, z), z], -1)[None]

    # ---- what the engine asks for ----------------------------------------
    def pose(self, t):
        self.advance(t)
        pose = {"blossom": self.sheets(*self.petals_now()),
                "soil": self.make_soil(), "stars": self.stars}
        names = ["trunk", "limbs", "boughs", "sprigs", "twigs"]
        for name, level, sides in zip(names, self.levels, SIDES):
            girth = getattr(level, "relief", level.radius)
            pose[name] = tubes(level.moved, girth, sides, level.across)
        return pose

    def births(self):
        """Everything exists long before the first frame."""
        return {name: np.full(p.shape[:3], -60.0)
                for name, p in self.pose(0.0).items()}

    def tones(self):
        pose = self.pose(0.0)
        rng = np.random.default_rng(5)
        tones = {}
        for name in ("trunk", "limbs", "boughs", "sprigs", "twigs"):
            y = pose[name][..., 1]
            tones[name] = 0.35 + 0.30 * smooth(0.2, 2.5, y)
        # ivory in front and on top, silver-violet deep in the crown
        p = pose["blossom"]
        tone = 0.50 + 0.28 * p[..., 2] + 0.14 * (p[..., 1] - 1.9)
        tone = tone + rng.uniform(-0.16, 0.16, (len(p), 1, 1))
        tones["blossom"] = np.clip(tone, 0, 1)
        s = pose["soil"]
        far = np.hypot(s[..., 0] / 2.3, (s[..., 2] - 0.1) / 1.9)
        tones["soil"] = 0.4 - 1.4 * smooth(0.25, 1.0, far)
        hue = rng.random((STARS, 1, 1)) ** 0.6
        tones["stars"] = hue + np.zeros((STARS, 2, 2))
        return tones

    def camera(self, t):
        """Almost still: a few degrees of arc and a slow breath in."""
        k = 0.5 - 0.5 * np.cos(np.pi * t / self.duration)
        turn, dist = lerp(-0.045, 0.045, k), lerp(13.1, 12.7, k)
        way = rotate(np.array([0, np.sin(0.165), np.cos(0.165)]),
                     "y", turn)
        aim = np.array([-0.31, 1.54, 0.0])
        return aim + way * dist, aim, 0.0

    def finish(self, t, gain, loose):
        """Stars shine by themselves; airborne petals catch light."""
        part = self.part_of
        gain, loose = gain.copy(), loose.copy()
        petal = np.flatnonzero(part == 5)
        free = smooth(0, 0.6, self.age) * (self.state != ATTACHED)
        gain[petal] = 1 + 0.22 * free
        loose[petal] = 0.40 * free
        star = np.flatnonzero(part == 7)
        gain[star] = self.render_starfield(t)
        loose[star] = 0.97
        return gain, loose

    def releases(self, text, rng):
        """The engine's dissolve is never used here."""
        self.part_of = text.part
        return np.full(text.count, np.inf)
