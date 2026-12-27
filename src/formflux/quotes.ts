/**
 * Real source lines quoted from the cloned Formflux repository
 * (episodes/rose.py, engine/sampling.py, engine/particles.py, engine/renderer.py).
 * Matches engine/quotes.py & engine/timeline.py.
 */

export interface Cue {
  start: number;
  status: string;
  source: string;
  lines: string[];
}

export const DURATION = 15.0;
export const FPS = 30;
export const QUOTE_PITCH = 14;
export const QUOTE_LEFT = 112;
export const REF_WIDTH = 1080;
export const REF_HEIGHT = 1920;

export const ROSE_CUES: Cue[] = [
  {
    start: 0.0,
    status: "growing stem",
    source: "episodes/rose.py · grow_stem",
    lines: [
      "def grow_stem(t):",
      '    """A bent tube: lines of code climbing towards the flower."""',
      "    y = np.linspace(-1.95, 0.03, 90)",
      "    bend = 0.16 * np.sin(1.1 * y) + 0.012 * np.sin(0.8 * t) * y",
      "    path = np.stack([bend, y, 0.05 * np.cos(1.4 * y) - 0.05], -1)",
      "    radius = 0.040 + 0.055 * smooth(-0.22, 0.03, y)",
      "    return tube(path, radius)[None]",
    ],
  },
  {
    start: 1.3,
    status: "growing leaves",
    source: "episodes/rose.py · grow_leaves",
    lines: [
      "def grow_leaves(t):",
      '    """Serrated blades: (height, heading, length, lift) each."""',
      "    blades = np.array([[-0.78, 1.30, 0.80, 0.50],",
      "                       [-1.10, -1.25, 0.88, 0.46],",
      "                       [-1.45, 0.70, 0.62, 0.62]])",
      "    y0, heading, size, lift = blades.T[:, :, None, None]",
      "    u = np.linspace(0, 1, 70)[None, :, None]",
      "    s = np.linspace(-1, 1, 25)[None, None, :]",
      "    width = 0.27 * np.sin(np.pi * u ** 0.75) ** 0.85",
      "    width = width * (1 + 0.10 * np.abs((u * 11) % 1 - 0.5))",
      "    out = u + 0.05 * np.abs(s) * (1 - u)",
      "    up = lift * np.sin(1.9 * u) - 0.62 * u ** 2.6",
      "    up = up + 0.30 * width * np.abs(s)",
      "    up = up + 0.02 * np.sin(1.3 * t + 4 * u)",
      "    sin, cos, side = np.sin(heading), np.cos(heading), s * width",
      "    x = size * (out * sin + side * cos) + 0.16 * np.sin(1.1 * y0)",
      "    z = size * (out * cos - side * sin)",
      "    return np.stack([x, y0 + size * up, z], -1)",
    ],
  },
  {
    start: 2.8,
    status: "forming petals",
    source: "episodes/rose.py · grow_petals",
    lines: [
      "def grow_petals(bloom, t):",
      '    """Petals on a golden-angle spiral, from bud to bloom."""',
      "    k = np.linspace(0, 1, PETALS)[:, None, None]",
      "    s = np.linspace(-1, 1, 44)[None, :, None]",
      "    v = np.linspace(0, 1, 36)[None, None, :]",
      "    opening = smooth(0.0, 0.55, bloom - 0.45 * (1 - k))",
      "    lean = lerp(0.02, 0.98, k ** 1.5) * lerp(0.20, 1.0, opening)",
      "    cup = 1.45 * np.exp(-v * lerp(15.0, 4.6, k ** 0.8))",
      "    lip = smooth(0.55, 1.0, v) * lerp(0.10, 1.75, k) * opening",
      "    lip = lip * (0.55 + 0.75 * s ** 2)",
      "    shut = 0.62 * smooth(0.25, 1.0, v) * k ** 0.5 * (1 - opening)",
      "    angle = lean + (1 - lean / 1.6) * cup + lip - shut",
      "    length = lerp(0.98, 1.06, k) * (1 - 0.34 * np.abs(s) ** 2.8)",
      "    step = length / v.size",
      "    radius = np.cumsum(np.sin(angle) * step, axis=2)",
      "    height = np.cumsum(np.cos(angle) * step, axis=2)",
      "    spread = lerp(1.75, 0.80, k ** 0.7)",
      "    turn = np.arange(PETALS)[:, None, None] * GOLDEN",
      "    azimuth = turn + s * spread",
      "    ruffle = np.sin(5 * s + 9 * k + 0.9 * t) * v ** 3 * k",
      "    radius = radius * (1 + 0.07 * s) + 0.022 * ruffle",
      "    radius = radius + 0.20 * k * smooth(0, 0.3, v) * (1 - opening)",
      "    height = height + 0.030 * ruffle - 0.10 * k",
      "    return np.stack([radius * np.sin(azimuth), height, radius * np.cos(azimuth)], -1)",
    ],
  },
  {
    start: 6.0,
    status: "typesetting surface",
    source: "engine/sampling.py · lay_text",
    lines: [
      "def lay_text(sheet, size, density, bend, thin=False):",
      '    """Typeset one curved sheet; returns u, v, scale, row."""',
      "    nu, nv, _ = sheet.shape",
      "    step = np.linalg.norm(np.diff(sheet, axis=1), axis=-1)",
      "    rise = np.r_[0, np.cumsum(step.max(axis=0))]",
      "    rows = max(int(rise[-1] * density / (size * LEADING)), 2)",
      "    pack = density * (1 + 0.35 * smooth(2, 14, bend[:, j]))",
      "    run = np.linalg.norm(np.diff(line, axis=0), axis=1)",
      "    count = int(walk[-1] / (size * ADVANCE))",
      "    at = (np.arange(count) + 0.5) / count * walk[-1]",
      "    u = np.interp(at, walk, grid_u)",
      "    scale = size / np.interp(u, grid_u, pack)",
      "    keep = room > np.interp(u, grid_u, below) // 1",
    ],
  },
  {
    start: 8.0,
    status: "blooming",
    source: "episodes/rose.py · Rose.pose",
    lines: [
      "def pose(self, t):",
      '    """The whole flower at time t."""',
      "    bloom = 0.16 + 0.84 * smooth(5.6, 11.4, t)",
      "    breath = 0.012 * np.sin(1.6 * t)",
      "    sway = 0.030 * np.sin(0.9 * t)",
      '    parts = {"petals": grow_petals(bloom + breath, t),',
      '             "stem": grow_stem(t),',
      '             "leaves": grow_leaves(t),',
      '             "sepals": grow_sepals(bloom)}',
      "    for name, points in parts.items():",
      "        lever = smooth(-2.4, 0.6, points[..., 1])",
      "        points[..., 0] += sway * lever",
      "    return parts",
    ],
  },
  {
    start: 10.0,
    status: "releasing glyphs",
    source: "engine/particles.py · drift",
    lines: [
      "def drift(age, home, normal, seed, t):",
      '    """Detach characters: they peel off, rise and dissolve."""',
      "    a = np.maximum(age, 0)[:, None]",
      "    push = normal * (0.25 * a + 0.05 * a ** 2)",
      "    rise = np.array([0.0, 0.16, 0.0]) * a ** 1.5",
      "    wind = 0.10 * a * curl(home * 1.6 + seed[:, None] * 3, 0.6 * t)",
      "    alpha = smooth(3.4, 1.2, age)",
      "    return home + push + rise + wind, np.where(age > 0, alpha, 1.0)",
    ],
  },
  {
    start: 12.2,
    status: "rendering",
    source: "engine/renderer.py · Studio.render_frame",
    lines: [
      "def render_frame(self, frame):",
      '    """Python objects in, one finished image out."""',
      "    t = frame / self.timeline.fps",
      "    self.camera.look(*self.episode.camera(t))",
      "    pose = self.episode.pose(t)",
      "    letters = self.place_letters(pose, t)",
      "    self.cast_shadows(pose, t)",
      "    self.draw_sheets()",
      "    self.draw_letters(letters, t)",
      "    glow = self.bloom()",
      "    return self.composite(glow, t)",
    ],
  },
];

function smooth(a: number, b: number, x: number): number {
  const k = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return k * k * (3 - 2 * k);
}

export function cueAt(t: number): { index: number; progress: number; cue: Cue } {
  let index = 0;
  for (let i = 0; i < ROSE_CUES.length; i++) {
    if (t >= ROSE_CUES[i].start) index = i;
  }
  const start = ROSE_CUES[index].start;
  const end = index + 1 < ROSE_CUES.length ? ROSE_CUES[index + 1].start : DURATION;
  const progress = Math.min(Math.max((t - start) / (end - start), 0), 1);
  return { index, progress, cue: ROSE_CUES[index] };
}

export function typedLineAt(t: number): {
  chars: string;
  xs: number[];
  rawLine: string;
  cue: Cue;
} {
  const { progress, cue } = cueAt(Math.max(t, 0));
  const count = cue.lines.length;
  const line = Math.min(progress * 1.06, 1.0) * (count - 1);
  let n = 1 + Math.round(Math.floor(line) + smooth(0.55, 1.0, line % 1));
  n = Math.min(Math.max(n, 1), count);
  while (n > 1 && cue.lines[n - 1].replaceAll(" ", "").length < 6) {
    n -= 1;
  }
  const rawLine = cue.lines[n - 1];
  const charsList: string[] = [];
  const xs: number[] = [];
  for (let i = 0; i < rawLine.length; i++) {
    if (rawLine[i] !== " ") {
      charsList.push(rawLine[i]);
      xs.push(QUOTE_LEFT + (i + 0.5) * QUOTE_PITCH);
    }
  }
  if (charsList.length === 0) {
    return { chars: "#", xs: [QUOTE_LEFT], rawLine, cue };
  }
  return { chars: charsList.join(""), xs, rawLine, cue };
}
