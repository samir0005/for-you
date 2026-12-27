/**
 * Exact port of formflux/episodes/rose.py — a rose typed petal by petal
 * on a golden-angle spiral.
 */

import { cross3, lerp, makeStack, smooth, unit3, type SheetStack, type Vec3 } from "./math";

export const PETALS = 42;
export const PETAL_S = 44;
export const PETAL_V = 36;
export const STEM_U = 90;
export const STEM_SIDES = 18;
export const LEAF_COUNT = 3;
export const LEAF_U = 70;
export const LEAF_S = 25;
export const SEPAL_COUNT = 5;
export const SEPAL_U = 30;
export const SEPAL_S = 11;

export const GOLDEN = Math.PI * (3 - Math.sqrt(5));
export const REST_TIME = 11.0;

export interface PartSpec {
  name: "petals" | "stem" | "leaves" | "sepals";
  material: "petal" | "leaf";
  glyph: number;
  density: number;
  lift: number;
  gloss: number;
  relief: number;
}

export const ROSE_PARTS: PartSpec[] = [
  { name: "petals", material: "petal", glyph: 0.031, density: 1.0, lift: 1.0, gloss: 0.0, relief: 0.0 },
  { name: "stem", material: "leaf", glyph: 0.030, density: 1.0, lift: 1.5, gloss: 0.0, relief: 0.0 },
  { name: "leaves", material: "leaf", glyph: 0.031, density: 1.0, lift: 1.0, gloss: 0.0, relief: 0.0 },
  { name: "sepals", material: "leaf", glyph: 0.027, density: 1.0, lift: 1.0, gloss: 0.0, relief: 0.0 },
];

export type ColorTuple = [number, number, number];
export interface RosePalette {
  id: string;
  label: string;
  petal: [ColorTuple, ColorTuple, ColorTuple];
  leaf: [ColorTuple, ColorTuple, ColorTuple];
  swatch: string;
}

/** First palette matches episodes/rose.py verbatim. */
export const ROSE_PALETTES: RosePalette[] = [
  {
    id: "formflux",
    label: "Formflux",
    petal: [
      [0.30, 0.00, 0.09],
      [1.00, 0.02, 0.33],
      [1.00, 0.47, 0.75],
    ],
    leaf: [
      [0.00, 0.10, 0.07],
      [0.02, 0.30, 0.17],
      [0.16, 0.56, 0.36],
    ],
    swatch: "#ff2d78",
  },
  {
    id: "velvet",
    label: "Velvet Ruby",
    petal: [
      [0.24, 0.00, 0.03],
      [0.92, 0.04, 0.12],
      [1.00, 0.38, 0.32],
    ],
    leaf: [
      [0.01, 0.09, 0.05],
      [0.04, 0.25, 0.13],
      [0.20, 0.49, 0.28],
    ],
    swatch: "#e51b32",
  },
  {
    id: "ivory",
    label: "Ivory Pearl",
    petal: [
      [0.26, 0.20, 0.22],
      [0.86, 0.74, 0.72],
      [1.00, 0.96, 0.93],
    ],
    leaf: [
      [0.02, 0.09, 0.08],
      [0.10, 0.27, 0.21],
      [0.34, 0.52, 0.44],
    ],
    swatch: "#e8d5cf",
  },
  {
    id: "noir",
    label: "Dusk Violet",
    petal: [
      [0.16, 0.03, 0.26],
      [0.64, 0.18, 0.86],
      [0.94, 0.64, 1.00],
    ],
    leaf: [
      [0.01, 0.09, 0.10],
      [0.04, 0.24, 0.24],
      [0.22, 0.52, 0.48],
    ],
    swatch: "#a83fe0",
  },
];

export const ROSE_LIGHTS = {
  key: [-0.50, 0.95, 0.70] as Vec3,
  keyGain: 1.05,
  ambient: 0.42,
  rim: 0.55,
  through: 0.30,
  span: 2.6,
  target: [0.0, -0.3, 0.0] as Vec3,
};

export interface RosePose {
  petals: SheetStack;
  stem: SheetStack;
  leaves: SheetStack;
  sepals: SheetStack;
}

export function createRosePoseBuffers(): RosePose {
  return {
    petals: makeStack(PETALS, PETAL_S, PETAL_V),
    stem: makeStack(1, STEM_U, STEM_SIDES),
    leaves: makeStack(LEAF_COUNT, LEAF_U, LEAF_S),
    sepals: makeStack(SEPAL_COUNT, SEPAL_U, SEPAL_S),
  };
}

// Precomputed stem path buffer for zero-GC tube sweep
const stemPath = new Float32Array(STEM_U * 3);
const stemRadius = new Float32Array(STEM_U);
const stemTangent = new Float32Array(STEM_U * 3);
const cosSides = new Float32Array(STEM_SIDES);
const sinSides = new Float32Array(STEM_SIDES);
for (let j = 0; j < STEM_SIDES; j++) {
  const a = (j / (STEM_SIDES - 1)) * 2 * Math.PI;
  cosSides[j] = Math.cos(a);
  sinSides[j] = Math.sin(a);
}

const LEAF_BLADES: [number, number, number, number][] = [
  [-0.78, 1.30, 0.80, 0.50],
  [-1.10, -1.25, 0.88, 0.46],
  [-1.45, 0.70, 0.62, 0.62],
];

export function growPetals(bloom: number, t: number, target: SheetStack): SheetStack {
  const out = target.data;
  const invSize = 1.0 / PETAL_V;
  const sw = 0.030 * Math.sin(0.9 * t);

  for (let p = 0; p < PETALS; p++) {
    const k = p / (PETALS - 1);
    const opening = smooth(0.0, 0.55, bloom - 0.45 * (1 - k));
    const lean = lerp(0.02, 0.98, Math.pow(k, 1.5)) * lerp(0.20, 1.0, opening);
    const cupExp = lerp(15.0, 4.6, Math.pow(k, 0.8));
    const lipBase = lerp(0.10, 1.75, k) * opening;
    const sqrtK = Math.sqrt(k);
    const spread = lerp(1.75, 0.80, Math.pow(k, 0.7));
    const turn = p * GOLDEN;
    const kBase = p * PETAL_S * PETAL_V * 3;
    const lenBase = lerp(0.98, 1.06, k);

    for (let si = 0; si < PETAL_S; si++) {
      const s = -1 + (2 * si) / (PETAL_S - 1);
      const absS = Math.abs(s);
      const length = lenBase * (1 - 0.34 * Math.pow(absS, 2.8));
      const step = length * invSize;
      const azimuth = turn + s * spread;
      const sinA = Math.sin(azimuth);
      const cosA = Math.cos(azimuth);
      const lipS = lipBase * (0.55 + 0.75 * s * s);
      const ruffPhase = 5 * s + 9 * k + 0.9 * t;
      const ruffAmp = Math.sin(ruffPhase) * k;
      const rFactor = 1 + 0.07 * s;
      const sBase = kBase + si * PETAL_V * 3;

      let radiusAcc = 0;
      let heightAcc = 0;
      for (let vi = 0; vi < PETAL_V; vi++) {
        const v = vi / (PETAL_V - 1);
        const cup = 1.45 * Math.exp(-v * cupExp);
        const lip = smooth(0.55, 1.0, v) * lipS;
        const shut = 0.62 * smooth(0.25, 1.0, v) * sqrtK * (1 - opening);
        const angle = lean + (1 - lean / 1.6) * cup + lip - shut;
        radiusAcc += Math.sin(angle) * step;
        heightAcc += Math.cos(angle) * step;

        const ruffle = ruffAmp * v * v * v;
        const rad = radiusAcc * rFactor + 0.022 * ruffle + 0.20 * k * smooth(0, 0.3, v) * (1 - opening);
        const h = heightAcc + 0.030 * ruffle - 0.10 * k;
        const lever = smooth(-2.4, 0.6, h);

        const idx = sBase + vi * 3;
        out[idx] = rad * sinA + sw * lever;
        out[idx + 1] = h;
        out[idx + 2] = rad * cosA;
      }
    }
  }
  return target;
}

export function growStem(t: number, target: SheetStack): SheetStack {
  const sw = 0.030 * Math.sin(0.9 * t);
  for (let i = 0; i < STEM_U; i++) {
    const y = lerp(-1.95, 0.03, i / (STEM_U - 1));
    const bend = 0.16 * Math.sin(1.1 * y) + 0.012 * Math.sin(0.8 * t) * y;
    const z = 0.05 * Math.cos(1.4 * y) - 0.05;
    stemPath[i * 3] = bend;
    stemPath[i * 3 + 1] = y;
    stemPath[i * 3 + 2] = z;
    stemRadius[i] = 0.040 + 0.055 * smooth(-0.22, 0.03, y);
  }

  for (let i = 0; i < STEM_U; i++) {
    const i0 = i > 0 ? i - 1 : 0;
    const i1 = i < STEM_U - 1 ? i + 1 : STEM_U - 1;
    const sc = i > 0 && i < STEM_U - 1 ? 0.5 : 1.0;
    const tx = (stemPath[i1 * 3] - stemPath[i0 * 3]) * sc;
    const ty = (stemPath[i1 * 3 + 1] - stemPath[i0 * 3 + 1]) * sc;
    const tz = (stemPath[i1 * 3 + 2] - stemPath[i0 * 3 + 2]) * sc;
    const u = unit3(tx, ty, tz);
    stemTangent[i * 3] = u[0];
    stemTangent[i * 3 + 1] = u[1];
    stemTangent[i * 3 + 2] = u[2];
  }

  const out = target.data;
  for (let i = 0; i < STEM_U; i++) {
    const tan: Vec3 = [stemTangent[i * 3], stemTangent[i * 3 + 1], stemTangent[i * 3 + 2]];
    const helper: Vec3 = Math.abs(tan[0]) > 0.9 ? [0, 1, 0] : [1, 0, 0];
    const side = unit3(...cross3(tan, helper));
    const other = cross3(tan, side);
    const px = stemPath[i * 3];
    const py = stemPath[i * 3 + 1];
    const pz = stemPath[i * 3 + 2];
    const r = stemRadius[i];

    for (let j = 0; j < STEM_SIDES; j++) {
      const c = cosSides[j];
      const s = sinSides[j];
      const x = px + r * (c * side[0] + s * other[0]);
      const y = py + r * (c * side[1] + s * other[1]);
      const z = pz + r * (c * side[2] + s * other[2]);
      const lever = smooth(-2.4, 0.6, y);
      const idx = (i * STEM_SIDES + j) * 3;
      out[idx] = x + sw * lever;
      out[idx + 1] = y;
      out[idx + 2] = z;
    }
  }
  return target;
}

export function growLeaves(t: number, target: SheetStack): SheetStack {
  const out = target.data;
  const sw = 0.030 * Math.sin(0.9 * t);

  for (let b = 0; b < LEAF_COUNT; b++) {
    const [y0, heading, size, lift] = LEAF_BLADES[b];
    const sinH = Math.sin(heading);
    const cosH = Math.cos(heading);
    const stemOffsetX = 0.16 * Math.sin(1.1 * y0);
    const bBase = b * LEAF_U * LEAF_S * 3;

    for (let ui = 0; ui < LEAF_U; ui++) {
      const u = ui / (LEAF_U - 1);
      let width = 0.27 * Math.pow(Math.sin(Math.PI * Math.pow(u, 0.75)), 0.85);
      const tooth = ((u * 11) % 1) - 0.5;
      width *= 1 + 0.10 * Math.abs(tooth);
      const upBase = lift * Math.sin(1.9 * u) - 0.62 * Math.pow(u, 2.6) + 0.02 * Math.sin(1.3 * t + 4 * u);
      const uBase = bBase + ui * LEAF_S * 3;

      for (let si = 0; si < LEAF_S; si++) {
        const s = -1 + (2 * si) / (LEAF_S - 1);
        const absS = Math.abs(s);
        const outCoord = u + 0.05 * absS * (1 - u);
        const up = upBase + 0.30 * width * absS;
        const side = s * width;
        const x = size * (outCoord * sinH + side * cosH) + stemOffsetX;
        const y = y0 + size * up;
        const z = size * (outCoord * cosH - side * sinH);
        const lever = smooth(-2.4, 0.6, y);
        const idx = uBase + si * 3;
        out[idx] = x + sw * lever;
        out[idx + 1] = y;
        out[idx + 2] = z;
      }
    }
  }
  return target;
}

export function growSepals(bloom: number, t: number, target: SheetStack): SheetStack {
  const out = target.data;
  const sw = 0.030 * Math.sin(0.9 * t);
  const rScale = lerp(0.75, 1.0, bloom);

  for (let p = 0; p < SEPAL_COUNT; p++) {
    const a = (p * 2 * Math.PI) / 5 + 0.3;
    const sinA = Math.sin(a);
    const cosA = Math.cos(a);
    const pBase = p * SEPAL_U * SEPAL_S * 3;

    for (let ui = 0; ui < SEPAL_U; ui++) {
      const u = ui / (SEPAL_U - 1);
      const width = 0.15 * Math.pow(Math.sin(Math.PI * (0.16 + 0.84 * u)), 0.9);
      const r = 0.06 + 0.50 * u * rScale;
      const y = -0.08 - 0.10 * Math.sin(Math.PI * u) - 0.22 * u * u * bloom;
      const lever = smooth(-2.4, 0.6, y);
      const uBase = pBase + ui * SEPAL_S * 3;

      for (let si = 0; si < SEPAL_S; si++) {
        const s = -1 + (2 * si) / (SEPAL_S - 1);
        const idx = uBase + si * 3;
        out[idx] = r * sinA + s * width * cosA + sw * lever;
        out[idx + 1] = y;
        out[idx + 2] = r * cosA - s * width * sinA;
      }
    }
  }
  return target;
}

export function poseRose(t: number, target: RosePose): RosePose {
  const bloom = 0.16 + 0.84 * smooth(5.6, 11.4, t);
  const breath = 0.012 * Math.sin(1.6 * t);
  growPetals(bloom + breath, t, target.petals);
  growStem(t, target.stem);
  growLeaves(t, target.leaves);
  growSepals(bloom, t, target.sepals);
  return target;
}

export function computeBirths(): Record<PartSpec["name"], Float32Array> {
  const petals = new Float32Array(PETALS * PETAL_S * PETAL_V);
  for (let p = 0; p < PETALS; p++) {
    const k = p / (PETALS - 1);
    const kp = 1.9 + 3.3 * Math.pow(k, 0.9);
    for (let si = 0; si < PETAL_S; si++) {
      const s = -1 + (2 * si) / (PETAL_S - 1);
      const sp = 0.15 * Math.abs(s);
      for (let vi = 0; vi < PETAL_V; vi++) {
        const v = vi / (PETAL_V - 1);
        petals[(p * PETAL_S + si) * PETAL_V + vi] = kp + 0.9 * v + sp;
      }
    }
  }

  const stem = new Float32Array(STEM_U * STEM_SIDES);
  for (let u = 0; u < STEM_U; u++) {
    const val = -1.1 + 1.7 * (u / (STEM_U - 1));
    for (let s = 0; s < STEM_SIDES; s++) stem[u * STEM_SIDES + s] = val;
  }

  const leafStarts = [1.2, 0.9, 0.6];
  const leaves = new Float32Array(LEAF_COUNT * LEAF_U * LEAF_S);
  for (let b = 0; b < LEAF_COUNT; b++) {
    const start = leafStarts[b];
    for (let u = 0; u < LEAF_U; u++) {
      const val = start + 1.2 * (u / (LEAF_U - 1));
      for (let s = 0; s < LEAF_S; s++) {
        leaves[(b * LEAF_U + u) * LEAF_S + s] = val;
      }
    }
  }

  const sepals = new Float32Array(SEPAL_COUNT * SEPAL_U * SEPAL_S);
  for (let p = 0; p < SEPAL_COUNT; p++) {
    for (let u = 0; u < SEPAL_U; u++) {
      const val = 1.7 + 0.8 * (u / (SEPAL_U - 1));
      for (let s = 0; s < SEPAL_S; s++) {
        sepals[(p * SEPAL_U + u) * SEPAL_S + s] = val;
      }
    }
  }

  return { petals, stem, leaves, sepals };
}

export function computeTones(): Record<PartSpec["name"], Float32Array> {
  const petals = new Float32Array(PETALS * PETAL_S * PETAL_V);
  for (let p = 0; p < PETALS; p++) {
    const k = p / (PETALS - 1);
    for (let si = 0; si < PETAL_S; si++) {
      const s = -1 + (2 * si) / (PETAL_S - 1);
      const sRim = 0.5 * smooth(0.75, 1.0, Math.abs(s));
      for (let vi = 0; vi < PETAL_V; vi++) {
        const v = vi / (PETAL_V - 1);
        const rim = smooth(0.80, 1.0, v) + sRim;
        const val = 0.06 + 0.62 * k * v + 0.55 * rim;
        petals[(p * PETAL_S + si) * PETAL_V + vi] = Math.min(Math.max(val, 0), 1);
      }
    }
  }

  const stem = new Float32Array(STEM_U * STEM_SIDES);
  stem.fill(0.25);

  const leaves = new Float32Array(LEAF_COUNT * LEAF_U * LEAF_S);
  for (let b = 0; b < LEAF_COUNT; b++) {
    for (let u = 0; u < LEAF_U; u++) {
      for (let s = 0; s < LEAF_S; s++) {
        const edge = Math.abs(-1 + (2 * s) / (LEAF_S - 1));
        const vein = smooth(0.12, 0.0, edge) + 0.5 * smooth(0.8, 1.0, edge);
        leaves[(b * LEAF_U + u) * LEAF_S + s] = Math.min(Math.max(0.15 + vein, 0), 1);
      }
    }
  }

  const sepals = new Float32Array(SEPAL_COUNT * SEPAL_U * SEPAL_S);
  sepals.fill(0.35);

  return { petals, stem, leaves, sepals };
}

export function roseCamera(t: number): { eye: Vec3; target: Vec3; roll: number } {
  const turn = -0.55 + 1.05 * smooth(-3, 16, t) + 0.10 * Math.sin(0.4 * t);
  const rise = lerp(0.12, 0.50, smooth(3.0, 11.0, t));
  let dist = lerp(8.6, 9.4, smooth(0.5, 4.5, t));
  dist = lerp(dist, 9.5, smooth(6.0, 12.5, t));
  let aimY = lerp(-0.70, -0.22, smooth(0.6, 3.2, t));
  aimY = lerp(aimY, -0.36, smooth(6.0, 12.0, t));
  const aim: Vec3 = [0, aimY, 0];
  const way = unit3(Math.sin(turn), Math.tan(rise), Math.cos(turn));
  return {
    eye: [aim[0] + way[0] * dist, aim[1] + way[1] * dist, aim[2] + way[2] * dist],
    target: aim,
    roll: 0,
  };
}
