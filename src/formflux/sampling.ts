/**
 * Exact port of formflux/engine/sampling.py — lays lines of text over curved 3D sheets
 * using arc-length stepping, curvature packing, and row skipping.
 */

import { computeCurvature, smooth, type SheetStack } from "./math";
import type { PartSpec, RosePose } from "./rose";

export const ADVANCE = 0.66;
export const LEADING = 0.86;

function interpArray(x: number, xp: Float32Array, fp: Float32Array): number {
  const n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xp[mid] <= x) lo = mid;
    else hi = mid;
  }
  const denom = xp[hi] - xp[lo];
  const f = denom > 1e-12 ? (x - xp[lo]) / denom : 0;
  return fp[lo] + (fp[hi] - fp[lo]) * f;
}

function interpIndex(x: number, xp: Float32Array): number {
  const n = xp.length;
  if (x <= xp[0]) return 0;
  if (x >= xp[n - 1]) return n - 1;
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xp[mid] <= x) lo = mid;
    else hi = mid;
  }
  const denom = xp[hi] - xp[lo];
  const f = denom > 1e-12 ? (x - xp[lo]) / denom : 0;
  return lo + f;
}

interface GlyphChunk {
  u: number[];
  v: number[];
  scale: number[];
  row: number[];
  base: number[];
  nv: number[];
  part: number[];
}

function layTextSheet(
  data: Float32Array,
  sheetOffset: number,
  nu: number,
  nv: number,
  size: number,
  density: number,
  bendOffset: number,
  bend: Float32Array,
): { u: number[]; v: number[]; scale: number[]; row: number[] } {
  // Compute step lengths along v
  const stepMax = new Float32Array(nv - 1);
  const fit = new Float32Array(nu * nv);

  for (let u = 0; u < nu; u++) {
    let acc = 0;
    const uBase = sheetOffset + u * nv * 3;
    fit[u * nv] = 0;
    for (let v = 0; v < nv - 1; v++) {
      const i0 = uBase + v * 3;
      const i1 = i0 + 3;
      const len = Math.hypot(
        data[i1] - data[i0],
        data[i1 + 1] - data[i0 + 1],
        data[i1 + 2] - data[i0 + 2],
      );
      if (len > stepMax[v]) stepMax[v] = len;
      acc += len;
      fit[u * nv + v + 1] = acc * (density / (size * LEADING));
    }
  }

  const rise = new Float32Array(nv);
  for (let v = 0; v < nv - 1; v++) {
    rise[v + 1] = rise[v] + stepMax[v];
  }
  const totalRise = rise[nv - 1];
  const rows = Math.max(Math.floor((totalRise * density) / (size * LEADING)), 2);

  const below = new Float32Array(nu);
  const line = new Float32Array(nu * 3);
  const pack = new Float32Array(nu);
  const walk = new Float32Array(nu);
  const hereArr = new Float32Array(nu);
  const gridU = new Float32Array(nu);
  for (let u = 0; u < nu; u++) gridU[u] = u;

  const outU: number[] = [];
  const outV: number[] = [];
  const outScale: number[] = [];
  const outRow: number[] = [];

  for (let row = 0; row < rows; row++) {
    const targetH = ((row + 0.5) / rows) * totalRise;
    const v = interpIndex(targetH, rise);
    const j = Math.min(Math.floor(v), nv - 2);
    const f = v - j;

    for (let u = 0; u < nu; u++) {
      const i0 = sheetOffset + (u * nv + j) * 3;
      const i1 = i0 + 3;
      line[u * 3] = data[i0] * (1 - f) + data[i1] * f;
      line[u * 3 + 1] = data[i0 + 1] * (1 - f) + data[i1 + 1] * f;
      line[u * 3 + 2] = data[i0 + 2] * (1 - f) + data[i1 + 2] * f;
      pack[u] = density * (1 + 0.35 * smooth(2, 14, bend[bendOffset + u * nv + j]));
      hereArr[u] = fit[u * nv + j] * (1 - f) + fit[u * nv + j + 1] * f + 0.5;
    }

    walk[0] = 0;
    for (let u = 1; u < nu; u++) {
      const run = Math.hypot(
        line[u * 3] - line[(u - 1) * 3],
        line[u * 3 + 1] - line[(u - 1) * 3 + 1],
        line[u * 3 + 2] - line[(u - 1) * 3 + 2],
      );
      walk[u] = walk[u - 1] + run * (pack[u] + pack[u - 1]) * 0.5;
    }

    const totalWalk = walk[nu - 1];
    const count = Math.floor(totalWalk / (size * ADVANCE));
    if (count < 1) {
      below.set(hereArr);
      continue;
    }

    for (let c = 0; c < count; c++) {
      const at = ((c + 0.5) / count) * totalWalk;
      const u = interpIndex(at, walk);
      const room = Math.floor(interpArray(u, gridU, hereArr));
      const prev = Math.floor(interpArray(u, gridU, below));
      if (room > prev) {
        const sc = size / Math.max(interpArray(u, gridU, pack), 1e-6);
        outU.push(u);
        outV.push(v);
        outScale.push(sc);
        outRow.push(row);
      }
    }
    below.set(hereArr);
  }

  return { u: outU, v: outV, scale: outScale, row: outRow };
}

export class Typeset {
  count: number;
  scale: Float32Array;
  row: Int32Array;
  part: Uint8Array;
  column: Int32Array;
  rowStart: Int32Array;
  corner: Uint32Array; // length = count * 4
  weight: Float32Array; // length = count * 4
  birth: Float32Array;
  totalVertices: number;
  vertexOffsets: Record<PartSpec["name"], number>;

  constructor(
    parts: PartSpec[],
    rest: RosePose,
    births: Record<PartSpec["name"], Float32Array>,
  ) {
    const chunk: GlyphChunk = { u: [], v: [], scale: [], row: [], base: [], nv: [], part: [] };
    this.vertexOffsets = { petals: 0, stem: 0, leaves: 0, sepals: 0 };

    let offset = 0;
    let rowBase = 0;

    for (let pIndex = 0; pIndex < parts.length; pIndex++) {
      const spec = parts[pIndex];
      const P: SheetStack = rest[spec.name];
      this.vertexOffsets[spec.name] = offset;
      const { n, nu, nv, data } = P;
      const bend = computeCurvature(P);

      for (let k = 0; k < n; k++) {
        const laid = layTextSheet(
          data,
          k * nu * nv * 3,
          nu,
          nv,
          spec.glyph,
          spec.density,
          k * nu * nv,
          bend,
        );
        if (laid.u.length === 0) continue;
        let maxRow = 0;
        const baseK = offset + k * nu * nv;
        for (let i = 0; i < laid.u.length; i++) {
          chunk.u.push(laid.u[i]);
          chunk.v.push(laid.v[i]);
          chunk.scale.push(laid.scale[i]);
          const r = laid.row[i] + rowBase;
          chunk.row.push(r);
          if (laid.row[i] > maxRow) maxRow = laid.row[i];
          chunk.base.push(baseK);
          chunk.nv.push(nv);
          chunk.part.push(pIndex);
        }
        rowBase += maxRow + 1;
      }

      offset += n * nu * nv;
    }

    this.totalVertices = offset;
    this.count = chunk.u.length;
    this.scale = Float32Array.from(chunk.scale);
    this.row = Int32Array.from(chunk.row);
    this.part = Uint8Array.from(chunk.part);
    this.corner = new Uint32Array(this.count * 4);
    this.weight = new Float32Array(this.count * 4);

    for (let i = 0; i < this.count; i++) {
      const u = chunk.u[i];
      const v = chunk.v[i];
      const iu = Math.floor(u);
      const iv = Math.floor(v);
      const nv = chunk.nv[i];
      const c0 = chunk.base[i] + iu * nv + iv;
      const fu = u - iu;
      const fv = v - iv;
      const o = i * 4;
      this.corner[o] = c0;
      this.corner[o + 1] = c0 + 1;
      this.corner[o + 2] = c0 + nv;
      this.corner[o + 3] = c0 + nv + 1;
      this.weight[o] = (1 - fu) * (1 - fv);
      this.weight[o + 1] = (1 - fu) * fv;
      this.weight[o + 2] = fu * (1 - fv);
      this.weight[o + 3] = fu * fv;
    }

    const flatBirth = new Float32Array(this.totalVertices);
    for (const spec of parts) {
      flatBirth.set(births[spec.name], this.vertexOffsets[spec.name]);
    }
    this.birth = new Float32Array(this.count);
    this.gatherScalar(flatBirth, this.birth);

    const rowStarts: number[] = [];
    this.column = new Int32Array(this.count);
    let curStart = 0;
    for (let i = 0; i < this.count; i++) {
      if (i === 0 || this.row[i] !== this.row[i - 1]) {
        curStart = i;
        rowStarts.push(i);
      }
      this.column[i] = i - curStart;
    }
    this.rowStart = Int32Array.from(rowStarts);
  }

  gatherScalar(field: Float32Array, out: Float32Array): void {
    const { corner, weight, count } = this;
    for (let i = 0; i < count; i++) {
      const o = i * 4;
      out[i] =
        field[corner[o]] * weight[o] +
        field[corner[o + 1]] * weight[o + 1] +
        field[corner[o + 2]] * weight[o + 2] +
        field[corner[o + 3]] * weight[o + 3];
    }
  }

  gatherVec3(field: Float32Array, out: Float32Array): void {
    const { corner, weight, count } = this;
    for (let i = 0; i < count; i++) {
      const o = i * 4;
      const c0 = corner[o] * 3;
      const c1 = corner[o + 1] * 3;
      const c2 = corner[o + 2] * 3;
      const c3 = corner[o + 3] * 3;
      const w0 = weight[o];
      const w1 = weight[o + 1];
      const w2 = weight[o + 2];
      const w3 = weight[o + 3];
      const oi = i * 3;
      out[oi] = field[c0] * w0 + field[c1] * w1 + field[c2] * w2 + field[c3] * w3;
      out[oi + 1] = field[c0 + 1] * w0 + field[c1 + 1] * w1 + field[c2 + 1] * w2 + field[c3 + 1] * w3;
      out[oi + 2] = field[c0 + 2] * w0 + field[c1 + 2] * w1 + field[c2 + 2] * w2 + field[c3 + 2] * w3;
    }
  }
}
