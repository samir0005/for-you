/**
 * Vector, matrix, camera, lighting, and sheet-stack math helpers
 * ported directly from formflux/engine/geometry.py, camera.py, and lighting.py.
 */

export type Vec3 = [number, number, number];

export function lerp(a: number, b: number, k: number): number {
  return a + (b - a) * k;
}

export function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

export function smooth(a: number, b: number, x: number): number {
  const k = clamp((x - a) / (b - a), 0, 1);
  return k * k * (3 - 2 * k);
}

export function unit3(x: number, y: number, z: number): Vec3 {
  const len = Math.max(Math.hypot(x, y, z), 1e-9);
  return [x / len, y / len, z / len];
}

export function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

/** Deterministic PRNG matching repeatable glyph layout across loads. */
export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SheetStack {
  n: number;
  nu: number;
  nv: number;
  data: Float32Array; // length = n * nu * nv * 3
}

export function makeStack(n: number, nu: number, nv: number, target?: Float32Array): SheetStack {
  const len = n * nu * nv * 3;
  const data = target && target.length === len ? target : new Float32Array(len);
  return { n, nu, nv, data };
}

/** Compute per-vertex unit tangent (along u) and unit normal (du x dv) into target arrays. */
export function computeFrames(
  P: SheetStack,
  T: Float32Array,
  N: Float32Array,
  offsetFloats = 0,
): void {
  const { n, nu, nv, data } = P;
  const strideV = 3;
  const strideU = nv * 3;
  const strideN = nu * nv * 3;

  for (let k = 0; k < n; k++) {
    const baseK = k * strideN;
    for (let u = 0; u < nu; u++) {
      const uPrev = u > 0 ? u - 1 : 0;
      const uNext = u < nu - 1 ? u + 1 : nu - 1;
      const uScale = u > 0 && u < nu - 1 ? 0.5 : 1.0;

      for (let v = 0; v < nv; v++) {
        const vPrev = v > 0 ? v - 1 : 0;
        const vNext = v < nv - 1 ? v + 1 : nv - 1;
        const vScale = v > 0 && v < nv - 1 ? 0.5 : 1.0;

        const iUp = baseK + uPrev * strideU + v * strideV;
        const iUn = baseK + uNext * strideU + v * strideV;
        const dux = (data[iUn] - data[iUp]) * uScale;
        const duy = (data[iUn + 1] - data[iUp + 1]) * uScale;
        const duz = (data[iUn + 2] - data[iUp + 2]) * uScale;

        const iVp = baseK + u * strideU + vPrev * strideV;
        const iVn = baseK + u * strideU + vNext * strideV;
        const dvx = (data[iVn] - data[iVp]) * vScale;
        const dvy = (data[iVn + 1] - data[iVp + 1]) * vScale;
        const dvz = (data[iVn + 2] - data[iVp + 2]) * vScale;

        const out = offsetFloats + baseK + u * strideU + v * strideV;

        const duLen = Math.max(Math.hypot(dux, duy, duz), 1e-9);
        T[out] = dux / duLen;
        T[out + 1] = duy / duLen;
        T[out + 2] = duz / duLen;

        const nx = duy * dvz - duz * dvy;
        const ny = duz * dvx - dux * dvz;
        const nz = dux * dvy - duy * dvx;
        const nLen = Math.max(Math.hypot(nx, ny, nz), 1e-9);
        N[out] = nx / nLen;
        N[out + 1] = ny / nLen;
        N[out + 2] = nz / nLen;
      }
    }
  }
}

/** Curvature estimator matching engine/geometry.py curvature(P). */
export function computeCurvature(P: SheetStack): Float32Array {
  const { n, nu, nv, data } = P;
  const total = n * nu * nv;
  const T = new Float32Array(total * 3);
  const N = new Float32Array(total * 3);
  computeFrames(P, T, N, 0);

  const bend = new Float32Array(total);
  const strideU = nv * 3;
  const strideN = nu * nv * 3;

  for (let k = 0; k < n; k++) {
    const baseK = k * strideN;
    const baseV = k * nu * nv;
    for (let u = 0; u < nu; u++) {
      const uPrev = u > 0 ? u - 1 : 0;
      const uNext = u < nu - 1 ? u + 1 : nu - 1;
      const uScale = u > 0 && u < nu - 1 ? 0.5 : 1.0;

      for (let v = 0; v < nv; v++) {
        const vPrev = v > 0 ? v - 1 : 0;
        const vNext = v < nv - 1 ? v + 1 : nv - 1;
        const vScale = v > 0 && v < nv - 1 ? 0.5 : 1.0;

        // axis 1 (u)
        const iu0 = baseK + uPrev * strideU + v * 3;
        const iu1 = baseK + uNext * strideU + v * 3;
        const dnu =
          Math.hypot(N[iu1] - N[iu0], N[iu1 + 1] - N[iu0 + 1], N[iu1 + 2] - N[iu0 + 2]) *
          uScale;
        const dpu =
          Math.hypot(
            data[iu1] - data[iu0],
            data[iu1 + 1] - data[iu0 + 1],
            data[iu1 + 2] - data[iu0 + 2],
          ) * uScale;

        // axis 2 (v)
        const iv0 = baseK + u * strideU + vPrev * 3;
        const iv1 = baseK + u * strideU + vNext * 3;
        const dnv =
          Math.hypot(N[iv1] - N[iv0], N[iv1 + 1] - N[iv0 + 1], N[iv1 + 2] - N[iv0 + 2]) *
          vScale;
        const dpv =
          Math.hypot(
            data[iv1] - data[iv0],
            data[iv1 + 1] - data[iv0 + 1],
            data[iv1 + 2] - data[iv0 + 2],
          ) * vScale;

        bend[baseV + u * nv + v] = dnu / Math.max(dpu, 1e-3) + dnv / Math.max(dpv, 1e-3);
      }
    }
  }
  return bend;
}

/** Triangle index buffer for a stack of n grids (matching geometry.triangles). */
export function buildTriangles(n: number, nu: number, nv: number, baseVertex: number): Uint32Array {
  const quadCount = n * (nu - 1) * (nv - 1);
  const idx = new Uint32Array(quadCount * 6);
  let p = 0;
  for (let k = 0; k < n; k++) {
    const bk = baseVertex + k * nu * nv;
    for (let u = 0; u < nu - 1; u++) {
      for (let v = 0; v < nv - 1; v++) {
        const a = bk + u * nv + v;
        const b = bk + (u + 1) * nv + v;
        const c = bk + (u + 1) * nv + (v + 1);
        const d = bk + u * nv + (v + 1);
        idx[p++] = a;
        idx[p++] = b;
        idx[p++] = c;
        idx[p++] = a;
        idx[p++] = c;
        idx[p++] = d;
      }
    }
  }
  return idx;
}

/** Column-major orthographic light view-projection matrix matching Lights.matrix(). */
export function buildLightMatrix(key: Vec3, target: Vec3, span = 2.6): Float32Array {
  const d = unit3(key[0], key[1], key[2]);
  const right = unit3(...cross3([0, 1, 0], d));
  const up = cross3(d, right);

  // Row-major entries matching numpy m
  const r00 = right[0] / span;
  const r01 = right[1] / span;
  const r02 = right[2] / span;
  const r10 = up[0] / span;
  const r11 = up[1] / span;
  const r12 = up[2] / span;
  const r20 = -d[0] / (span * 2);
  const r21 = -d[1] / (span * 2);
  const r22 = -d[2] / (span * 2);

  const tx = -(r00 * target[0] + r01 * target[1] + r02 * target[2]);
  const ty = -(r10 * target[0] + r11 * target[1] + r12 * target[2]);
  const tz = -(r20 * target[0] + r21 * target[1] + r22 * target[2]);

  // Return column-major Float32Array for WebGL uniformMatrix4fv(..., false, ...)
  return new Float32Array([
    r00, r10, r20, 0,
    r01, r11, r21, 0,
    r02, r12, r22, 0,
    tx, ty, tz, 1,
  ]);
}

export class FormfluxCamera {
  width = 1;
  height = 1;
  centerY = 0.5;
  fov = 26.0;
  focal = 1;
  eye: Vec3 = [0, 0, 9];
  right: Vec3 = [1, 0, 0];
  up: Vec3 = [0, 1, 0];
  forward: Vec3 = [0, 0, -1];
  distance = 9;
  vp = new Float32Array(16);

  resize(width: number, height: number, fov = 26.0): void {
    this.width = Math.max(width, 1);
    this.height = Math.max(height, 1);
    this.centerY = this.height * 0.5;
    this.fov = fov;
    this.focal = (this.height * 0.5) / Math.tan(((fov * Math.PI) / 180) * 0.5);
  }

  look(eye: Vec3, target: Vec3, roll = 0): void {
    this.eye = [eye[0], eye[1], eye[2]];
    const dx = target[0] - eye[0];
    const dy = target[1] - eye[1];
    const dz = target[2] - eye[2];
    this.distance = Math.max(Math.hypot(dx, dy, dz), 1e-6);
    this.forward = [dx / this.distance, dy / this.distance, dz / this.distance];
    const upHint: Vec3 = [Math.sin(roll), Math.cos(roll), 0];
    this.right = unit3(...cross3(this.forward, upHint));
    this.up = cross3(this.right, this.forward);
  }

  updateViewProjection(near = 0.5, far = 40.0): Float32Array {
    const r = this.right;
    const u = this.up;
    const f = this.forward;
    const e = this.eye;

    // View matrix (row-major)
    const v00 = r[0], v01 = r[1], v02 = r[2];
    const v10 = u[0], v11 = u[1], v12 = u[2];
    const v20 = -f[0], v21 = -f[1], v22 = -f[2];
    const v03 = -(v00 * e[0] + v01 * e[1] + v02 * e[2]);
    const v13 = -(v10 * e[0] + v11 * e[1] + v12 * e[2]);
    const v23 = -(v20 * e[0] + v21 * e[1] + v22 * e[2]);

    // Projection matrix (row-major, matching engine/camera.py)
    const p00 = (2 * this.focal) / this.width;
    const p11 = (2 * this.focal) / this.height;
    const p12 = -(1 - (2 * this.centerY) / this.height);
    const p22 = (far + near) / (near - far);
    const p23 = (2 * far * near) / (near - far);

    // Multiply P * V, store column-major
    const out = this.vp;
    // col 0
    out[0] = p00 * v00;
    out[1] = p11 * v10 + p12 * v20;
    out[2] = p22 * v20;
    out[3] = -v20;
    // col 1
    out[4] = p00 * v01;
    out[5] = p11 * v11 + p12 * v21;
    out[6] = p22 * v21;
    out[7] = -v21;
    // col 2
    out[8] = p00 * v02;
    out[9] = p11 * v12 + p12 * v22;
    out[10] = p22 * v22;
    out[11] = -v22;
    // col 3
    out[12] = p00 * v03;
    out[13] = p11 * v13 + p12 * v23;
    out[14] = p22 * v23 + p23;
    out[15] = -v23;
    return out;
  }

  /** World position of a normalized reference screen coordinate (1080x1920) at given depth. */
  unprojectRef(px: number, py: number, depth: number, refW = 1080, refH = 1920): Vec3 {
    const scale = this.height / refH;
    const sx = (px - refW * 0.5) * scale + this.width * 0.5;
    const sy = py * scale;
    const x = ((sx - this.width * 0.5) / this.focal) * depth;
    const y = ((this.centerY - sy) / this.focal) * depth;
    return [
      this.eye[0] + x * this.right[0] + y * this.up[0] + depth * this.forward[0],
      this.eye[1] + x * this.right[1] + y * this.up[1] + depth * this.forward[1],
      this.eye[2] + x * this.right[2] + y * this.up[2] + depth * this.forward[2],
    ];
  }
}

/** Curl wind matching engine/particles.py curl(p, t). */
export function curlWind(x: number, y: number, z: number, t: number): Vec3 {
  return [
    Math.sin(1.7 * y + t) + Math.cos(2.3 * z - t),
    Math.sin(1.9 * z + t) + Math.cos(1.5 * x + t),
    Math.sin(2.1 * x - t) + Math.cos(1.8 * y + t),
  ];
}
