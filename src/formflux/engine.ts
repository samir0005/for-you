/**
 * Self-contained WebGL2 renderer porting Formflux's Studio pipeline
 * (formflux/engine/renderer.py, glyphs.py, particles.py) to run live in the browser.
 */

import {
  buildLightMatrix,
  buildTriangles,
  computeFrames,
  createRng,
  curlWind,
  FormfluxCamera,
  lerp,
  smooth,
  type Vec3,
} from "./math";
import { DURATION, QUOTE_LEFT, QUOTE_PITCH, REF_HEIGHT } from "./quotes";
import {
  computeBirths,
  computeTones,
  createRosePoseBuffers,
  poseRose,
  REST_TIME,
  ROSE_LIGHTS,
  ROSE_PALETTES,
  ROSE_PARTS,
  roseCamera,
  type RosePalette,
  type RosePose,
} from "./rose";
import { Typeset } from "./sampling";
import {
  DEPTH_FS,
  DOWN_FS,
  FINAL_FS,
  GLYPH_FS,
  GLYPH_VS,
  SCREEN_VS,
  SHADOW_FS,
  SHADOW_VS,
  SHEET_FS,
  SHEET_VS,
  UP_FS,
} from "./shaders";

const CELL = 1.3;
const FLIGHT = 0.95;
const DENSE_CHARS = "@#%&$8WM";
const SPARSE_CHARS = "+=<>{}[]";
const QUAD = new Float32Array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]);

function charLayer(ch: string): number {
  if (ch === "█") return 95;
  const code = ch.charCodeAt(0) - 32;
  return code < 0 ? 0 : code > 94 ? 94 : code;
}

function charLayers(str: string): Float32Array {
  const arr = new Float32Array(str.length);
  for (let i = 0; i < str.length; i++) arr[i] = charLayer(str[i]);
  return arr;
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error("Unable to create WebGL shader");
  gl.shaderSource(sh, source);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh) || "Unknown shader error";
    gl.deleteShader(sh);
    throw new Error(info);
  }
  return sh;
}

function createProgram(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string,
  attribBindings?: [number, string][],
): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error("Unable to create WebGL program");
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  if (attribBindings) {
    for (const [loc, name] of attribBindings) {
      gl.bindAttribLocation(prog, loc, name);
    }
  }
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || "Unknown program link error";
    gl.deleteProgram(prog);
    throw new Error(info);
  }
  return prog;
}

interface BloomLevel {
  tex: WebGLTexture;
  fbo: WebGLFramebuffer;
  w: number;
  h: number;
}

export interface OrbitState {
  active: boolean;
  azimuth: number; // radians
  elevation: number; // radians
  distance: number;
  aimY: number;
}

export interface RenderOptions {
  glow: number;
  palette: RosePalette;
  orbit: OrbitState;
}

export class FormfluxRoseEngine {
  private gl: WebGL2RenderingContext;
  private camera = new FormfluxCamera();
  private lightVp: Float32Array;
  private useFloatColor = false;

  // Programs
  private sheetProg: WebGLProgram;
  private depthProg: WebGLProgram;
  private shadowProg: WebGLProgram;
  private glyphProg: WebGLProgram;
  private downProg: WebGLProgram;
  private upProg: WebGLProgram;
  private finalProg: WebGLProgram;

  // VAOs & buffers
  private quadBuf: WebGLBuffer;
  private sheetVao: WebGLVertexArrayObject;
  private depthVao: WebGLVertexArrayObject;
  private shadowVao: WebGLVertexArrayObject;
  private glyphVao: WebGLVertexArrayObject;
  private screenVao: WebGLVertexArrayObject;
  private sheetVertBuf: WebGLBuffer;
  private glyphInstBuf: WebGLBuffer;
  private indexBuf: WebGLBuffer;
  private indexCount = 0;

  // Textures & FBOs
  private atlasTex: WebGLTexture;
  private shadowSize = 1024;
  private shadowTex: WebGLTexture;
  private shadowFbo: WebGLFramebuffer;
  private sceneTex: WebGLTexture | null = null;
  private sceneDepthRb: WebGLRenderbuffer | null = null;
  private sceneFbo: WebGLFramebuffer | null = null;
  private depthTex: WebGLTexture | null = null;
  private depthRb: WebGLRenderbuffer | null = null;
  private depthFbo: WebGLFramebuffer | null = null;
  private bloomChain: BloomLevel[] = [];
  private width = 1;
  private height = 1;

  // Geometry & typeset data
  readonly glyphCount: number;
  private text: Typeset;
  private poseBuffers: RosePose;
  private flatP: Float32Array;
  private flatT: Float32Array;
  private flatN: Float32Array;
  private gatheredP: Float32Array;
  private gatheredT: Float32Array;
  private gatheredN: Float32Array;
  private vertexBirth: Float32Array;
  private vertexPart: Float32Array;
  private sheetVertData: Float32Array;
  private glyphInstData: Float32Array;

  private seed: Float32Array;
  private tone: Float32Array;
  private gain: Float32Array;
  private release: Float32Array;
  private chars: Float32Array;
  private charsReversed: Float32Array;
  private glyphReversed: Uint8Array;
  private originX: Float32Array;
  private originY: Float32Array;
  private paletteFlat = new Float32Array(36);
  private denseLayers = charLayers(DENSE_CHARS);
  private sparseLayers = charLayers(SPARSE_CHARS);

  // Uniform locations cache
  private uniforms: Record<string, Record<string, WebGLUniformLocation | null>> = {};

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      alpha: false,
      depth: true,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      throw new Error("WebGL2 is not supported in this browser.");
    }
    this.gl = gl;

    // Enable float color buffers for true HDR bloom when supported
    this.useFloatColor = Boolean(gl.getExtension("EXT_color_buffer_float"));
    gl.getExtension("OES_texture_float_linear");

    this.lightVp = buildLightMatrix(ROSE_LIGHTS.key, ROSE_LIGHTS.target, ROSE_LIGHTS.span);

    // 1. Typeset the finished rose at rest_time (11.0s), mirroring Studio.typeset()
    const restPose = createRosePoseBuffers();
    poseRose(REST_TIME, restPose);
    const births = computeBirths();
    this.text = new Typeset(ROSE_PARTS, restPose, births);
    this.glyphCount = this.text.count;

    const rng = createRng(7);
    this.seed = new Float32Array(this.glyphCount);
    for (let i = 0; i < this.glyphCount; i++) {
      this.seed[i] = rng();
      this.text.birth[i] += 0.22 * this.seed[i];
    }

    const tonesMap = computeTones();
    const flatTone = new Float32Array(this.text.totalVertices);
    for (const part of ROSE_PARTS) {
      flatTone.set(tonesMap[part.name], this.text.vertexOffsets[part.name]);
    }
    this.tone = new Float32Array(this.glyphCount);
    this.text.gatherScalar(flatTone, this.tone);

    this.gain = new Float32Array(this.glyphCount);
    this.release = new Float32Array(this.glyphCount);
    for (let i = 0; i < this.glyphCount; i++) {
      this.gain[i] = ROSE_PARTS[this.text.part[i]].lift;
      const when = 8.0 + rng() * (14.0 - 8.0);
      this.release[i] = rng() < 0.035 ? when : Infinity;
    }

    // Fill every row of petals, stem, leaves, and sepals exclusively with "Sneha I like You"
    const message = "Sneha I like You ";
    const messageLayers = charLayers(message);
    this.chars = new Float32Array(this.glyphCount);
    this.charsReversed = new Float32Array(this.glyphCount);
    this.glyphReversed = new Uint8Array(this.glyphCount);
    this.originX = new Float32Array(this.glyphCount);
    this.originY = new Float32Array(this.glyphCount);
    const rowStarts = this.text.rowStart;
    for (let r = 0; r < rowStarts.length; r++) {
      const a = rowStarts[r];
      const b = r + 1 < rowStarts.length ? rowStarts[r + 1] : this.glyphCount;
      const rowLen = b - a;
      for (let i = a; i < b; i++) {
        const localCol = i - a;
        const pick = localCol % message.length;
        const revPick = (rowLen - 1 - localCol) % message.length;
        this.chars[i] = messageLayers[pick];
        this.charsReversed[i] = messageLayers[revPick];
        this.originX[i] = QUOTE_LEFT + (pick + 0.5) * QUOTE_PITCH;
        this.originY[i] = REF_HEIGHT + 40;
      }
    }

    // Static vertex metadata
    this.vertexBirth = new Float32Array(this.text.totalVertices);
    this.vertexPart = new Float32Array(this.text.totalVertices);
    for (let pIdx = 0; pIdx < ROSE_PARTS.length; pIdx++) {
      const part = ROSE_PARTS[pIdx];
      const off = this.text.vertexOffsets[part.name];
      const bArr = births[part.name];
      this.vertexBirth.set(bArr, off);
      this.vertexPart.fill(pIdx, off, off + bArr.length);
    }

    // Reusable per-frame buffers
    this.poseBuffers = createRosePoseBuffers();
    this.flatP = new Float32Array(this.text.totalVertices * 3);
    this.flatT = new Float32Array(this.text.totalVertices * 3);
    this.flatN = new Float32Array(this.text.totalVertices * 3);
    this.gatheredP = new Float32Array(this.glyphCount * 3);
    this.gatheredT = new Float32Array(this.glyphCount * 3);
    this.gatheredN = new Float32Array(this.glyphCount * 3);
    this.sheetVertData = new Float32Array(this.text.totalVertices * 6);
    this.glyphInstData = new Float32Array(this.glyphCount * 17);

    // 2. Compile programs
    this.sheetProg = createProgram(gl, SHEET_VS, SHEET_FS);
    this.depthProg = createProgram(gl, SHEET_VS, DEPTH_FS);
    this.shadowProg = createProgram(gl, SHADOW_VS, SHADOW_FS);
    this.glyphProg = createProgram(gl, GLYPH_VS, GLYPH_FS);
    this.downProg = createProgram(gl, SCREEN_VS, DOWN_FS, [[0, "corner"]]);
    this.upProg = createProgram(gl, SCREEN_VS, UP_FS, [[0, "corner"]]);
    this.finalProg = createProgram(gl, SCREEN_VS, FINAL_FS, [[0, "corner"]]);

    this.cacheUniforms("sheet", this.sheetProg, ["u_vp", "u_eye", "u_forward", "u_key", "u_palette", "u_fill"]);
    this.cacheUniforms("depth", this.depthProg, ["u_vp", "u_eye", "u_forward"]);
    this.cacheUniforms("shadow", this.shadowProg, ["u_vp"]);
    this.cacheUniforms("glyph", this.glyphProg, [
      "u_atlas", "u_depth", "u_shadow", "u_vp", "u_eye", "u_forward", "u_right",
      "u_light_vp", "u_key", "u_time", "u_cell", "u_gain", "u_px",
      "u_focal", "u_palette", "u_swap", "u_life", "u_hollow",
      "u_dense", "u_sparse",
    ]);
    this.cacheUniforms("down", this.downProg, ["u_src", "u_knee", "u_px"]);
    this.cacheUniforms("up", this.upProg, ["u_src", "u_mix", "u_px"]);
    this.cacheUniforms("final", this.finalProg, ["u_scene", "u_bloom", "u_time", "u_glow"]);

    // 3. Index buffer for sheet triangles
    const chunks: Uint32Array[] = [];
    let totalIdx = 0;
    for (const part of ROSE_PARTS) {
      const stack = restPose[part.name];
      const idx = buildTriangles(stack.n, stack.nu, stack.nv, this.text.vertexOffsets[part.name]);
      chunks.push(idx);
      totalIdx += idx.length;
    }
    const allIndices = new Uint32Array(totalIdx);
    let cursor = 0;
    for (const c of chunks) {
      allIndices.set(c, cursor);
      cursor += c.length;
    }
    this.indexCount = totalIdx;

    this.indexBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, allIndices, gl.STATIC_DRAW);

    this.sheetVertBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sheetVertBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.sheetVertData.byteLength, gl.DYNAMIC_DRAW);

    this.sheetVao = this.buildSheetVao(this.sheetProg);
    this.depthVao = this.buildSheetVao(this.depthProg);
    this.shadowVao = this.buildSheetVao(this.shadowProg);

    this.quadBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, QUAD, gl.STATIC_DRAW);

    this.glyphInstBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.glyphInstBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.glyphInstData.byteLength, gl.DYNAMIC_DRAW);

    // Glyph instanced VAO
    this.glyphVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.glyphVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    const cornerLoc = gl.getAttribLocation(this.glyphProg, "corner");
    gl.enableVertexAttribArray(cornerLoc);
    gl.vertexAttribPointer(cornerLoc, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.glyphInstBuf);
    const stride = 17 * 4;
    const attrs: [string, number, number][] = [
      ["i_pos", 3, 0],
      ["i_tan", 3, 3 * 4],
      ["i_nrm", 3, 6 * 4],
      ["i_a", 4, 9 * 4],
      ["i_b", 4, 13 * 4],
    ];
    for (const [name, size, offset] of attrs) {
      const loc = gl.getAttribLocation(this.glyphProg, name);
      if (loc < 0) continue;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset);
      gl.vertexAttribDivisor(loc, 1);
    }

    // Screen quad VAO (explicitly bound to location 0 across down/up/final programs)
    this.screenVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.screenVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    // 4. Shadow map FBO
    this.shadowTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.DEPTH_COMPONENT24,
      this.shadowSize,
      this.shadowSize,
      0,
      gl.DEPTH_COMPONENT,
      gl.UNSIGNED_INT,
      null,
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.shadowFbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // 5. Font texture array atlas (96 layers: ASCII 32..126 + solid block)
    this.atlasTex = this.createAtlasTexture(64);

    // Set initial palette
    this.uploadPalette(ROSE_PALETTES[0]);
    this.resize(canvas.width || 1080, canvas.height || 720);
  }

  private cacheUniforms(key: string, prog: WebGLProgram, names: string[]): void {
    const map: Record<string, WebGLUniformLocation | null> = {};
    for (const n of names) {
      map[n] = this.gl.getUniformLocation(prog, n);
    }
    this.uniforms[key] = map;
  }

  private buildSheetVao(prog: WebGLProgram): WebGLVertexArrayObject {
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sheetVertBuf);
    const posLoc = gl.getAttribLocation(prog, "i_pos");
    const infoLoc = gl.getAttribLocation(prog, "i_info");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(infoLoc);
    gl.vertexAttribPointer(infoLoc, 3, gl.FLOAT, false, 24, 12);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuf);
    gl.bindVertexArray(null);
    return vao;
  }

  private createAtlasTexture(fontSize: number): WebGLTexture {
    const gl = this.gl;
    const cell = Math.round((fontSize * CELL) / 2) * 2;
    const canvas = document.createElement("canvas");
    canvas.width = cell;
    canvas.height = cell;
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    const data = new Uint8Array(cell * cell * 96);

    for (let i = 0; i < 95; i++) {
      ctx.clearRect(0, 0, cell, cell);
      ctx.fillStyle = "#ffffff";
      ctx.font = `700 ${fontSize}px "FormfluxMono", "DejaVu Sans Mono", ui-monospace, monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String.fromCharCode(32 + i), cell * 0.5, cell * 0.5 + 1);
      const img = ctx.getImageData(0, 0, cell, cell).data;
      const layerOff = i * cell * cell;
      for (let p = 0; p < cell * cell; p++) {
        data[layerOff + p] = img[p * 4 + 3];
      }
    }
    // Layer 95: solid block
    data.fill(255, 95 * cell * cell);

    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R8, cell, cell, 96, 0, gl.RED, gl.UNSIGNED_BYTE, data);
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    if (aniso) {
      const max = gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
      gl.texParameterf(gl.TEXTURE_2D_ARRAY, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, max));
    }
    return tex;
  }

  /** Rebuild the glyph atlas once the authentic DejaVuSansMono-Bold webfont has finished loading. */
  refreshFontAtlas(): void {
    const gl = this.gl;
    const next = this.createAtlasTexture(64);
    gl.deleteTexture(this.atlasTex);
    this.atlasTex = next;
  }

  private uploadPalette(palette: RosePalette): void {
    for (let i = 0; i < ROSE_PARTS.length; i++) {
      const rows = ROSE_PARTS[i].material === "petal" ? palette.petal : palette.leaf;
      const base = i * 9;
      for (let c = 0; c < 3; c++) {
        this.paletteFlat[base + c * 3] = rows[c][0];
        this.paletteFlat[base + c * 3 + 1] = rows[c][1];
        this.paletteFlat[base + c * 3 + 2] = rows[c][2];
      }
    }
  }

  resize(width: number, height: number): void {
    const w = Math.max(Math.floor(width), 2);
    const h = Math.max(Math.floor(height), 2);
    if (w === this.width && h === this.height && this.sceneFbo) return;
    this.width = w;
    this.height = h;
    this.camera.resize(w, h, 26.0);

    const gl = this.gl;
    // Cleanup old render targets
    if (this.sceneTex) gl.deleteTexture(this.sceneTex);
    if (this.sceneDepthRb) gl.deleteRenderbuffer(this.sceneDepthRb);
    if (this.sceneFbo) gl.deleteFramebuffer(this.sceneFbo);
    if (this.depthTex) gl.deleteTexture(this.depthTex);
    if (this.depthRb) gl.deleteRenderbuffer(this.depthRb);
    if (this.depthFbo) gl.deleteFramebuffer(this.depthFbo);
    for (const lvl of this.bloomChain) {
      gl.deleteTexture(lvl.tex);
      gl.deleteFramebuffer(lvl.fbo);
    }
    this.bloomChain = [];

    const internalFmt = this.useFloatColor ? gl.RGBA16F : gl.RGBA8;
    const texType = this.useFloatColor ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;

    // Scene color FBO
    this.sceneTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, texType, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.sceneDepthRb = gl.createRenderbuffer()!;
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.sceneDepthRb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);

    this.sceneFbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.sceneTex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.sceneDepthRb);

    // Packed linear depth FBO (RGBA8 — zero extension dependency)
    this.depthTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.depthRb = gl.createRenderbuffer()!;
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.depthRb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);

    this.depthFbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.depthFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.depthTex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depthRb);

    // 7-level bloom pyramid matching engine/renderer.py
    let bw = Math.max(Math.floor(w / 2), 2);
    let bh = Math.max(Math.floor(h / 2), 2);
    for (let i = 0; i < 6; i++) {
      const tex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, bw, bh, 0, gl.RGBA, texType, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      const fbo = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      this.bloomChain.push({ tex, fbo, w: bw, h: bh });
      bw = Math.max(Math.floor(bw / 2), 2);
      bh = Math.max(Math.floor(bh / 2), 2);
    }

    // Verify HDR FBO completeness; fall back cleanly to RGBA8 on restricted drivers
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    if (this.useFloatColor && gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      this.useFloatColor = false;
      gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      for (const lvl of this.bloomChain) {
        gl.bindTexture(gl.TEXTURE_2D, lvl.tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, lvl.w, lvl.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      }
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  render(tRaw: number, options: RenderOptions): void {
    if (!this.sceneFbo || !this.depthFbo || !this.sceneTex || !this.depthTex) return;
    const gl = this.gl;
    const t = Math.max(0, Math.min(DURATION, tRaw));
    this.uploadPalette(options.palette);

    // 1. Camera (auto choreographed path from episodes/rose.py, or user orbit override)
    const camPose = roseCamera(t);
    let eye: Vec3 = camPose.eye;
    let target: Vec3 = camPose.target;
    if (options.orbit.active) {
      const { azimuth, elevation, distance, aimY } = options.orbit;
      const cosE = Math.cos(elevation);
      target = [0, aimY, 0];
      eye = [
        Math.sin(azimuth) * cosE * distance,
        aimY + Math.sin(elevation) * distance,
        Math.cos(azimuth) * cosE * distance,
      ];
    }
    // Widescreen framing compensation: gently pull distance back only slightly if aspect is very narrow
    const aspect = this.width / Math.max(this.height, 1);
    if (aspect < 0.72 && !options.orbit.active) {
      const pull = 0.72 / Math.max(aspect, 0.35);
      const dx = eye[0] - target[0];
      const dy = eye[1] - target[1];
      const dz = eye[2] - target[2];
      eye = [target[0] + dx * pull, target[1] + dy * pull, target[2] + dz * pull];
    }

    this.camera.look(eye, target, camPose.roll);
    const vp = this.camera.updateViewProjection(0.5, 40.0);

    // 2. Rose geometry & per-vertex tangent/normal frames
    poseRose(t, this.poseBuffers);
    for (const part of ROSE_PARTS) {
      const stack = this.poseBuffers[part.name];
      const off = this.text.vertexOffsets[part.name] * 3;
      this.flatP.set(stack.data, off);
      computeFrames(stack, this.flatT, this.flatN, off);
    }

    // 3. Gather per-glyph P, T, N and compute assemble/drift physics
    this.text.gatherVec3(this.flatP, this.gatheredP);
    this.text.gatherVec3(this.flatT, this.gatheredT);
    this.text.gatherVec3(this.flatN, this.gatheredN);

    const depth = this.camera.distance;
    const inst = this.glyphInstData;
    let aliveCount = 0;

    // Ensure every petal/leaf row reads left-to-right from the current camera angle
    const rx = this.camera.right[0];
    const ry = this.camera.right[1];
    const rz = this.camera.right[2];
    const rowStarts = this.text.rowStart;
    for (let r = 0; r < rowStarts.length; r++) {
      const a = rowStarts[r];
      const b = r + 1 < rowStarts.length ? rowStarts[r + 1] : this.glyphCount;
      const mid3 = ((a + b) >> 1) * 3;
      const dotR =
        this.gatheredT[mid3] * rx +
        this.gatheredT[mid3 + 1] * ry +
        this.gatheredT[mid3 + 2] * rz;
      this.glyphReversed.fill(dotR < 0 ? 1 : 0, a, b);
    }

    for (let i = 0; i < this.glyphCount; i++) {
      const birth = this.text.birth[i];
      const k = Math.max(0, Math.min(1, (t - birth) / FLIGHT));
      if (k <= 0) continue;

      const s = this.seed[i];
      const o3 = i * 3;
      const hx = this.gatheredP[o3];
      const hy = this.gatheredP[o3 + 1];
      const hz = this.gatheredP[o3 + 2];
      const nx = this.gatheredN[o3];
      const ny = this.gatheredN[o3 + 1];
      const nz = this.gatheredN[o3 + 2];

      const ease = 1 - Math.pow(1 - k, 3);
      const arc = Math.sin(Math.PI * k) * (0.02 + 0.14 * s);

      let sx: number;
      let sy: number;
      let sz: number;
      if (s < 0.2) {
        const src = this.camera.unprojectRef(this.originX[i], this.originY[i], depth);
        sx = src[0];
        sy = src[1];
        sz = src[2];
      } else {
        const cw = curlWind(hx * 1.3 + s * 9, hy * 1.3 + s * 9, hz * 1.3 + s * 9, t);
        sx = hx + 0.13 * cw[0];
        sy = hy + 0.13 * cw[1];
        sz = hz + 0.13 * cw[2];
      }

      const arcWind = curlWind(hx * 1.3 + s * 2, hy * 1.3 + s * 2, hz * 1.3 + s * 2, t);
      let px = sx + (hx - sx) * ease + arc * arcWind[0];
      let py = sy + (hy - sy) * ease + arc * arcWind[1];
      let pz = sz + (hz - sz) * ease + arc * arcWind[2];

      const glow0 = s < 0.2 ? 0.4 : 0.03;
      let alpha = smooth(0.0, 0.3, k) * lerp(glow0, 1.0, Math.pow(k, 7));

      const age = t - this.release[i];
      let loose = 1 - smooth(0.7, 1.0, k);
      if (age > 0 && age < 3.5) {
        const dw = curlWind(px * 1.6 + s * 3, py * 1.6 + s * 3, pz * 1.6 + s * 3, 0.6 * t);
        px += nx * (0.25 * age + 0.05 * age * age) + 0.1 * age * dw[0];
        py += ny * (0.25 * age + 0.05 * age * age) + 0.16 * Math.pow(age, 1.5) + 0.1 * age * dw[1];
        pz += nz * (0.25 * age + 0.05 * age * age) + 0.1 * age * dw[2];
        alpha *= smooth(3.4, 1.2, age);
        loose = smooth(0.0, 0.5, age);
      } else if (age > 3.5) {
        alpha *= smooth(3.6, 4.3, age);
      }

      if (alpha <= 0.004) continue;

      const dst = aliveCount * 17;
      inst[dst] = px;
      inst[dst + 1] = py;
      inst[dst + 2] = pz;
      inst[dst + 3] = this.gatheredT[o3];
      inst[dst + 4] = this.gatheredT[o3 + 1];
      inst[dst + 5] = this.gatheredT[o3 + 2];
      inst[dst + 6] = nx;
      inst[dst + 7] = ny;
      inst[dst + 8] = nz;
      inst[dst + 9] = this.text.scale[i];
      inst[dst + 10] = this.glyphReversed[i] ? this.charsReversed[i] : this.chars[i];
      inst[dst + 11] = this.text.part[i];
      inst[dst + 12] = alpha;
      inst[dst + 13] = loose;
      inst[dst + 14] = s;
      inst[dst + 15] = this.tone[i];
      inst[dst + 16] = this.gain[i];
      aliveCount++;
    }

    // 4. Upload sheet vertices (pos + solid + part + 0)
    const nVerts = this.text.totalVertices;
    const sv = this.sheetVertData;
    const fp = this.flatP;
    for (let i = 0; i < nVerts; i++) {
      const i3 = i * 3;
      const i6 = i * 6;
      sv[i6] = fp[i3];
      sv[i6 + 1] = fp[i3 + 1];
      sv[i6 + 2] = fp[i3 + 2];
      sv[i6 + 3] = smooth(0.45, 0.80, t - this.vertexBirth[i]);
      sv[i6 + 4] = this.vertexPart[i];
      sv[i6 + 5] = 0;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sheetVertBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, sv);

    // 5. Shadow pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, this.shadowSize, this.shadowSize);
    gl.clearDepth(1.0);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(this.shadowProg);
    gl.uniformMatrix4fv(this.uniforms.shadow.u_vp, false, this.lightVp);
    gl.bindVertexArray(this.shadowVao);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // 6. Linear depth pass (packed into RGBA8)
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.depthFbo);
    gl.viewport(0, 0, this.width, this.height);
    gl.clearColor(1.0, 1.0, 1.0, 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(this.depthProg);
    gl.uniformMatrix4fv(this.uniforms.depth.u_vp, false, vp);
    gl.uniform3fv(this.uniforms.depth.u_eye, this.camera.eye);
    gl.uniform3fv(this.uniforms.depth.u_forward, this.camera.forward);
    gl.bindVertexArray(this.depthVao);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // 7. Sheet tint pass into sceneFbo
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    gl.viewport(0, 0, this.width, this.height);
    gl.clearColor(0.012, 0.011, 0.016, 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(this.sheetProg);
    gl.uniformMatrix4fv(this.uniforms.sheet.u_vp, false, vp);
    gl.uniform3fv(this.uniforms.sheet.u_eye, this.camera.eye);
    gl.uniform3fv(this.uniforms.sheet.u_forward, this.camera.forward);
    gl.uniform3fv(this.uniforms.sheet.u_key, ROSE_LIGHTS.key);
    gl.uniform3fv(this.uniforms.sheet.u_palette, this.paletteFlat);
    gl.uniform1f(this.uniforms.sheet.u_fill, 0.20);
    gl.bindVertexArray(this.sheetVao);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // 8. Additive instanced glyph pass
    if (aliveCount > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.glyphInstBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, inst.subarray(0, aliveCount * 17));

      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(this.glyphProg);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.atlasTex);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);

      const u = this.uniforms.glyph;
      gl.uniform1i(u.u_atlas, 0);
      gl.uniform1i(u.u_depth, 1);
      gl.uniform1i(u.u_shadow, 2);
      gl.uniformMatrix4fv(u.u_vp, false, vp);
      gl.uniform3fv(u.u_eye, this.camera.eye);
      gl.uniform3fv(u.u_forward, this.camera.forward);
      gl.uniform3fv(u.u_right, this.camera.right);
      gl.uniformMatrix4fv(u.u_light_vp, false, this.lightVp);
      gl.uniform3fv(u.u_key, ROSE_LIGHTS.key);
      gl.uniform1f(u.u_time, t);
      gl.uniform1f(u.u_cell, CELL);
      gl.uniform4f(u.u_gain, ROSE_LIGHTS.keyGain, ROSE_LIGHTS.ambient, ROSE_LIGHTS.rim, ROSE_LIGHTS.through);
      gl.uniform2f(u.u_px, 1 / this.width, 1 / this.height);
      gl.uniform1f(u.u_focal, this.camera.focal);
      gl.uniform3fv(u.u_palette, this.paletteFlat);
      gl.uniform2f(u.u_swap, 2.0, 2.0);
      gl.uniform1f(u.u_life, 1.0);
      gl.uniform1f(u.u_hollow, 1.0);
      gl.uniform1fv(u.u_dense, this.denseLayers);
      gl.uniform1fv(u.u_sparse, this.sparseLayers);

      gl.bindVertexArray(this.glyphVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, aliveCount);
    }

    // 9. Progressive bloom pyramid (down + up)
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.useProgram(this.downProg);
    gl.bindVertexArray(this.screenVao);

    let srcTex: WebGLTexture = this.sceneTex;
    let srcW = this.width;
    let srcH = this.height;
    for (let i = 0; i < this.bloomChain.length; i++) {
      const lvl = this.bloomChain[i];
      gl.bindFramebuffer(gl.FRAMEBUFFER, lvl.fbo);
      gl.viewport(0, 0, lvl.w, lvl.h);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, srcTex);
      gl.uniform1i(this.uniforms.down.u_src, 0);
      gl.uniform1f(this.uniforms.down.u_knee, i === 0 ? 0.25 : 1e-5);
      gl.uniform2f(this.uniforms.down.u_px, 1 / srcW, 1 / srcH);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      srcTex = lvl.tex;
      srcW = lvl.w;
      srcH = lvl.h;
    }

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    gl.useProgram(this.upProg);
    for (let i = this.bloomChain.length - 1; i > 0; i--) {
      const small = this.bloomChain[i];
      const dst = this.bloomChain[i - 1];
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
      gl.viewport(0, 0, dst.w, dst.h);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, small.tex);
      gl.uniform1i(this.uniforms.up.u_src, 0);
      gl.uniform1f(this.uniforms.up.u_mix, 0.95);
      gl.uniform2f(this.uniforms.up.u_px, 1 / small.w, 1 / small.h);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    // 10. Composite final image onto the canvas
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);
    gl.disable(gl.BLEND);
    gl.useProgram(this.finalProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.bloomChain[0].tex);
    gl.uniform1i(this.uniforms.final.u_scene, 0);
    gl.uniform1i(this.uniforms.final.u_bloom, 1);
    gl.uniform1f(this.uniforms.final.u_time, t);
    gl.uniform1f(this.uniforms.final.u_glow, options.glow);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindVertexArray(null);
  }

  dispose(): void {
    const gl = this.gl;
    gl.deleteProgram(this.sheetProg);
    gl.deleteProgram(this.depthProg);
    gl.deleteProgram(this.shadowProg);
    gl.deleteProgram(this.glyphProg);
    gl.deleteProgram(this.downProg);
    gl.deleteProgram(this.upProg);
    gl.deleteProgram(this.finalProg);
    gl.deleteBuffer(this.quadBuf);
    gl.deleteBuffer(this.sheetVertBuf);
    gl.deleteBuffer(this.glyphInstBuf);
    gl.deleteBuffer(this.indexBuf);
    gl.deleteVertexArray(this.sheetVao);
    gl.deleteVertexArray(this.depthVao);
    gl.deleteVertexArray(this.shadowVao);
    gl.deleteVertexArray(this.glyphVao);
    gl.deleteVertexArray(this.screenVao);
    gl.deleteTexture(this.atlasTex);
    gl.deleteTexture(this.shadowTex);
    gl.deleteFramebuffer(this.shadowFbo);
    if (this.sceneTex) gl.deleteTexture(this.sceneTex);
    if (this.sceneDepthRb) gl.deleteRenderbuffer(this.sceneDepthRb);
    if (this.sceneFbo) gl.deleteFramebuffer(this.sceneFbo);
    if (this.depthTex) gl.deleteTexture(this.depthTex);
    if (this.depthRb) gl.deleteRenderbuffer(this.depthRb);
    if (this.depthFbo) gl.deleteFramebuffer(this.depthFbo);
    for (const lvl of this.bloomChain) {
      gl.deleteTexture(lvl.tex);
      gl.deleteFramebuffer(lvl.fbo);
    }
  }
}
