/**
 * GLSL ES 3.00 shaders faithfully ported from:
 *   formflux/engine/renderer.py
 *   formflux/engine/lighting.py
 *   formflux/engine/glyphs.py
 */

const DEPTH_PACK_GLSL = /* glsl */ `
const float MAX_DEPTH = 40.0;
vec4 packDepth(float z) {
  float n = clamp(z / MAX_DEPTH, 0.0, 1.0);
  vec3 enc = fract(vec3(1.0, 255.0, 65025.0) * n);
  enc -= enc.yzz * vec3(1.0 / 255.0, 1.0 / 255.0, 0.0);
  return vec4(enc, 1.0);
}
float unpackDepth(vec4 c) {
  return dot(c.rgb, vec3(1.0, 1.0 / 255.0, 1.0 / 65025.0)) * MAX_DEPTH;
}
`;

export const SHEET_VS = /* glsl */ `#version 300 es
precision highp float;

in vec3 i_pos;
in vec3 i_info; // solid, part, -

uniform mat4 u_vp;
uniform vec3 u_eye;
uniform vec3 u_forward;

out vec3 v_pos;
out float v_solid;
out float v_z;
flat out int v_part;

void main() {
  gl_Position = u_vp * vec4(i_pos, 1.0);
  v_pos = i_pos;
  v_solid = i_info.x;
  v_part = int(i_info.y + 0.5);
  v_z = dot(i_pos - u_eye, u_forward);
}
`;

export const SHEET_FS = /* glsl */ `#version 300 es
precision highp float;

uniform vec3 u_palette[12];
uniform vec3 u_key;
uniform float u_fill;

in vec3 v_pos;
in float v_solid;
in float v_z;
flat in int v_part;

out vec4 f_tint;

void main() {
  if (v_solid < 0.5) discard;
  vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
  float l = 0.25 + 0.75 * abs(dot(n, normalize(u_key)));
  vec3 tint = u_palette[v_part * 3] * u_fill * l;
  f_tint = vec4(tint, 1.0);
}
`;

export const DEPTH_FS = /* glsl */ `#version 300 es
precision highp float;
${DEPTH_PACK_GLSL}

in float v_solid;
in float v_z;

out vec4 f_depth;

void main() {
  if (v_solid < 0.5) discard;
  f_depth = packDepth(v_z);
}
`;

export const SHADOW_VS = /* glsl */ `#version 300 es
precision highp float;

in vec3 i_pos;
in vec3 i_info;

uniform mat4 u_vp;

out float v_solid;

void main() {
  gl_Position = u_vp * vec4(i_pos, 1.0);
  v_solid = i_info.x;
}
`;

export const SHADOW_FS = /* glsl */ `#version 300 es
precision highp float;

in float v_solid;
out vec4 f_out;

void main() {
  if (v_solid < 0.5) discard;
  f_out = vec4(1.0);
}
`;

export const GLYPH_VS = /* glsl */ `#version 300 es
precision highp float;
precision highp sampler2D;
${DEPTH_PACK_GLSL}

in vec2 corner;
in vec3 i_pos;
in vec3 i_tan;
in vec3 i_nrm;
in vec4 i_a; // scale, char, part, alpha
in vec4 i_b; // loose, seed, tone, gain

uniform sampler2D u_shadow;
uniform sampler2D u_depth;
uniform mat4 u_vp;
uniform mat4 u_light_vp;
uniform vec3 u_eye;
uniform vec3 u_forward;
uniform vec3 u_right;
uniform vec3 u_key;
uniform vec4 u_gain; // key, ambient, rim, through
uniform vec2 u_px;
uniform float u_time;
uniform float u_cell;
uniform float u_focal;
uniform vec3 u_palette[12];
uniform float u_dense[8];
uniform float u_sparse[8];
uniform vec2 u_swap;
uniform float u_life;
uniform float u_hollow;

out vec2 v_uv;
flat out float v_layer;
flat out vec4 v_color;

float hash(float x) {
  return fract(sin(x * 91.345) * 47453.5453);
}

float sampleShadow(vec3 p, vec3 n) {
  vec4 q = u_light_vp * vec4(p + n * 0.03, 1.0);
  vec3 s = q.xyz * 0.5 + 0.5;
  if (s.x < 0.0 || s.x > 1.0 || s.y < 0.0 || s.y > 1.0) return 1.0;
  float sum = 0.0;
  for (int i = -1; i <= 1; i++) {
    for (int j = -1; j <= 1; j++) {
      float d = textureLod(u_shadow, s.xy + vec2(float(i), float(j)) * 0.004, 0.0).r;
      sum += step(s.z - 0.006, d);
    }
  }
  return sum / 9.0;
}

float sampleCavity(vec2 uv, float z, float radius) {
  float sum = 0.0;
  for (int i = 0; i < 16; i++) {
    float a = float(i) * 2.39996;
    float r = sqrt((float(i) + 0.5) / 16.0);
    vec2 o = vec2(cos(a), sin(a)) * r * radius;
    float d = unpackDepth(textureLod(u_depth, clamp(uv + o * u_px, 0.0, 1.0), 0.0));
    float gap = z - d;
    sum += smoothstep(0.03, 0.18, gap) * (1.0 - smoothstep(0.5, 1.4, gap));
  }
  return 1.0 - sum / 16.0;
}

void main() {
  float loose = i_b.x;
  float seed = i_b.y;
  float tone = max(i_b.z, 0.0);

  vec3 V = normalize(u_eye - i_pos);
  vec3 N = normalize(i_nrm);
  if (dot(N, V) < 0.0) {
    N = -N;
  }
  float facing = dot(N, V);

  // Tilt gently toward the viewer while keeping every letter upright and left-to-right
  vec3 N2 = normalize(mix(N, V, mix(0.45, 0.88, loose)));
  vec3 rightProj = u_right - N2 * dot(u_right, N2);
  vec3 T2 = length(rightProj) > 1e-4 ? normalize(rightProj) : u_right;
  vec3 B2 = normalize(cross(N2, T2));

  vec4 clip = u_vp * vec4(i_pos, 1.0);
  vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
  float z = dot(i_pos - u_eye, u_forward);

  // Whole characters are hidden, never sliced
  float seen = 0.0;
  float reach = i_a.x * u_focal / max(z, 0.5) * 0.32;
  for (int i = -1; i <= 1; i++) {
    for (int j = -1; j <= 1; j++) {
      float d = unpackDepth(textureLod(u_depth, clamp(uv + vec2(float(i), float(j)) * reach * u_px, 0.0, 1.0), 0.0));
      seen += step(z - 0.009 - 0.016 * (1.0 - facing), d);
    }
  }
  seen = smoothstep(3.5, 7.0, seen);

  // Per-character lighting
  vec3 L = normalize(u_key);
  float nl = dot(N, L);
  float sh = sampleShadow(i_pos, N * (nl >= 0.0 ? 1.0 : -1.0));
  float ao = sampleCavity(uv, z, 0.17 * u_hollow * u_focal / max(z, 0.5));
  float key = max(nl, 0.0) * sh + u_gain.w * max(-nl, 0.0) * (0.4 + 0.6 * sh);
  float rim = pow(max(1.0 - facing, 0.0), 2.5) * (0.35 + 0.65 * sh);
  float lit = (u_gain.y + u_gain.x * key + u_gain.z * rim) * mix(0.26, 1.0, ao * ao);
  lit = mix(lit, 0.70, loose);

  // Subtle petal shimmer without altering characters
  float beat = sin(u_time * (1.5 + 3.0 * seed) + seed * 80.0);
  float spark = pow(max(beat, 0.0), 24.0) * step(0.86, hash(seed * 7.0));
  float ch = i_a.y;
  int pick = int(clamp(hash(seed * 3.1) * 8.0, 0.0, 7.0));
  if (loose < 0.5) {
    if (lit > 1.02 && seed > u_swap.x) ch = u_dense[pick];
    if (lit < 0.20 && seed > u_swap.y) ch = u_sparse[pick];
  }

  int m = int(i_a.z + 0.5) * 3;
  vec3 body = mix(u_palette[m + 1], u_palette[m + 2], tone);
  vec3 color = mix(u_palette[m], body, smoothstep(0.05, 0.75, lit));
  color *= (0.30 + 1.05 * lit) * (1.0 + min(i_b.z, 0.0));
  float lum = dot(color, vec3(0.3333));
  color = mix(color, vec3(lum) * 1.5, 0.22 * smoothstep(0.9, 1.5, lit));
  color *= mix(clamp(facing * 1.5, 0.30, 1.0), 1.0, loose);
  color *= i_b.w * (1.0 + 1.6 * spark * u_life);

  float size = i_a.x * u_cell * mix(0.92, 1.10, smoothstep(0.2, 1.1, lit));
  vec3 world = i_pos + V * 0.012 + (T2 * corner.x + B2 * corner.y) * size;
  gl_Position = u_vp * vec4(world, 1.0);

  float alpha = i_a.w * seen * smoothstep(0.02, 0.22, facing + loose);
  if (alpha < 0.004) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }
  v_uv = vec2(corner.x + 0.5, 0.5 - corner.y);
  v_layer = ch;
  v_color = vec4(color, alpha);
}
`;

export const GLYPH_FS = /* glsl */ `#version 300 es
precision highp float;
precision highp sampler2DArray;

uniform sampler2DArray u_atlas;

in vec2 v_uv;
flat in float v_layer;
flat in vec4 v_color;

out vec4 f_color;

void main() {
  float ink = texture(u_atlas, vec3(v_uv, v_layer), -0.6).r;
  f_color = vec4(v_color.rgb * v_color.a * ink, 1.0);
}
`;

export const SCREEN_VS = /* glsl */ `#version 300 es
precision highp float;

in vec2 corner;
out vec2 v_uv;

void main() {
  v_uv = corner + 0.5;
  gl_Position = vec4(corner * 2.0, 0.0, 1.0);
}
`;

export const DOWN_FS = /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D u_src;
uniform vec2 u_px;
uniform float u_knee;

in vec2 v_uv;
out vec4 f;

void main() {
  vec3 c = texture(u_src, v_uv).rgb * 0.2;
  for (int i = 0; i < 4; i++) {
    vec2 s = vec2(float((i & 1) * 2 - 1), float((i >> 1) * 2 - 1));
    c += texture(u_src, v_uv + s * u_px * 1.0).rgb * 0.125;
    c += texture(u_src, v_uv + s * u_px * vec2(2.0, 0.6)).rgb * 0.075;
  }
  float m = max(c.r, max(c.g, c.b));
  f = vec4(c * smoothstep(0.0, u_knee, m), 1.0);
}
`;

export const UP_FS = /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D u_src;
uniform vec2 u_px;
uniform float u_mix;

in vec2 v_uv;
out vec4 f;

void main() {
  vec3 c = vec3(0.0);
  for (int i = -1; i <= 1; i++) {
    for (int j = -1; j <= 1; j++) {
      float w = float((2 - abs(i)) * (2 - abs(j))) / 16.0;
      c += texture(u_src, v_uv + vec2(float(i), float(j)) * u_px).rgb * w;
    }
  }
  f = vec4(c * u_mix, 1.0);
}
`;

export const FINAL_FS = /* glsl */ `#version 300 es
precision highp float;

uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_glow;
uniform float u_time;

in vec2 v_uv;
out vec4 f;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
  vec3 c = texture(u_scene, v_uv).rgb;
  c += texture(u_bloom, v_uv).rgb * u_glow;
  float m = max(c.r, max(c.g, c.b));
  float knee = m < 0.7 ? 1.0 : (0.7 + 0.3 * (1.0 - exp(-(m - 0.7) / 0.3))) / max(m, 1e-6);
  c *= knee;
  float n = hash(gl_FragCoord.xy + u_time) + hash(gl_FragCoord.yx - u_time) - 1.0;
  c = c + n / 255.0 * smoothstep(0.0, 0.01, m);
  // Subtle deep background vignette keeping focus centered on the rose
  f = vec4(max(c, 0.0), 1.0);
}
`;
