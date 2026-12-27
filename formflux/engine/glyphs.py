"""Glyph rendering: font atlases and GPU-instanced characters."""
import pathlib

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import lighting

ROOT = pathlib.Path(__file__).resolve().parent.parent
FONT = ROOT / "fonts" / "DejaVuSansMono-Bold.ttf"
CELL = 1.3                      # atlas cell / font size
SOLID = 95                      # extra layer after printable ASCII
DENSE = "@#%&$8WM"              # strongest light
SYMBOLS = "@#$%&*+=<>[]{}"      # allowed besides letters and digits
SPARSE = "+=<>{}[]"             # deepest shade
RAMP = ".:=+*#%@"               # shade to light, for Part.ramp


def layer(chars):
    """Atlas layer of each character of a string."""
    codes = np.array([ord(c) for c in chars])
    return np.where(codes == ord("█"), SOLID, np.clip(codes - 32, 0, 94))


class Atlas:
    """Printable ASCII baked in a mip-mapped texture array."""

    def __init__(self, ctx, size):
        self.cell = int(round(size * CELL / 2)) * 2
        font = ImageFont.truetype(str(FONT), size)
        ascent, descent = font.getmetrics()
        x = (self.cell - font.getlength("0")) / 2
        y = (self.cell - ascent - descent) / 2
        sheets = np.zeros((96, self.cell, self.cell), np.uint8)
        for i in range(95):
            image = Image.new("L", (self.cell, self.cell))
            ImageDraw.Draw(image).text((x, y), chr(32 + i), 255, font)
            sheets[i] = np.asarray(image)
        sheets[SOLID] = 255
        self.texture = ctx.texture_array(
            (self.cell, self.cell, 96), 1, sheets.tobytes())
        self.texture.build_mipmaps()
        self.texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR,
                               moderngl.LINEAR)
        self.texture.anisotropy = 8.0


SCULPTURE_VS = """
#version 410
""" + lighting.GLSL + """
in vec2 corner;
in vec3 i_pos, i_tan, i_nrm;
in vec4 i_a;    // scale, char, part, alpha
in vec4 i_b;    // loose, seed, tone, gain
uniform mat4 u_vp;
uniform vec3 u_eye, u_forward;
uniform vec3 u_palette[48];
uniform float u_gloss[16];
uniform float u_time, u_cell, u_focal;
uniform float u_dense[8], u_sparse[8];
uniform vec2 u_swap;
uniform float u_ramp[8], u_ramped[16], u_life, u_hollow;
out vec2 v_uv;
flat out float v_layer;
flat out vec4 v_color;

float hash(float x) { return fract(sin(x * 91.345) * 47453.5453); }

void main() {
    float loose = i_b.x, seed = i_b.y, tone = max(i_b.z, 0.0);
    vec3 V = normalize(u_eye - i_pos);
    vec3 N = normalize(i_nrm), T = normalize(i_tan);
    if (dot(N, V) < 0.0) { N = -N; T = -T; }     // never mirrored
    float facing = dot(N, V);

    // lie on the surface, leaning slightly towards the reader
    vec3 N2 = normalize(mix(N, V, mix(0.38, 0.85, loose)));
    vec3 T2 = normalize(T - N2 * dot(T, N2));
    vec3 B2 = cross(N2, T2);

    vec4 clip = u_vp * vec4(i_pos, 1.0);
    vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
    float z = dot(i_pos - u_eye, u_forward);

    // whole characters are hidden, never cut
    float seen = 0.0, reach = i_a.x * u_focal / z * 0.32;
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
        float d = textureLod(u_depth, uv + vec2(i, j) * reach * u_px, 0.0).r;
        seen += step(z - 0.009 - 0.016 * (1.0 - facing), d);
    }
    seen = smoothstep(3.5, 7.0, seen);

    // one light sample per character
    vec3 L = normalize(u_key);
    float nl = dot(N, L);
    float sh = shadow(i_pos, N * sign(nl));
    float ao = cavity(uv, z, 0.17 * u_hollow * u_focal / z);
    float key = max(nl, 0.0) * sh + u_gain.w * max(-nl, 0.0) * (0.4 + 0.6 * sh);
    float rim = pow(max(1.0 - facing, 0.0), 2.5) * (0.35 + 0.65 * sh);
    float lit = (u_gain.y + u_gain.x * key + u_gain.z * rim) * mix(0.26, 1.0, ao * ao);
    // brushed metal: the text direction is the brushing direction
    float across = dot(T, normalize(L + V));
    float shine = pow(max(1.0 - across * across, 0.0), 40.0);
    lit += u_gloss[int(i_a.z)] * shine * (0.25 + 0.75 * sh) * ao;
    lit = mix(lit, 0.70, loose);

    // shimmer and rare re-typed characters
    float beat = sin(u_time * (1.5 + 3.0 * seed) + seed * 80.0);
    float spark = pow(max(beat, 0.0), 24.0) * step(0.86, hash(seed * 7.0));
    float ch = i_a.y;
    int pick = int(hash(seed * 3.1) * 8.0);
    if (loose < 0.5) {
        if (lit > 1.02 && seed > u_swap.x) ch = u_dense[pick];
        if (lit < 0.20 && seed > u_swap.y) ch = u_sparse[pick];
    }
    if (u_ramped[int(i_a.z)] > 0.5) {            // light picks the character
        // from the slope alone: shadows never make characters flicker
        float slope = u_gain.y + u_gain.x * max(nl, -0.35 * nl);
        float step = (slope * i_b.w - 0.22) * 8.4 + (seed - 0.5) * 1.5;
        ch = u_ramp[int(clamp(step, 0.0, 7.0))];
    }
    float tick = floor(u_time * 9.0 + seed * 9.0);
    if (hash(tick * 0.17 + seed * 13.0) > 1.0 - 0.015 * u_life)
        ch = 1.0 + floor(hash(tick + seed) * 93.0);

    int m = int(i_a.z) * 3;
    vec3 body = mix(u_palette[m + 1], u_palette[m + 2], tone);
    vec3 color = mix(u_palette[m], body, smoothstep(0.05, 0.75, lit));
    color *= (0.30 + 1.05 * lit) * (1.0 + min(i_b.z, 0.0));  // tone < 0: dark
    color = mix(color, vec3(dot(color, vec3(0.33))) * 1.5, 0.22 * smoothstep(0.9, 1.5, lit));
    // rows seen edge-on overlap: share their light
    color *= mix(clamp(facing * 1.5, 0.30, 1.0), 1.0, loose);
    color *= i_b.w * (1.0 + 1.6 * spark * u_life);

    float size = i_a.x * u_cell * mix(0.92, 1.10, smoothstep(0.2, 1.1, lit));
    vec3 world = i_pos + V * 0.012 + (T2 * corner.x + B2 * corner.y) * size;
    gl_Position = u_vp * vec4(world, 1.0);
    float alpha = i_a.w * seen * smoothstep(0.02, 0.22, facing + loose);
    if (alpha < 0.004) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_uv = vec2(corner.x + 0.5, 0.5 - corner.y);
    v_layer = ch;
    v_color = vec4(color, alpha);
}
"""

SCULPTURE_FS = """
#version 410
uniform sampler2DArray u_atlas;
in vec2 v_uv;
flat in float v_layer;
flat in vec4 v_color;
out vec4 f_color;
void main() {
    float ink = texture(u_atlas, vec3(v_uv, v_layer), -0.6).r;
    f_color = vec4(v_color.rgb * v_color.a * ink, 1.0);
}
"""

QUAD = np.array([[-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5]], "f4")


class Instanced:
    """One draw call for any number of characters."""

    def __init__(self, ctx, vs, fs, layout, names, stride, capacity):
        self.program = ctx.program(vertex_shader=vs, fragment_shader=fs)
        self.buffer = ctx.buffer(reserve=capacity * stride * 4, dynamic=True)
        self.vao = ctx.vertex_array(self.program, [
            (ctx.buffer(QUAD.tobytes()), "2f", "corner"),
            (self.buffer, layout + "/i", *names)])

    def draw(self, data):
        self.buffer.orphan()
        self.buffer.write(np.ascontiguousarray(data, "f4"))
        self.vao.render(moderngl.TRIANGLE_STRIP, instances=len(data))


def sculpture_glyphs(ctx, capacity):
    return Instanced(ctx, SCULPTURE_VS, SCULPTURE_FS, "3f 3f 3f 4f 4f",
                     ("i_pos", "i_tan", "i_nrm", "i_a", "i_b"), 17, capacity)
