"""The rendering pipeline shared by every episode."""
import moderngl
import numpy as np

from . import glyphs, particles
from .camera import Camera
from .geometry import frames, smooth, triangles
from .pixels import PixelLayers
from .quotes import Quotes
from .sampling import Typeset
from .timeline import Timeline

WIDTH, HEIGHT = 1080, 1920

SHEET_VS = """
#version 410
in vec3 i_pos;
in vec3 i_info;   // solid, part, -
uniform mat4 u_vp;
uniform vec3 u_eye, u_forward;
out vec3 v_pos;
out float v_solid, v_z;
flat out int v_part;
void main() {
    gl_Position = u_vp * vec4(i_pos, 1.0);
    v_pos = i_pos; v_solid = i_info.x; v_part = int(i_info.y);
    v_z = dot(i_pos - u_eye, u_forward);
}
"""
SHEET_FS = """
#version 410
uniform vec3 u_palette[48];
uniform vec3 u_key;
uniform float u_fill, u_relief[16];
uniform vec3 u_eye;
in vec3 v_pos;
in float v_solid, v_z;
flat in int v_part;
layout(location = 0) out vec4 f_tint;
layout(location = 1) out float f_depth;
void main() {
    if (v_solid < 0.5) discard;
    vec3 n = normalize(cross(dFdx(v_pos), dFdy(v_pos)));
    float l = 0.25 + 0.75 * abs(dot(n, normalize(u_key)));
    vec3 tint = u_palette[v_part * 3] * u_fill * l;
    // lit cloth under the characters, so large ones keep the volume
    if (dot(n, u_eye - v_pos) < 0.0) n = -n;
    float lit = max(dot(n, normalize(u_key)), 0.0);
    float edge = 1.0 - max(dot(n, normalize(u_eye - v_pos)), 0.0);
    vec3 cloth = mix(u_palette[v_part * 3], u_palette[v_part * 3 + 1], lit);
    tint += cloth * u_relief[v_part] * (0.10 + lit + 0.5 * edge * edge * edge);
    f_tint = vec4(tint, 1.0);
    f_depth = v_z;
}
"""
SHADOW_FS = """
#version 410
in float v_solid;
void main() { if (v_solid < 0.5) discard; }
"""
SCREEN_VS = """
#version 410
in vec2 corner;
out vec2 uv;
void main() { uv = corner + 0.5; gl_Position = vec4(corner * 2.0, 0.0, 1.0); }
"""
DOWN_FS = """
#version 410
uniform sampler2D u_src;
uniform vec2 u_px;
uniform float u_knee;
in vec2 uv;
out vec4 f;
void main() {
    vec3 c = texture(u_src, uv).rgb * 0.2;
    for (int i = 0; i < 4; i++) {
        vec2 s = vec2(i % 2 * 2 - 1, i / 2 * 2 - 1);
        c += texture(u_src, uv + s * u_px * 1.0).rgb * 0.125;
        c += texture(u_src, uv + s * u_px * vec2(2.0, 0.6)).rgb * 0.075;
    }
    float m = max(c.r, max(c.g, c.b));
    f = vec4(c * smoothstep(0.0, u_knee, m), 1.0);
}
"""
UP_FS = """
#version 410
uniform sampler2D u_src;
uniform vec2 u_px;
uniform float u_mix;
in vec2 uv;
out vec4 f;
void main() {
    vec3 c = vec3(0.0);
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
        c += texture(u_src, uv + vec2(i, j) * u_px).rgb
             * float((2 - abs(i)) * (2 - abs(j))) / 16.0;
    f = vec4(c * u_mix, 1.0);
}
"""
FINAL_FS = """
#version 410
uniform sampler2D u_scene, u_bloom;
uniform float u_glow, u_time;
in vec2 uv;
out vec4 f;
float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main() {
    vec2 q = vec2(uv.x, 1.0 - uv.y);              // top row first
    ivec2 a = ivec2(q * vec2(textureSize(u_scene, 0)) - 0.5);
    vec3 c = vec3(0.0);
    for (int i = 0; i < 4; i++)
        c += texelFetch(u_scene, a + ivec2(i % 2, i / 2), 0).rgb * 0.25;
    c += texture(u_bloom, q).rgb * u_glow;
    float m = max(c.r, max(c.g, c.b));
    c *= (m < 0.7 ? 1.0 : (0.7 + 0.3 * (1.0 - exp(-(m - 0.7) / 0.3))) / m);
    float n = hash(gl_FragCoord.xy + u_time) + hash(gl_FragCoord.yx - u_time) - 1.0;
    f = vec4(c + n / 255.0 * smoothstep(0.0, 0.01, m), 1.0);
}
"""


class Studio:
    def __init__(self, episode, fps=30, oversample=2):
        self.ctx = moderngl.create_standalone_context(require=410)
        self.episode, self.ss = episode, oversample
        self.timeline = Timeline(episode.cues(), episode.duration, fps)
        self.quotes = Quotes(self.timeline, HEIGHT + 40)
        self.camera = Camera(WIDTH, HEIGHT, HEIGHT / 2, episode.fov)
        self.typeset()
        self.allocate()

    # ---- setup -----------------------------------------------------------
    def typeset(self):
        """Cover the finished object with characters, then schedule."""
        ep = self.episode
        rest, births = ep.pose(ep.rest_time), ep.births()
        text = self.text = Typeset(ep.parts, rest, births)
        rng = np.random.default_rng(7)
        self.seed = rng.random(text.count)
        text.birth += 0.22 * self.seed
        tones = np.concatenate([ep.tones()[p.name].reshape(-1)
                                for p in ep.parts])
        self.tone = text.gather(tones[:, None])[:, 0]
        self.gain = np.array([p.lift for p in ep.parts])[text.part]
        self.release = ep.releases(text, rng)
        # each row quotes the line of code active when it is typed
        self.chars = np.zeros(text.count)
        self.origin = np.zeros((text.count, 2))
        ends = np.r_[text.row_start[1:], text.count]
        for a, b in zip(text.row_start, ends):
            moment = np.median(text.birth[a:b])
            if ep.formed:       # quote the whole program, not one cue
                moment = rng.uniform(0, ep.duration)
            string, x, y = self.quotes.typed_line(max(moment, 0))
            if ep.formed:
                keep = [i for i, c in enumerate(string)
                        if c.isalnum() or c in ep.symbols]
                string = "".join(string[i] for i in keep) or "#"
                x = x[keep] if keep else x[:1]
            string = ep.parts[text.part[a]].chars or string
            x = np.resize(x, len(string))
            pick = text.column[a:b] % len(string)
            self.chars[a:b] = glyphs.layer(string)[pick]
            self.origin[a:b, 0] = x[pick]
            self.origin[a:b, 1] = y
        self.vertex_birth = np.concatenate(
            [births[p.name].reshape(-1) for p in ep.parts])
        self.vertex_part = np.concatenate(
            [np.full(births[p.name].size, i)
             for i, p in enumerate(ep.parts)])

    def allocate(self):
        ctx, s = self.ctx, self.ss
        self.big = (WIDTH * s, HEIGHT * s)
        self.scene = ctx.texture(self.big, 4, dtype="f2")
        self.depth = ctx.texture(self.big, 1, dtype="f4")
        self.depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.sheet_fbo = ctx.framebuffer(
            [self.scene, self.depth], ctx.depth_renderbuffer(self.big))
        self.scene_fbo = ctx.framebuffer([self.scene])
        self.shadow = ctx.depth_texture((2048, 2048))
        self.shadow.compare_func = ""
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow)
        self.final_fbo = ctx.framebuffer([ctx.texture((WIDTH, HEIGHT), 3)])
        self.chain = []
        w, h = WIDTH, HEIGHT
        for _ in range(7):
            w, h = max(w // 2, 2), max(h // 2, 2)
            tex = ctx.texture((w, h), 4, dtype="f2")
            tex.repeat_x = tex.repeat_y = False
            self.chain.append((tex, ctx.framebuffer([tex])))

        count = len(self.vertex_part)
        self.vertices = ctx.buffer(reserve=count * 24, dynamic=True)
        faces, base = [], 0
        for part in self.episode.parts:
            shape = self.text.shapes[part.name]
            faces.append(triangles(*shape) + base)
            base += int(np.prod(shape))
        index = ctx.buffer(np.concatenate(faces).astype("i4").tobytes())
        self.sheet = ctx.program(vertex_shader=SHEET_VS,
                                 fragment_shader=SHEET_FS)
        self.caster = ctx.program(vertex_shader=SHEET_VS,
                                  fragment_shader=SHADOW_FS)
        self.sheet_vao = ctx.vertex_array(
            self.sheet, [(self.vertices, "3f 3f", "i_pos", "i_info")], index)
        self.caster_vao = ctx.vertex_array(
            self.caster, [(self.vertices, "3f 3f", "i_pos", "i_info")], index)
        quad = ctx.buffer(glyphs.QUAD.tobytes())
        self.screen = {}
        for name, fs in (("down", DOWN_FS), ("up", UP_FS), ("final", FINAL_FS)):
            program = ctx.program(vertex_shader=SCREEN_VS, fragment_shader=fs)
            self.screen[name] = (program, ctx.vertex_array(
                program, [(quad, "2f", "corner")]))
        self.atlas = glyphs.Atlas(ctx, 72)
        self.ink = glyphs.sculpture_glyphs(ctx, self.text.count)
        self.pixels = PixelLayers(ctx, (WIDTH, HEIGHT), self.episode.cell)

    # ---- one frame -------------------------------------------------------
    def render_frame(self, frame):
        """Python objects in, one finished image out."""
        t = frame / self.timeline.fps
        self.camera.look(*self.episode.camera(t))
        pose = self.episode.pose(t)
        letters = self.place_letters(pose, t)
        self.cast_shadows(pose, t)
        self.draw_sheets()
        self.draw_letters(letters, t)
        glow = self.bloom()
        return self.composite(glow, t)

    def place_letters(self, pose, t):
        """Position, orient and light-tag every character."""
        text, parts = self.text, self.episode.parts
        flat = {k: [] for k in "PTN"}
        for part in parts:
            P = pose[part.name]
            T, N = frames(P)
            for key, field in zip("PTN", (P, T, N)):
                flat[key].append(field.reshape(-1, 3))
        P, T, N = (np.concatenate(flat[k]) for k in "PTN")
        self.points = P
        P, T, N = (text.gather(field) for field in (P, T, N))
        depth = self.camera.distance
        source = self.camera.unproject(*self.origin.T, depth)
        pos, alpha, k = particles.assemble(
            t, P, text.birth, source, self.seed)
        age = t - self.release
        gone, fade = particles.drift(age, pos, N, self.seed, t)
        back = smooth(3.6, 4.3, age)
        away = (age > 0) & (age < 3.5)
        pos = np.where(away[:, None], gone, pos)
        alpha = alpha * np.where(age > 3.5, back, fade)
        landing = 1 - smooth(0.7, 1, k)
        loose = np.where(away, smooth(0, 0.5, age), landing)
        tone = self.episode.tint(t, self.tone, text)
        gain, loose = self.episode.finish(t, self.gain, loose)
        alive = (alpha > 0.004) & (k > 0)
        rows = np.column_stack([
            pos, T, N, text.scale, self.chars, text.part, alpha,
            loose, self.seed, tone, gain])
        return rows[alive]

    def cast_shadows(self, pose, t):
        ep = self.episode
        solid = smooth(*ep.settle, t - self.vertex_birth)
        self.vertices.write(np.column_stack(
            [self.points, solid, self.vertex_part,
             np.zeros(len(solid))]).astype("f4"))
        self.light_vp = ep.lights.matrix(ep.light_target)
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        self.ctx.enable_only(moderngl.DEPTH_TEST)
        self.send(self.caster, u_vp=self.light_vp)
        self.caster_vao.render()

    def draw_sheets(self):
        """Dark sheets hide whatever lies behind the characters."""
        self.sheet_fbo.use()
        self.sheet_fbo.clear(99.0, depth=1.0)
        self.scene_fbo.clear()
        layers = self.episode.backdrop()
        if layers:
            self.scene_fbo.use()
            self.pixels.draw(layers)
        self.sheet_fbo.use()
        self.ctx.enable_only(moderngl.DEPTH_TEST)
        self.send(self.sheet, u_vp=self.camera.view_projection(),
                  u_eye=self.camera.eye, u_forward=self.camera.forward,
                  u_key=self.episode.lights.key,
                  u_palette=self.palette(), u_fill=self.episode.fill,
                  u_relief=self.each("relief"))
        self.sheet_vao.render()

    def draw_letters(self, letters, t):
        cam, lights, p = self.camera, self.episode.lights, self.ink.program
        self.scene_fbo.use()
        self.ctx.enable_only(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.atlas.texture.use(0)
        self.depth.use(1)
        self.shadow.use(2)
        self.send(p, u_atlas=0, u_depth=1, u_shadow=2,
                  u_vp=cam.view_projection(), u_eye=cam.eye,
                  u_forward=cam.forward, u_light_vp=self.light_vp,
                  u_key=lights.key, u_time=t, u_cell=glyphs.CELL,
                  u_gain=(lights.key_gain, lights.ambient, lights.rim,
                          lights.through),
                  u_px=(1 / self.big[0], 1 / self.big[1]),
                  u_focal=cam.focal * self.ss, u_palette=self.palette(),
                  u_gloss=self.each("gloss"), u_swap=self.episode.swap,
                  u_ramped=self.each("ramp"), u_life=self.episode.sparkle,
                  u_hollow=float(self.episode.hollow),
                  u_ramp=glyphs.layer(glyphs.RAMP),
                  u_dense=glyphs.layer(glyphs.DENSE),
                  u_sparse=glyphs.layer(glyphs.SPARSE))
        if len(letters):
            self.ink.draw(letters)

    def bloom(self):
        """Progressive blur down and back up a chain of textures."""
        self.ctx.enable_only(moderngl.NOTHING)
        program, vao = self.screen["down"]
        source = self.scene
        for i, (tex, fbo) in enumerate(self.chain):
            fbo.use()
            source.use(0)
            self.send(program, u_src=0, u_knee=0.25 if i == 0 else 1e-5,
                      u_px=(1 / source.width, 1 / source.height))
            vao.render(moderngl.TRIANGLE_STRIP)
            source = tex
        self.ctx.enable_only(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        program, vao = self.screen["up"]
        for (small, _), (_, fbo) in zip(self.chain[:0:-1],
                                        self.chain[-2::-1]):
            fbo.use()
            small.use(0)
            self.send(program, u_src=0, u_mix=self.episode.halo,
                      u_px=(1 / small.width, 1 / small.height))
            vao.render(moderngl.TRIANGLE_STRIP)
        return self.chain[0][0]

    def composite(self, glow, t):
        self.ctx.enable_only(moderngl.NOTHING)
        self.final_fbo.use()
        self.scene.use(0)
        glow.use(1)
        program, vao = self.screen["final"]
        self.send(program, u_scene=0, u_bloom=1, u_time=t,
                  u_glow=self.episode.glow)
        vao.render(moderngl.TRIANGLE_STRIP)
        return self.final_fbo.read(components=3, alignment=1)

    # ---- helpers ---------------------------------------------------------
    def palette(self):
        rows = [self.episode.palette[p.material] for p in self.episode.parts]
        flat = np.zeros((48, 3), "f4")
        flat[:len(rows) * 3] = np.reshape(rows, (-1, 3))
        return flat

    def each(self, name):
        """One setting of every part, as the shaders expect it."""
        flat = np.zeros(16, "f4")
        flat[:len(self.episode.parts)] = [
            getattr(p, name) for p in self.episode.parts]
        return flat

    @staticmethod
    def send(program, **uniforms):
        for name, value in uniforms.items():
            if name not in program:
                continue
            if isinstance(value, (int, float)):
                program[name].value = value
            else:
                value = np.asarray(value, "f4")
                value = value.T if value.shape == (4, 4) else value
                program[name].write(np.ascontiguousarray(value).tobytes())
