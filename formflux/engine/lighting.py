"""Lighting rig. Light is evaluated once per character, on the GPU."""
from dataclasses import dataclass

import numpy as np

from .geometry import unit


@dataclass
class Lights:
    key: tuple = (-0.55, 0.85, 0.75)   # direction towards the light
    key_gain: float = 1.05
    ambient: float = 0.30
    rim: float = 0.55
    through: float = 0.30              # light leaking through thin sheets
    span: float = 2.6                  # half size of the shadow frustum

    def matrix(self, target):
        """Orthographic view from the key light, for the shadow map."""
        d = unit(np.asarray(self.key, float))
        right = unit(np.cross([0, 1, 0], d))
        up = np.cross(d, right)
        m = np.eye(4)
        m[:3, :3] = np.stack([right, up, -d]) / self.span
        m[2, :3] /= 2
        m[:3, 3] = -m[:3, :3] @ np.asarray(target, float)
        return m


GLSL = """
uniform sampler2D u_shadow;
uniform sampler2D u_depth;
uniform mat4 u_light_vp;
uniform vec3 u_key;
uniform vec4 u_gain;      // key, ambient, rim, through
uniform vec2 u_px;        // one render pixel in uv units

float shadow(vec3 p, vec3 n) {
    vec4 q = u_light_vp * vec4(p + n * 0.03, 1.0);
    vec3 s = q.xyz * 0.5 + 0.5;
    float sum = 0.0;
    for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
        float d = textureLod(u_shadow, s.xy + vec2(i, j) * 0.004, 0.0).r;
        sum += step(s.z - 0.006, d);
    }
    return sum / 9.0;
}

// screen-space occlusion around one character
float cavity(vec2 uv, float z, float radius) {
    float sum = 0.0;
    for (int i = 0; i < 16; i++) {
        float a = float(i) * 2.39996, r = sqrt((float(i) + 0.5) / 16.0);
        vec2 o = vec2(cos(a), sin(a)) * r * radius;
        float d = textureLod(u_depth, uv + o * u_px, 0.0).r;
        float gap = z - d;
        sum += smoothstep(0.03, 0.18, gap) * (1.0 - smoothstep(0.5, 1.4, gap));
    }
    return 1.0 - sum / 16.0;
}
"""
