"""Pixel art behind the sculpture: palettes, dithering, layers.

An episode returns a list of (image, x, y): image is [rows, columns,
RGBA] from 0 to 1, x and y place its top left corner in final pixels.
Every image pixel becomes a crisp square of `cell` final pixels.
"""
import moderngl
import numpy as np

from .glyphs import QUAD


def bayer(n=8):
    """Ordered dithering matrix, values between 0 and 1."""
    m = np.zeros((1, 1))
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


def hexes(*codes):
    """Palette from '#rrggbb' strings, dark to light."""
    return np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
                     for c in codes])


def dither(value, palette, strength=1.0):
    """Turn a smooth 0..1 image into a few flat colours."""
    rows, columns = value.shape
    grid = np.tile(bayer(), (rows // 8 + 1, columns // 8 + 1))
    grid = 0.5 + (grid[:rows, :columns] - 0.5) * strength
    index = np.floor(np.clip(value, 0, 1) * (len(palette) - 1) + grid)
    return palette[np.clip(index, 0, len(palette) - 1).astype(int)]


LAYER_VS = """
#version 410
in vec2 corner;
uniform vec4 u_box;          // left, top, width, height in pixels
uniform vec2 u_size;
out vec2 v_uv;
void main() {
    v_uv = corner + 0.5;
    vec2 at = u_box.xy + v_uv * u_box.zw;
    vec2 p = at / u_size;
    gl_Position = vec4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
}
"""
LAYER_FS = """
#version 410
uniform sampler2D u_image;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 c = texture(u_image, v_uv);
    f_color = vec4(c.rgb * c.a, c.a);
}
"""


class PixelLayers:
    """Draws the layers back to front, before the sculpture."""

    def __init__(self, ctx, size, cell):
        self.ctx, self.size, self.cell = ctx, size, cell
        self.program = ctx.program(vertex_shader=LAYER_VS,
                                   fragment_shader=LAYER_FS)
        self.program["u_size"].value = size
        self.vao = ctx.vertex_array(
            self.program, [(ctx.buffer(QUAD.tobytes()), "2f", "corner")])
        self.textures = {}

    def draw(self, layers):
        self.ctx.enable_only(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        for slot, (image, x, y) in enumerate(layers):
            rows, columns = image.shape[:2]
            key = slot, rows, columns
            if key not in self.textures:
                texture = self.ctx.texture((columns, rows), 4, alignment=1)
                texture.filter = moderngl.NEAREST, moderngl.NEAREST
                texture.repeat_x = texture.repeat_y = False
                self.textures[key] = texture
            pixels = np.clip(image * 255 + 0.5, 0, 255).astype("u1")
            self.textures[key].write(pixels.tobytes())
            self.textures[key].use(0)
            self.program["u_box"].value = (
                x, y, columns * self.cell, rows * self.cell)
            self.vao.render(moderngl.TRIANGLE_STRIP)
