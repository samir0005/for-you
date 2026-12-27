# FORM//FLUX

Python code that types itself into animated 3D sculptures (1080x1920, 30 FPS, 15 or 20 s).
Every character you see is a real character of the code that draws it.
In the bouquet, light picks the character instead, from `.` in the shade to `@` in full light.

![The six sculptures: rose, butterfly, watch, cherry tree, astronaut, bouquet](preview.jpg)

## Requirements

- A computer running macOS, Windows or Linux, with a graphics card and driver that support OpenGL 4.1.
- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 for you.
- [Git](https://git-scm.com/downloads), or download the ZIP from the green Code button.

ffmpeg and the font come with the project. Made on a Mac with Apple Silicon.

## Install

The commands are the same on every system. On Windows, type them in PowerShell.

    git clone https://github.com/Sxnjiq/formflux.git
    cd formflux
    uv venv --python 3.12
    uv pip install -r requirements.txt

## Render

    uv run render.py rose            # out/formflux_rose.mp4
    uv run render.py butterfly
    uv run render.py watch
    uv run render.py cherry          # OBJECT_001, 20 s
    uv run render.py astronaut       # OBJECT_005, 20 s
    uv run render.py bouquet         # OBJECT_006, 15 s
    uv run render.py rose --still 9.5 12    # PNG frames for a quick look

No window opens: the progress is printed, then the video is saved in the `out` folder.
The videos have no sound.

## Engine (never changes between episodes)

| File | Role |
|---|---|
| `engine/geometry.py` | Curved sheets, tubes, ellipsoids, normals, curvature |
| `engine/sampling.py` | Lays rows of text over the surfaces |
| `engine/glyphs.py` | Font atlas, GPU instancing, per-character shading |
| `engine/particles.py` | Flight of the characters, detachment |
| `engine/camera.py`, `engine/lighting.py` | Camera, key/rim light, shadows, occlusion |
| `engine/quotes.py` | The lines of code the characters come from |
| `engine/pixels.py` | Optional pixel-art layers behind the sculpture: palettes, dithering |
| `engine/timeline.py` | Which function is quoted, and when |
| `engine/renderer.py`, `engine/export.py` | Frame pipeline, bloom, H.264 |

## New episode

Copy `episodes/butterfly.py`, then register the class in `EPISODES` in `render.py`.
An episode defines: `parts`, `palette`, `cues()`, `pose(t)`, `births()`, `tones()`, `camera(t)`.

Options for an object that is complete from the first frame (see `episodes/cherry.py`):
`formed = True`, `Part(single=True)` for one character per petal or star, `finish()` for live
brightness. The tree's shape is the `seed` of
`generate_cherry_tree()`; the number of falling petals is `self.grip` in `plant()`.

Other options: `tint()` changes each character's colour live, and `settle` delays the moment a new
surface starts hiding what is behind it. For large, readable characters, `relief` on a `Part` puts
softly lit cloth behind them, `symbols` keeps more punctuation from the code, and `swap` limits how
many characters turn into `@#%`. For a pixel-art background, `backdrop()` returns a list of
`(image, x, y)` layers, drawn back to front as squares of `cell` pixels. In `chars`, `█` gives a
solid square instead of a character. All of these are used in `episodes/astronaut.py`, except `settle`.

For a surface drawn by the light (see `episodes/bouquet.py`): `ramp=1` on a `Part` picks each
character from `.` in the shade to `@` in full light, `even=True` lays evenly spaced rows, `sparkle = 0`
stops characters from twinkling, and `hollow` shortens the shade inside folds. The roses are the
`ROSES` table: colour, place, size, opening and hour.

## License

MIT, see [LICENSE](LICENSE): use it, change it, share it, and keep the copyright notice.
The font in `fonts/` is DejaVu Sans Mono, under [its own free license](fonts/LICENSE_DEJAVU.txt).
