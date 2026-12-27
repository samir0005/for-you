"""What an episode must provide. The engine does everything else."""
import numpy as np

from .glyphs import SYMBOLS
from .lighting import Lights


class Episode:
    title = "untitled"
    duration = 15.0
    fov = 26.0
    parts = []              # list[Part]
    palette = {}            # material -> (shade, deep, pale) colours
    lights = Lights()
    light_target = (0.0, 0.0, 0.0)
    rest_time = 11.0        # pose used to typeset the characters
    fill = 0.20             # tint of the sheet behind the characters
    glow, halo = 0.20, 0.95  # bloom strength and spread
    cell = 5                 # size of one pixel-art pixel
    formed = False          # True: complete from the very first frame
    settle = (0.45, 0.80)   # when a new surface starts hiding things
    symbols = SYMBOLS       # kept from the code, with letters and digits
    swap = (0.62, -1.0)     # lower: more characters become @#% or +=<
    sparkle = 1.0           # sparkle and re-typed characters, 0 = none
    hollow = 1.0            # reach of the shade inside folds
    drift_from, drift_until, drift_share = 8.0, 14.0, 0.035

    def cues(self):
        """Which function the characters quote, and when."""
        raise NotImplementedError

    def pose(self, t):
        """{part: P[n, nu, nv, 3]} at time t."""
        raise NotImplementedError

    def births(self):
        """{part: second at which each vertex is typed}."""
        raise NotImplementedError

    def tones(self):
        """{part: 0 deep colour .. 1 pale colour}."""
        raise NotImplementedError

    def camera(self, t):
        """Eye, target, roll."""
        raise NotImplementedError

    def finish(self, t, gain, loose):
        """Last word on each character's brightness and freedom."""
        return gain, loose

    def tint(self, t, tone, text):
        """Last word on each character's colour (deep .. pale)."""
        return tone

    def backdrop(self):
        """Pixel-art layers behind the pose just computed, or None."""
        return None

    def releases(self, text, rng):
        """When (if ever) each character detaches."""
        when = rng.uniform(self.drift_from, self.drift_until, text.count)
        return np.where(rng.random(text.count) < self.drift_share,
                        when, np.inf)
