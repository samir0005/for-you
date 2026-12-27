"""The characters: every row of a sculpture quotes a line of its code."""
import inspect
import pathlib

import numpy as np

from .geometry import smooth

PITCH, LEFT = 14, 112           # character advance and margin, in pixels


class Quotes:
    """Real lines of the running program, in the order of the cues."""

    def __init__(self, timeline, below):
        self.timeline, self.below = timeline, below
        self.files, self.spans = {}, []
        for cue in timeline.cues:
            path = inspect.getsourcefile(cue.function)
            if path not in self.files:
                text = pathlib.Path(path).read_text("utf-8")
                self.files[path] = text.split("\n")
            body, first = inspect.getsourcelines(cue.function)
            self.spans.append((self.files[path], first, len(body)))

    def typed_line(self, t):
        """Characters of the line active at time t and where they start."""
        index, k = self.timeline.at(t)
        lines, first, count = self.spans[index]
        line = min(k * 1.06, 1.0) * (count - 1)
        n = first + int(round(line // 1 + smooth(0.55, 1.0, line % 1)))
        while n > 1 and len(lines[n - 1].replace(" ", "")) < 6:
            n -= 1
        text = lines[n - 1]
        columns = np.array([i for i, c in enumerate(text) if c != " "])
        x = LEFT + (columns + 0.5) * PITCH
        return "".join(text[i] for i in columns), x, self.below
