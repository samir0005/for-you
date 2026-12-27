"""Timeline: which function is being quoted, and when."""
from dataclasses import dataclass
from typing import Callable


@dataclass
class Cue:
    start: float
    function: Callable   # the real function, quoted from its real file
    status: str          # what it is doing


class Timeline:
    def __init__(self, cues, duration=15.0, fps=30):
        self.cues = sorted(cues, key=lambda c: c.start)
        self.duration, self.fps = duration, fps
        self.frames = round(duration * fps)

    def at(self, t):
        """Active cue index and its progress from 0 to 1."""
        index = 0
        for i, cue in enumerate(self.cues):
            if t >= cue.start:
                index = i
        ends = [c.start for c in self.cues[1:]] + [self.duration]
        start = self.cues[index].start
        k = (t - start) / (ends[index] - start)
        return index, min(max(k, 0.0), 1.0)
