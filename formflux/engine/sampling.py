"""ASCII sampling: lay lines of text over real 3D surfaces."""
import numpy as np

from .geometry import curvature, smooth

ADVANCE = 0.66   # character width / height
LEADING = 0.86   # row pitch / height


def lay_text(sheet, size, density, bend, thin=False):
    """Typeset one curved sheet; returns u, v, scale, row."""
    nu, nv, _ = sheet.shape
    grid_u = np.arange(nu)
    # arc length along v: how many rows fit on this sheet?
    step = np.linalg.norm(np.diff(sheet, axis=1), axis=-1)
    rise = np.r_[0, np.cumsum(step.max(axis=0))]
    rows = max(int(rise[-1] * density / (size * LEADING)), 2)
    # how many rows really fit below each point, column by column
    fit = np.cumsum(np.c_[0 * step[:, :1], step], axis=1)
    fit = fit * density / (size * LEADING)
    if thin:
        fit = fit * max(rows / max(fit.max(), 1e-6), 1)
    below = np.zeros(nu)
    heights = (np.arange(rows) + 0.5) / rows * rise[-1]
    row_v = np.interp(heights, rise, np.arange(nv))
    out = []
    for row, v in enumerate(row_v):
        j = min(int(v), nv - 2)
        f = v - j
        line = sheet[:, j] * (1 - f) + sheet[:, j + 1] * f
        # tight curves receive more, smaller characters
        pack = density * (1 + 0.35 * smooth(2, 14, bend[:, j]))
        run = np.linalg.norm(np.diff(line, axis=0), axis=1)
        run = run * (pack[1:] + pack[:-1]) / 2
        walk = np.r_[0, np.cumsum(run)]
        count = int(walk[-1] / (size * ADVANCE))
        if count < 1:
            continue
        at = (np.arange(count) + 0.5) / count * walk[-1]
        u = np.interp(at, walk, grid_u)
        scale = size / np.interp(u, grid_u, pack)
        # where the sheet narrows, skip rows instead of overlapping
        here = fit[:, j] * (1 - f) + fit[:, j + 1] * f + 0.5
        room = np.interp(u, grid_u, here) // 1
        keep = room > np.interp(u, grid_u, below) // 1
        below = here
        line = np.stack([u, np.full(count, v), scale,
                         np.full(count, float(row))])
        out.append(line[:, keep])
    return np.concatenate(out, axis=1)


def lay_rows(sheet, size, density):
    """Evenly spaced rows, each as long as the sheet is wide there."""
    nu, nv, _ = sheet.shape
    spine = np.linalg.norm(np.diff(sheet[nu // 2], axis=0), axis=-1)
    rise = np.r_[0, np.cumsum(spine)]
    rows = max(int(rise[-1] * density / (size * LEADING)), 2)
    heights = (np.arange(rows) + 0.5) / rows * rise[-1]
    out = []
    for row, v in enumerate(np.interp(heights, rise, np.arange(nv))):
        j = min(int(v), nv - 2)
        line = sheet[:, j] * (1 - v + j) + sheet[:, j + 1] * (v - j)
        run = np.linalg.norm(np.diff(line, axis=0), axis=1)
        walk = np.r_[0, np.cumsum(run)]
        count = max(int(walk[-1] * density / (size * ADVANCE)), 1)
        at = (np.arange(count) + 0.5) / count * walk[-1]
        out.append(np.stack([np.interp(at, walk, np.arange(nu)),
                             np.full(count, v),
                             np.full(count, size / density),
                             np.full(count, float(row))]))
    return np.concatenate(out, axis=1)


def lay_single(sheets, first_row, run=48):
    """One character in the middle of each small sheet."""
    n, nu, nv, _ = sheets.shape
    height = np.linalg.norm(
        sheets[:, nu // 2, -1] - sheets[:, nu // 2, 0], axis=-1)
    middle = np.ones(n)
    return np.stack([middle * (nu - 1) / 2, middle * (nv - 1) / 2,
                     height, first_row + np.arange(n) // run])


class Typeset:
    """All characters of a sculpture, bound to (sheet, u, v)."""

    def __init__(self, parts, rest, births):
        chunks, self.shapes, offset, row_base = [], {}, 0, 0
        for index, part in enumerate(parts):
            P = rest[part.name]
            n, nu, nv, _ = P.shape
            self.shapes[part.name] = (n, nu, nv)
            if part.single:
                u, v, scale, row = lay_single(P, row_base)
                chunks.append(np.stack([
                    u, v, scale, row, offset + np.arange(n) * nu * nv,
                    np.full(n, nv), np.full(n, index)]))
                row_base = int(row.max()) + 1
                offset += n * nu * nv
                continue
            bend = curvature(P)
            for k in range(n):
                if part.even:
                    u, v, scale, row = lay_rows(
                        P[k], part.glyph, part.density)
                else:
                    u, v, scale, row = lay_text(
                        P[k], part.glyph, part.density, bend[k],
                        part.thin)
                if not len(u):
                    continue
                chunks.append(np.stack([
                    u, v, scale, row + row_base,
                    np.full(len(u), offset + k * nu * nv),
                    np.full(len(u), nv),
                    np.full(len(u), index)]))
                row_base += int(row.max()) + 1
            offset += n * nu * nv
        u, v, self.scale, row, base, nv, part = np.concatenate(chunks, 1)
        self.row = row.astype(int)
        self.part = part.astype(int)
        self.count = len(u)
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        base, nv = base.astype(int), nv.astype(int)
        i = base + iu * nv + iv
        fu, fv = u - iu, v - iv
        self.corner = np.stack([i, i + 1, i + nv, i + nv + 1], 1)
        self.weight = np.stack([(1 - fu) * (1 - fv), (1 - fu) * fv,
                                fu * (1 - fv), fu * fv], 1)
        flat = np.concatenate([births[p.name].reshape(-1) for p in parts])
        self.birth = self.gather(flat[:, None])[:, 0]
        starts = np.flatnonzero(np.r_[True, np.diff(self.row) != 0])
        self.column = np.arange(self.count) - np.repeat(
            starts, np.diff(np.r_[starts, self.count]))
        self.row_start = starts

    def gather(self, field):
        """Bilinear lookup of a per-vertex field at each character."""
        return np.einsum("ijk,ij->ik", field[self.corner], self.weight)
