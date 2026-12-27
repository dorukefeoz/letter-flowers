"""A field of tulips at night, planted with i love you in every language."""
import math

import numpy as np
import torch

import bloom
from bloom import CELL_H, CELL_W, DEV, FOCAL, STAGE_H, T, W, look, sheet, smooth, unit, write_rows

# ---- change these ----
ORANGE = (1.00, 0.24, 0.02)
AMBER = (1.00, 0.56, 0.10)
HEART = (1.00, 0.76, 0.62)
GREEN = (0.04, 0.42, 0.24)
FAR = 80                    # how deep the field is

bloom.AIR.update(seed=23, dim=(0.20, 0.17, 0.62), pale=(0.52, 0.60, 1.00), wide=0.62, tall=1.9)
bloom.TONES.update(string=(255, 200, 130), number=(170, 180, 255), keyword=(255, 122, 40),
                   name=(255, 228, 200), operator=(200, 150, 110), line=(62, 34, 14))


# ---- one tulip, at any level of detail ----
class Petals:
    """Six petals in a cup. fine: size of the letters."""

    def __init__(self, fine):
        self.cw, self.ch = CELL_W * fine, CELL_H * fine
        cols = {k: [] for k in "x y c az out yn rim".split()}
        for n in range(6):
            x, y, c = write_rows(0.43, 1.05, self.cw, self.ch, 3 * n)
            yn = y / 1.05
            close = np.clip((yn - 0.46) / 0.54, 0, 1) ** 2.3
            edge = 0.43 * np.clip(yn / 0.36, 0, 1) ** 0.5 * (1 - close) ** 0.72
            keep = np.abs(x) < edge
            row = dict(x=x, y=y, c=c, az=n * math.pi / 3, out=n % 2, yn=yn, rim=np.abs(x) / np.maximum(edge, 1e-6))
            for k, v in row.items():
                cols[k].append(np.broadcast_to(v, x.shape)[keep])
        for k, v in cols.items():
            setattr(self, k, T(np.concatenate(v)))
        pale = ((self.rim - 0.62) / 0.38).clamp(0, 1) * 0.8 + 0.25 * self.yn
        self.col = torch.lerp(T(ORANGE), T(AMBER), pale.clamp(0, 1)[:, None]) * (0.62 + 0.38 * self.yn[:, None])
        self.born = 1.0 + 1.5 * self.yn

    def shape(self, x, y, f):
        o, rad = 0.45 * f.open, math.pi / 180
        base, tip = rad * (50 - 16 * o - 4 * self.out), rad * (113 - (12 + 10 * self.out) * o)
        turn = tip - base
        a = base + turn * y / 1.05
        r = 0.03 + 0.03 * self.out + 1.05 / turn * (a.sin() - base.sin())
        h = 1.05 / turn * (base.cos() - a.cos())
        rho = 0.27 + 0.10 * o + 0.03 * self.out
        side, lift = rho * torch.sin(x / rho), rho * (1 - torch.cos(x / rho))
        r, h = r - a.sin() * lift, h + a.cos() * lift
        az = self.az + f.spin
        p = torch.stack([r * az.cos() + side * az.sin(), h, r * az.sin() - side * az.cos()], -1) * f.size[..., None]
        # tip the whole cup the way its stem leans
        up = unit(torch.stack([2 * f.lean[:, 0], f.tall[:, 0], 2 * f.lean[:, 1]], -1))
        right = unit(torch.stack([up[:, 1], -up[:, 0], 0 * up[:, 0]], -1))
        M = torch.stack([right, up, torch.linalg.cross(right, up)], 1)
        return p @ M + f.head[:, None]


class Green:
    """A stem and two long leaves."""

    def __init__(self, fine):
        self.cw, self.ch = CELL_W * fine, CELL_H * fine
        n, sides = max(4, int(1 / self.cw)), max(4, round(0.226 / self.ch))
        s, k = np.meshgrid((np.arange(n) + 0.5) / n, np.arange(sides))
        i = np.arange(n * sides)
        c1 = np.concatenate([bloom.line(n, 7 * j) for j in range(sides)])
        x, y, c2 = write_rows(0.10, 1.0, self.cw, self.ch)
        keep = np.abs(x) < 0.10 * np.sin(np.pi * np.clip(y, 0, 1) ** 0.7) ** 0.7
        x, y, c2 = x[keep], y[keep], c2[keep]
        self.stem = len(i)
        self.x = T(np.r_[k.ravel() / sides * 2 * math.pi, x, x])
        self.y = T(np.r_[s.ravel(), y, y])
        self.side = T(np.r_[0 * i, 0 * x + 1, 0 * x - 1])
        self.c = T(np.r_[c1, c2, c2])
        self.dx = T(np.r_[0 * i + math.pi / sides, 0 * x + self.cw / 2, 0 * x + self.cw / 2])
        self.dy = T(np.r_[0 * i + 0.5 / n, 0 * x + self.ch / 2, 0 * x + self.ch / 2])
        self.col = T(GREEN) * (0.75 + 0.5 * self.y[:, None])
        self.born = self.y + 0.25 * self.side.abs()

    def shape(self, x, y, f):
        lean = f.lean[:, None] * (y * y)[None, :, None]
        a = x + f.spin
        stem = torch.stack([lean[..., 0] + 0.036 * a.cos(), f.tall * y, lean[..., 1] + 0.036 * a.sin()], -1)
        az = f.spin * 1.7 + math.pi / 2 * self.side
        out = 0.05 + 0.42 * y ** 1.6 + 0.8 * x.abs()
        leaf = torch.stack([out * az.cos() - x * az.sin() + 0.5 * lean[..., 0], 1.12 * f.tall * (y - 0.22 * y ** 4),
                            out * az.sin() + x * az.cos() + 0.5 * lean[..., 1]], -1)
        return torch.where(self.side[None, :, None] == 0, stem, leaf) + f.root[:, None]


class Some:
    """The flowers of one level of detail, as they are at time t."""

    def __init__(self, field, pick, t):
        x, z = field.x[pick], field.z[pick]
        gust = 0.6 + 0.4 * torch.sin(0.23 * x - 0.31 * z - 1.1 * t)
        self.lean = torch.stack([0.10 * torch.sin(1.7 * t + 0.5 * x + 0.35 * z) * gust + 0.05 * gust,
                                 0.05 * torch.sin(1.3 * t + 0.4 * z)], -1) + field.tilt[pick]
        self.root = torch.stack([x, 0 * x, z], -1)
        self.tall, self.size = field.tall[pick, None], field.size[pick, None]
        self.head = self.root + torch.stack([self.lean[:, 0], self.tall[:, 0], self.lean[:, 1]], -1)
        self.spin, self.start = field.spin[pick, None], field.start[pick, None]
        k = ((t - self.start - 1.4) / 1.9).clamp(0, 1)
        self.open = k * k * (3 - 2 * k)


# ---- growth ----
def grown(P, U, V, col, c, born, t):
    """Letters that are already written; the newest still glow hot."""
    age = t - born
    m = age > 0
    age = age[m][:, None]
    size = (age / 0.35).clamp(0, 1)
    size = size * (2 - size)
    hot = torch.lerp(col[m], T([1.0, 0.50, 0.16]) * col[m].amax(1, keepdim=True).clamp(0.2, 1), 0.85 * torch.exp(-age / 0.5)) * (1 + 2.2 * torch.exp(-age / 0.4))
    return P[m], U[m] * size, V[m] * size, hot, c[m].long()


def wave_out(d):
    """When the wave of growth reaches distance d."""
    return np.interp(d, [0, 1.5, 4, 8, 14, 30, FAR + 10], [1.6, 2.1, 2.9, 4.2, 5.7, 7.6, 9.9])


def soil():
    """The ground is a page: rows of text that get larger with distance."""
    out, d, j = [], -0.9, 0
    while d < FAR:
        h = 0.074 * (1 + max(d, 0) / 5)
        w = 0.56 * h
        n = int((1.2 + 0.36 * max(d, 0)) / w)
        i = np.arange(-n, n)
        x = (i + 0.5) * w
        c = bloom.line(2 * n, j - 3)
        page = 0.11 * (d + 0.45) / 0.074 + 1.0 * (x + 0.33) - 0.45      # typed, line by line
        late = wave_out(max(d, 0)) - 0.5 + 0.10 * np.abs(x) / (1 + d / 8 if d > 0 else 1)
        k = smooth(0.4, 1.4, d)
        born = (1 - k) * page + k * late
        out.append(np.stack([x, 0 * x, 0 * x - d, 0 * x + w / 2, 0 * x + h / 2, c, born], 1))
        d, j = d + h, j + 1
    a = T(np.concatenate(out))
    zero = 0 * a[:, 0]
    dim = torch.exp(-(-a[:, 2]).clamp_min(0) / 2.5)[:, None]
    col = torch.lerp(T([0.11, 0.06, 0.22]), T([1.0, 0.42, 0.08]), dim)
    col = col * torch.where(a[:, 5:6] == 0, 0.25, 1.0)
    return a[:, :3], torch.stack([a[:, 3], zero, zero], -1), torch.stack([zero, zero, -a[:, 4]], -1), \
        col, a[:, 5] * (1 + bloom.SIDES), a[:, 6]


def windmill(t, at=(8.5, 0.0, -78.0), start=8.4):
    """Written on the horizon, from the ground to the tips of its sails."""
    def tower(x, y):
        r = 2.3 - 0.13 * y
        a = x / 2.0
        return T(at) + torch.stack([r * a.sin(), y, r * a.cos()], -1)

    warm, cool = T([0.95, 0.46, 0.20]), T([1.0, 0.74, 0.46])
    parts = [sheet(tower, 3.1, 8.6, lambda x, y: warm * (0.55 + 0.05 * y[:, None]), scale=5,
                   born=lambda x, y: start + 1.5 * y / 8.6),
             sheet(lambda x, y: T(at) + torch.stack([(1.25 - 0.62 * y) * (x / 0.7).sin(), 8.5 + y, (1.25 - 0.62 * y) * (x / 0.7).cos()], -1),
                   1.1, 1.8, lambda x, y: cool.expand(len(x), 3), scale=4, born=lambda x, y: start + 1.5 + 0.2 * y)]
    for k in range(4):
        a = 0.32 * t + k * math.pi / 2 + 0.4
        u, v = T([math.cos(a), math.sin(a), 0]), T([-math.sin(a), math.cos(a), 0])
        hub = T(at) + T([0, 8.9, 2.2])
        parts.append(sheet(lambda x, y: hub + v * y[:, None] + u * (x + 0.45)[:, None], 0.75, 6.4,
                           lambda x, y: cool.expand(len(x), 3) * 1.1, scale=4,
                           keep=lambda x, y: (y > 1.2) | (np.abs(x + 0.45) < 0.2),
                           born=lambda x, y: start + 1.9 + 0.22 * y))
    return [grown(*p, t) for p in parts]


# ---- the field ----
class Field:
    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        keys = np.array([  # time, eye x y z, target x y z
            (0.0, 0.00, 1.06, 0.62, 0.00, 0.00, 0.27),
            (1.0, 0.00, 1.02, 0.40, 0.00, 0.00, 0.00),
            (3.1, 0.00, 0.80, -0.15, 0.00, 0.42, -3.20),
            (5.0, 0.04, 0.98, -2.60, 0.00, 1.05, -8.60),
            (7.3, -0.04, 1.75, -7.20, 0.00, 1.35, -16.0),
            (9.3, 0.00, 6.50, -9.20, 0.00, 2.20, -36.0),
            (11.6, 0.00, 12.0, -9.00, 0.00, 3.40, -49.0),
            (15.0, 0.00, 13.4, -9.60, 0.00, 4.10, -49.6)])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])
        rng = np.random.default_rng(bloom.SEED)
        rows = np.arange(0.78, 34, 0.86)
        x, z = np.meshgrid(np.r_[-rows[::-1], rows], -np.arange(0.9, FAR, 0.80))
        x, z = x.ravel(), z.ravel()
        x = np.where((z < -13) & (np.abs(x) < 34), x - np.sign(x) * 0.35, x)       # the footpath ends here
        x, z = x + rng.normal(0, 0.07, x.shape), z + rng.normal(0, 0.12, x.shape)

        # how close does the camera ever get to each flower?
        near = np.full(x.shape, 1e9)
        for t in np.arange(1.5, 15.01, 0.1):
            p = self.path(t)
            eye, R = (a.cpu().numpy() for a in look(p[:3], p[3:]))
            v = (np.stack([x, 0 * x + 1.2, z], 1) - eye) @ R.T
            seen = (v[:, 2] > 0.2) & (np.abs(v[:, 0]) < v[:, 2] * W / 2 / FOCAL + 0.9) \
                & (np.abs(v[:, 1]) < v[:, 2] * STAGE_H / 2 / FOCAL + 1.6)
            near = np.where(seen, np.minimum(near, v[:, 2]), near)
        k = near < 1e8
        x, z, near = x[k], z[k], near[k]

        # a heart, drawn as the last camera sees it
        eye, R = (a.cpu().numpy() for a in look(self.path(15.0)[:3], self.path(15.0)[3:]))
        v = (np.stack([x, 0 * x + 1.5, z], 1) - eye) @ R.T
        hx, hy = v[:, 0] / v[:, 2] / 0.150, -(v[:, 1] / v[:, 2] - 0.120) / 0.130
        heart = (hx ** 2 + hy ** 2 - 0.72) ** 3 - 1.5 * hx ** 2 * hy ** 3 < 0

        n = len(x)
        self.x, self.z, self.heart, self.d = T(x), T(z), T(heart), T(-z)
        self.tall, self.size = T(rng.uniform(1.0, 1.28, n)), T(rng.uniform(0.80, 0.95, n))
        self.spin, self.tilt = T(rng.uniform(0, 6.28, n)), T(rng.normal(0, 0.06, (n, 2)))
        self.tone = T(rng.uniform(0.72, 1.12, n))
        self.start = T(wave_out(-z) + rng.uniform(0, 0.5, n))
        sizes = np.array([0.74, 1.1, 1.6, 2.4, 3.6, 5.2])
        level = np.clip(np.searchsorted(sizes, near * 0.105, side="right") - 1, 0, 5)
        self.level, self.parts = T(level), [(Petals(f), Green(f)) for f in sizes]
        self.soil = soil()
        print(n, "tulips,", int(heart.sum()), "in the heart", np.bincount(level), flush=True)

    def cells(self, t, eye, R):
        out = [grown(*self.soil, t)] + (windmill(t) if t > 8.4 else [])
        v = (torch.stack([self.x, 0 * self.x + 1.0, self.z], -1) - eye) @ R.T
        seen = (v[:, 2] > -0.6) & (v[:, 0].abs() < v[:, 2].clamp_min(0) * W / 2 / FOCAL + 1.2) \
            & (v[:, 1].abs() < v[:, 2].clamp_min(0) * STAGE_H / 2 / FOCAL + 2.0) & (self.start < t)
        sweep = (t - 11.3 - 1.7 * ((self.d - 22) / 50).clamp(-0.3, 1.2))       # light runs to the horizon
        lit = (sweep / 0.6).clamp(0, 1)
        flash = 1.5 * torch.exp(-((sweep - 0.25) / 0.28) ** 2)
        for level, parts in enumerate(self.parts):
            pick = (seen & (self.level == level)).nonzero()[:, 0]
            if not len(pick):
                continue
            f = Some(self, pick, t)
            for part in parts:
                P = part.shape(part.x, part.y, f)
                dx, dy = getattr(part, "dx", part.cw / 2), getattr(part, "dy", part.ch / 2)
                U, V = part.shape(part.x + dx, part.y, f) - P, part.shape(part.x, part.y + dy, f) - P
                if part is parts[1]:                      # letters on a stem run upwards
                    s = part.stem
                    U, V = torch.cat([V[:, :s], U[:, s:]], 1), torch.cat([-U[:, :s], V[:, s:]], 1)
                col = part.col[None] * self.tone[pick, None, None]
                if part is parts[0]:
                    h, l = self.heart[pick, None, None], lit[pick, None, None]
                    col = torch.lerp(col, T(HEART) * (0.95 + 0.75 * part.yn[None, :, None]), h * l)
                    col = col * (1 - 0.45 * (1 - h) * l) * (1 + flash[pick, None, None])
                n = torch.arange(P[..., 0].numel(), device=DEV, dtype=torch.float64)
                born = f.start + part.born + 0.2 * torch.frac(n * 0.6180339887).float().view(P.shape[:2])
                out.append(grown(P, U, V, col.expand_as(P), part.c.expand(P.shape[:2]), born, t))
        return out

    def shot(self, t):
        p = self.path(t)
        eye, R = look(p[:3], p[3:])
        return bloom.draw(self.cells(t, eye, R), (eye, R), (10.0, 90.0), deep=True)

    def frame(self, t):
        p = self.path(t)
        near = float(np.linalg.norm(p[:3] - p[3:]))
        img, emit, cover = bloom.expose(self.shot, t, near, lambda t: look(self.path(t)[:3], self.path(t)[3:]))
        stage = bloom.finish(img, emit * (1 + 0.45 * smooth(1.0, 6.0, near)), 1 + 1.3 * math.exp(-near / 1.5))
        fall = (p[1] - p[4]) / math.hypot(p[0] - p[3], p[2] - p[5])
        horizon = 0.5 - fall * FOCAL / STAGE_H
        pan = horizon - 0.14                      # the sky moves with the horizon
        above = ((horizon - torch.linspace(0, 1, STAGE_H, device=DEV)) / 0.05 + 1).clamp(0, 1)
        sky = (bloom.smoke(t, pan) + bloom.sparkles(t, 46, pan)).clamp(0, 1) * above[:, None]
        return bloom.develop(stage + (1 - stage) * sky * (1 - cover), t)


if __name__ == "__main__":
    bloom.main(Field, "field.mp4")
