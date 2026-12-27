"""A peony bouquet whose every petal says i love you, in every language."""
import math

import numpy as np
import torch

import bloom
from bloom import CELL_H, CELL_W, GOLDEN, Flower, Scene, T, leaf, write_rows

# ---- change these ----
PINK_DEEP = (0.42, 0.00, 0.13)
PINK_MID = (1.00, 0.06, 0.48)
PINK_TIP = (1.00, 0.34, 0.70)


class Petals:
    """Many petals, stored as one flat list of letters."""

    def __init__(self, rng, count=78):
        cols = {k: [] for k in "x y c az q L W p yn".split()}
        for n in range(count):
            q = (n + 0.5) / count
            L = 0.34 + 0.74 * q ** 0.8 * rng.uniform(0.93, 1.07)
            half = 0.17 + 0.45 * q ** 0.9
            x, y, c = write_rows(half, L, shift=int(rng.integers(18)))
            phase = rng.uniform(0, 6.28)
            yn = y / (L * (1 - 0.09 * np.abs(np.sin(2.6 * x / half + phase))))
            tip = np.clip((yn - 0.60) / 0.40, 0, 1)
            edge = half * np.clip(yn, 0, 1) ** 0.5 * np.sqrt(1 - tip ** 2)
            keep = (np.abs(x) < edge) & (yn < 1)
            row = dict(x=x, y=y, c=c, yn=yn, az=n * GOLDEN + rng.normal(0, 0.12),
                       q=q, L=L, W=half, p=phase)
            for k, v in row.items():
                cols[k].append(np.broadcast_to(v, x.shape)[keep])
        for k, v in cols.items():
            setattr(self, k, T(np.concatenate(v)))
        self.c = self.c.long()

    def bend(self, x, y, bloom):
        """Curl a flat petal into place. bloom: 0 = bud, 1 = open."""
        q = self.q
        o = ((bloom * 1.5 - (1 - q) * 0.5).clamp(0, 1))
        o = o * o * (3 - 2 * o)
        rad = math.pi / 180
        base = rad * torch.lerp(66 - 14 * q, 84 - 74 * q ** 1.2, o)
        tip = rad * torch.lerp(126 + 6 * q, 138 - 82 * q ** 1.7, o)
        turn = tip - base
        turn = turn + 1e-3 * (turn.abs() < 1e-3)
        a = base + turn * y / self.L
        r = 0.02 + 0.10 * q + self.L / turn * (a.sin() - base.sin())
        h = 0.05 * (1 - q) + self.L / turn * (base.cos() - a.cos())
        rho = torch.lerp(0.24 + 0.16 * q, 0.26 + 0.62 * q, o)
        side = rho * torch.sin(x / rho)
        lift = rho * (1 - torch.cos(x / rho))
        f = (y / self.L) ** 2.5
        lift = lift + f * (0.035 * torch.sin(7 * x / self.W + self.p)
                           + 0.018 * torch.sin(15 * x / self.W + 2 * self.p))
        r, h = r - a.sin() * lift, h + a.cos() * lift
        ca, sa = self.az.cos(), self.az.sin()
        return torch.stack([r * ca + side * sa, r * sa - side * ca, h], -1)

    def cells(self, bloom, size=1.0):
        P = self.bend(self.x, self.y, bloom)
        U = self.bend(self.x + CELL_W / 2, self.y, bloom) - P
        V = self.bend(self.x, self.y + CELL_H / 2, bloom) - P
        k = (self.yn.clamp(0, 1) ** 1.5)[:, None]
        deep, mid, tip = T(PINK_DEEP), T(PINK_MID), T(PINK_TIP)
        col = torch.lerp(deep, mid, (k * 1.7).clamp(0, 1))
        rim = ((k - 0.62) / 0.38).clamp(0, 1)
        col = torch.lerp(col, tip, rim * 0.85)
        vein = torch.sin(self.x / self.W * 24 + self.p)[:, None] ** 2
        col = col * (0.78 + 0.22 * vein)
        born = 0.75 * self.yn + 0.25 * (1 - self.q)
        return P * size, U * size, V * size, col, self.c, born


SPOTS = [  # angle around the bouquet, size, when its stem starts, lighter or deeper pink
    (None, 1.00, 4.1, 0.00), (0.00, 0.80, 5.0, 0.24), (1.05, 0.84, 2.8, 0.10), (2.05, 0.80, 1.2, 0.30),
    (3.14, 0.74, 0.0, 0.00), (4.23, 0.80, 1.7, 0.12), (5.23, 0.84, 3.3, 0.32)]


def build():
    rng = np.random.default_rng(bloom.SEED)
    models, flowers = [Petals(rng) for _ in range(3)], []
    for i, (a, size, start, pale) in enumerate(SPOTS):
        at, axis = (0.0, 0.30, 0.95), (0.0, 0.42, 1.0)
        if a is not None:
            at = (0.98 * math.sin(a), 0.30 + 0.80 * math.cos(a), 0.62 - 0.34 * math.cos(a))
            axis = (0.75 * math.sin(a), 0.30 + 0.62 * math.cos(a), 0.8)
        flowers.append(Flower(models[i % 3], at, axis, size, start, pale, spin=1.3 * i, tuck=0.10))
    leaves = [leaf((0.9 * math.sin(a), 0.05 + 0.62 * math.cos(a), 0.12), (math.sin(a), 0.75 * math.cos(a) + 0.12, 0.30),
                   1.12, 0.22, start=7.6 + 1.3 * math.cos(a))
              for a in np.linspace(0.5, 0.5 + 2 * math.pi, 10, endpoint=False) if math.cos(a) < 0.95]      # none behind the top flower
    return Scene(flowers, leaves)


if __name__ == "__main__":
    bloom.main(build, "bouquet.mp4")
