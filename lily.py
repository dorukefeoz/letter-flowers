"""Fireworks over a sleeping town. Every burst is a lily, every trail is its stem."""
import math

import numpy as np
import torch

import bloom
from bloom import CELL_H, CELL_W, DEV, T, curve, grown, look, place, sheet, smooth, tube, write_rows

# ---- change these ----
WHITE = (0.86, 0.80, 0.74)
CHAMPAGNE = (1.00, 0.70, 0.44)
GOLD = (1.00, 0.60, 0.14)
THROAT = (0.42, 0.56, 0.10)
STEM = (0.20, 0.27, 0.09)
NIGHT = (0.022, 0.034, 0.088)
SNOW = (0.105, 0.135, 0.235)
HOT = (1.00, 0.62, 0.20)
GROUND = -3.05

bloom.AIR.update(seed=77, dim=(0.07, 0.10, 0.34), pale=(0.74, 0.60, 0.52), wide=1.2, tall=0.80)
bloom.TONES.update(string=(255, 214, 140), number=(255, 236, 190), keyword=(255, 178, 64),
                   name=(255, 244, 222), operator=(170, 160, 190), line=(60, 48, 26))


# ---- the flower ----
class Lily:
    """Six long petals that roll back, six golden stamens and a pistil."""

    def __init__(self, fine=0.66):
        self.cw, self.ch = CELL_W * fine, CELL_H * fine
        cols = {k: [] for k in "x y c yn ang L W a m b kind rim".split()}
        parts = [(90 + 120 * k, 1.00, 0.185, 20, 62, 158, 0) for k in range(3)]             # behind, narrow
        parts += [(30 + 120 * k, 0.97, 0.255, 18, 56, 142, 1) for k in range(3)]            # in front, wide
        parts += [(60 * k + 12, 0.66, 0.013, 9, 26, 40, 2) for k in range(6)]               # stamens
        parts += [(200, 0.76, 0.014, 3, 8, 14, 3)]                                          # pistil
        for n, (ang, L, half, a, m, b, kind) in enumerate(parts):
            x, y, c = write_rows(half if kind < 2 else 0.05, L, self.cw, self.ch, 3 * n)
            yn = y / L
            if kind < 2:
                edge = half * np.sin(np.pi * np.clip(yn, 0, 1) ** 0.84) ** 0.72
            else:                                                       # a thread with a thick tip
                edge = np.where(yn > 0.90, 0.045 if kind == 2 else 0.032, half)
            keep = np.abs(x) < edge
            row = dict(x=x, y=y, c=c, yn=yn, ang=math.radians(ang), L=L, W=half, a=a, m=m, b=b, kind=kind,
                       rim=np.abs(x) / np.maximum(edge, 1e-6))
            for k, v in row.items():
                cols[k].append(np.broadcast_to(v, x.shape)[keep])
        for k, v in cols.items():
            setattr(self, k, T(np.concatenate(v)))
        yn, rim, kind = self.yn[:, None], self.rim[:, None], self.kind[:, None]
        rib = torch.exp(-(self.x / 0.022) ** 2)[:, None] * (1 - yn).clamp_min(0) ** 0.5
        self.throat = torch.exp(-(yn / 0.17) ** 2)
        self.rib = 0.75 * rib
        dots = (torch.sin(self.x * 95 + 1) * torch.sin(self.y * 62))[:, None] > 0.55
        self.dots = (dots & (yn > 0.14) & (yn < 0.46) & (rim < 0.75)).float()
        self.shape = 0.72 + 0.28 * rim ** 2 + 0.10 * torch.sin(self.x / self.W * 11)[:, None] ** 2
        tip = (yn > 0.90).float()
        self.thread = torch.where(kind == 2, torch.lerp(T((0.80, 0.78, 0.42)), T((1.0, 0.30, 0.03)) * 1.35, tip), T((0.50, 0.56, 0.22)))
        self.petal = (kind < 2).float()

    def bend(self, x, y, o):
        """Each petal follows two arcs: a trumpet, then a tip that rolls back."""
        rad = math.pi / 180
        a = rad * (3 + (self.a - 3) * o)
        m = rad * (9 + (self.m - 9) * o)
        b = rad * (4 + (self.b - 4) * o)
        s1, s2 = 0.52 * self.L, 0.48 * self.L
        k1, k2 = (m - a) / s1 + 1e-3, (b - m) / s2 + 1.7e-3
        u, v = y.clamp(max=s1), (y - s1).clamp_min(0)
        p, q = a + k1 * u, m + 1e-3 * s1 + k2 * v
        q0 = m + 1e-3 * s1
        r = 0.018 + (a.cos() - p.cos()) / k1 + (q0.cos() - q.cos()) / k2
        f = (p.sin() - a.sin()) / k1 + (q.sin() - q0.sin()) / k2
        th = torch.where(y < s1, p, q)
        flat = self.petal[:, 0]
        x = x * (1 - flat * 0.55 * (1 - o))
        lift = flat * (1.15 * x * x / self.W.clamp_min(0.05) + 0.022 * torch.sin(3.4 * y / self.L * math.pi + self.ang)
                       * (x / self.W.clamp_min(0.05)) ** 2 * o - 0.012 * torch.exp(-(x / 0.02) ** 2))
        r, f = r - th.cos() * lift, f + th.sin() * lift
        f = f + torch.where(self.kind == 1, 0.014, 0.0)
        ca, sa = self.ang.cos(), self.ang.sin()
        return torch.stack([r * ca + x * sa, r * sa - x * ca, f], -1)

    def cells(self, o, size, tint):
        P = self.bend(self.x, self.y, o)
        U = self.bend(self.x + self.cw / 2, self.y, o) - P
        V = self.bend(self.x, self.y + self.ch / 2, o) - P
        col = T(tint) * self.shape
        col = torch.lerp(col, T(GOLD), self.rib)
        col = torch.lerp(col, T((0.95, 0.36, 0.04)), 0.85 * self.dots)
        col = torch.lerp(col, T(THROAT), 0.70 * self.throat)
        col = torch.where(self.petal > 0, col, self.thread)
        return P * size, U * size, V * size, col, self.c.long(), 0.42 * self.yn


# ---- the town ----
def house(x0, z0, w, d, h, gable, rng):
    """Four walls with lit windows and a snowy roof. Returns walls, windows and roof."""
    top, seed, out = h + gable, rng.uniform(0, 50), []
    wake = 0.9 + 0.12 * abs(x0) + 0.16 * abs(z0 - 0.9)

    def paint(x, y):
        gx, gy = x / 0.15, y / 0.20
        inside = ((gx % 1 - 0.5).abs() < 0.27) & ((gy % 1 - 0.5).abs() < 0.30) & (y > 0.10) & (y < h) & (x.abs() < w)
        lucky = torch.frac(torch.sin(gx.floor() * 12.9 + gy.floor() * 78.2 + seed) * 4375.5).abs() > 0.58
        return torch.where((inside & lucky)[:, None], T(GOLD) * 1.05 + 1.0, T(NIGHT))       # +1 marks a window

    born = lambda x, y: wake + 1.1 * y / top
    front = lambda x, y: torch.stack([x0 + x, GROUND + y, 0 * x + z0 + d / 2], -1)
    out.append(sheet(front, w / 2, top, paint, lambda x, y: np.abs(x) < w / 2 * np.minimum(1, (top - y) / gable), 0.8, born))
    for s in (-1, 1):
        wall = lambda x, y, s=s: torch.stack([0 * x + x0 + s * w / 2, GROUND + y, z0 - s * x], -1)
        out.append(sheet(wall, d / 2, h, paint, None, 0.8, born))
        slope = math.hypot(w / 2, gable)
        roof = lambda x, y, s=s: torch.stack([x0 + s * (w / 2 + 0.03) * (1 - y / slope), GROUND + h + gable * y / slope, z0 - s * x], -1)
        out.append(sheet(roof, d / 2 + 0.03, slope, lambda x, y: T(SNOW).expand(len(x), 3), None, 0.8,
                         lambda x, y: wake + 1.1 * (h + gable * y / slope) / top))
    return out


def town(rng):
    parts = []
    for z in (0.35, -0.75, -1.9, -3.1, -4.4):
        x = -5.2 + rng.uniform(0, 0.4)
        while x < 5.2:
            w = rng.uniform(0.42, 0.72)
            h = rng.uniform(0.26, 0.48) + 0.07 * (0.35 - z)
            if not (z > 0 and abs(x + w / 2 + 0.35) < 0.85):            # the square where the fuse lies
                parts += house(x + w / 2, z + rng.uniform(-0.1, 0.1), w, 0.62, h, rng.uniform(0.16, 0.30), rng)
            x += w + rng.uniform(0.05, 0.22)
    parts += house(1.45, -1.3, 0.36, 0.36, 1.15, 0.75, rng)              # the church tower
    square = lambda x, y: torch.stack([x - 0.35, 0 * x + GROUND + 0.40, 1.35 - y], -1)
    front = lambda x, y: torch.stack([x - 0.35, GROUND + y, 0 * x + 1.35], -1)
    glow = lambda x, y: torch.where((((x / 0.19) % 1 - 0.5).abs() < 0.22)[:, None] & (((y - 0.2).abs() < 0.075))[:, None], T(GOLD) * 1.05 + 1.0, T(NIGHT))
    parts.append(sheet(front, 0.95, 0.40, glow, None, 0.8, lambda x, y: -1.0 + 0.8 * x.abs() + y))
    parts.append(sheet(square, 0.95, 1.1, lambda x, y: T(SNOW).expand(len(x), 3) * 0.55, None, 1.0,
                       lambda x, y: -1.0 + 0.8 * x.abs() + 0.4 * y))
    return tuple(torch.cat(c) for c in zip(*parts))


# ---- fire ----
def embers(P, light, size, tone):
    """Free letters that face the camera."""
    n, o = len(P), np.zeros(len(P))
    text = np.resize(np.concatenate([bloom.line(60, 3 * k) for k in range(12)]), n)
    size = size * (light > 0.01)
    return T(P), T(np.stack([size * 0.58, o, o], 1)), T(np.stack([o, size, o], 1)), \
        T(tone) * T(light)[:, None], torch.as_tensor(text, device=DEV).long() * (1 + bloom.SIDES)


class Burst:
    """Letters thrown out of one point; every one drags a short tail behind it."""

    def __init__(self, at, start, reach, count, rng, tone=GOLD, life=2.3):
        d = rng.normal(size=(count, 3))
        self.d = d / np.linalg.norm(d, axis=1, keepdims=True) * rng.uniform(0.82, 1.08, (count, 1)) * reach
        self.at, self.start, self.tone, self.life = np.array(at), start, tone, life * rng.uniform(0.7, 1.0, count)
        self.phase = rng.uniform(0, 6.28, count)

    def cells(self, t, tail=7):
        if not self.start < t < self.start + 2.4:
            return []
        P, L, S = [], [], []
        for k in range(tail):
            a = np.maximum(t - self.start - 0.050 * k, 0)
            left = np.clip(1 - (t - self.start) / self.life, 0, 1)
            P.append(self.at + self.d * (1 - np.exp(-2.4 * a)) - np.array([0, 0.20, 0]) * a * a)
            L.append(2.0 * left ** 1.2 * 0.72 ** k * (0.75 + 0.25 * np.sin(17 * t + self.phase)))
            S.append(0.024 * (0.4 + 0.6 * left) * 0.93 ** k)
        return [embers(np.concatenate(P), np.concatenate(L), np.concatenate(S), self.tone)]


class Rocket:
    """A sentence that burns its way up, and leaves a stem behind."""

    def __init__(self, points, start, seconds, rng, radius=0.026, slow=1.7, spray=1.0, color=STEM):
        self.way, self.length = curve(points)
        self.start, self.seconds, self.slow = start, seconds, slow
        P, U, V, col, c, s = tube(self.way, self.length, radius, 0.0, 1.0, color, 0.8)
        self.stem = P, U, V, col, c, start + seconds * (1 - (1 - s.clamp(0, 1)) ** (1 / slow))
        n = int(150 * seconds)
        self.when = start + seconds * np.sort(rng.uniform(0, 1, n))
        self.push, self.life = rng.normal(size=(n, 3)) * [0.20, 0.16, 0.20] * spray, rng.uniform(0.25, 0.85, n) * spray ** 0.5
        self.grain = 0.013 * spray

    def head(self, t):
        u = np.clip((t - self.start) / self.seconds, 0, 1)
        s = (1 - (1 - u) ** self.slow) * 499
        return np.stack([np.interp(s, np.arange(500), self.way[:, k]) for k in range(3)], -1)

    def sparks(self, t):
        age = t - self.when
        m = (age > 0) & (age < self.life)
        if not m.any():
            return []
        a, left = age[m][:, None], 1 - (age / self.life)[m]
        P = self.head(self.when[m]) + self.push[m] * a - np.array([0, 0.5, 0]) * a * a
        return [embers(P, 2.4 * left, self.grain * (0.5 + left), GOLD)]


# ---- the scene ----
FLOWERS = [  # where it bursts, where it looks, size, when, colour
    ((0.00, 0.55, 0.85), (0.02, 0.05, 1.0), 1.22, 2.75, WHITE),
    ((-1.28, 0.10, 0.45), (-0.50, -0.10, 1.0), 1.05, 4.10, CHAMPAGNE),
    ((1.30, 0.16, 0.42), (0.50, -0.08, 1.0), 1.05, 4.75, WHITE),
    ((-0.72, 1.62, 0.25), (-0.28, 0.34, 1.0), 1.08, 5.70, WHITE),
    ((0.82, 1.66, 0.22), (0.32, 0.34, 1.0), 1.04, 6.30, CHAMPAGNE),
    ((-1.86, 1.22, -0.25), (-0.72, 0.22, 1.0), 0.92, 7.05, WHITE),
    ((1.92, 1.26, -0.28), (0.74, 0.22, 1.0), 0.92, 7.60, WHITE),
    ((0.04, 2.62, -0.25), (0.02, 0.62, 1.0), 1.00, 8.35, WHITE),
    ((-0.66, -0.62, 0.80), (-0.34, -0.42, 1.0), 0.82, 9.05, WHITE),
    ((0.68, -0.60, 0.80), (0.34, -0.42, 1.0), 0.82, 9.45, CHAMPAGNE)]
KNOT = np.array([0.0, -1.62, 0.42])


def breath(rng, sprays=130, each=16):
    """Baby's breath: thin twigs that crackle into hundreds of tiny white blossoms."""
    spots, twigs, puffs = [], [], []
    while len(spots) < sprays:                                          # spread the sprays evenly over the bouquet
        a, r = rng.uniform(0, 6.28, 24), np.sqrt(rng.uniform(0, 1, 24))
        tries = np.stack([2.45 * r * np.cos(a), 0.98 + 1.95 * r * np.sin(a), rng.uniform(-0.35, 0.55, 24)], 1)
        tries = tries[tries[:, 1] > -0.95 + 0.25 * np.abs(tries[:, 0])]
        gap = [min([9] + [np.hypot(*(q - s)[:2]) for s in spots]) for q in tries]
        spots.append(tries[int(np.argmax(gap))])
    face = np.array([np.array(at) + 0.42 * size * np.array(a) / np.linalg.norm(a) for at, a, size, _, _ in FLOWERS])
    wide = np.array([f[2] for f in FLOWERS])
    room = lambda q: np.hypot(*(np.asarray(q)[:2] - face[:, :2]).T) / wide  # distance to every lily, in lily sizes
    level = lambda q: np.average(face[:, 2], weights=np.exp(-5 * room(q)))  # how far forward the lilies sit here
    inner = []
    while len(inner) < 110:                                             # the dark gaps between the lilies
        tries = np.stack([rng.uniform(-1.75, 1.75, 60), rng.uniform(-1.05, 2.45, 60)], 1)
        tries = [q for q in tries if room(q).min() > 0.56 and np.hypot(q[0] / 1.75, (q[1] - 0.75) / 1.75) < 1]
        gap = [min([9] + [np.hypot(*(q - s[:2])) for s in inner]) for q in tries]
        if tries:
            q = tries[int(np.argmax(gap))]
            inner.append(np.array([*q, level(q) - 0.12]))
    for i, q in enumerate(spots + inner):
        filler = i >= len(spots)
        out = (q - KNOT) / np.linalg.norm(q - KNOT)
        node, start = q - 0.42 * out, 4.6 + 1.15 * (q[1] + 0.9) + rng.uniform(0, 1.0)
        node[2] = -0.62 + 0.1 * q[2]                                    # twigs run behind the lilies
        way, length = curve([KNOT + rng.normal(0, 0.03, 3) - [0, 0, 0.05], KNOT + 0.5 * (node - KNOT) + [0.06 * q[0], -0.06, -0.12], node], 120)
        twigs.append(tube(way, length, 0.007, start, 1.0, STEM, 0.40))
        for _ in range(7 if filler else each):
            for _ in range(60):                                         # look for a gap between the lilies
                tip = q * [0.93, 1, 1] + rng.normal(size=3) * [0.30, 0.26, 0.18] + [0, 0, 0.12]
                if filler:                                              # sits right between the petals
                    tip = q + rng.normal(size=3) * [0.10, 0.10, 0.07]
                    if room(tip).min() > 0.50:
                        break
                    continue
                if -1.05 + 0.32 * abs(tip[0]) < tip[1] < 2.98 and all(np.hypot(*(tip - np.array(at))[:2]) > (0.66 if tip[2] < at[2] - 0.1 else 0.80) * size
                                         for at, _, size, _, _ in FLOWERS):
                    break
            else:
                continue
            begin = start + 0.9 + rng.uniform(0, 0.5)
            stalk, l2 = curve([node, (node + tip) / 2 + 0.05 * out, tip], 40)
            twigs.append(tube(stalk, l2, 0.0045, begin, 0.4, STEM, 0.30))
            n, size = 40, rng.uniform(0.042, 0.078)
            k = np.arange(n) + 0.5
            high, turn = 1 - 2 * k / n, k * bloom.GOLDEN
            d = np.stack([np.sqrt(1 - high ** 2) * np.cos(turn), high, np.sqrt(1 - high ** 2) * np.sin(turn)], 1)
            u = np.cross(d, rng.normal(size=(n, 3)))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            puffs.append(np.concatenate([tip + d * size * rng.uniform(0.6, 1.1, (n, 1)), u * 0.0105, np.cross(d, u) * 0.0170,
                                         np.full((n, 1), begin + 0.4) + 0.15 * (1 - high[:, None]), np.full((n, 1), rng.uniform(0, 6.28))], 1))
    a = T(np.concatenate(puffs))
    text = np.resize(np.concatenate([bloom.line(60, 3 * k) for k in range(12)]), len(a))
    text = torch.as_tensor(np.where(text == 0, bloom.CODE["♥"][0], text), device=DEV).long() * (1 + bloom.SIDES)
    return tuple(torch.cat(c) for c in zip(*twigs)), \
        (a[:, :3], a[:, 3:6], a[:, 6:9], T((0.98, 0.95, 1.02)).expand(len(a), 3), text, a[:, 9]), a[:, 10]


class Night:
    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        keys = np.array([  # time, eye x y z, target x y z
            (0.0, -0.52, -2.51, 1.31, -0.515, -2.55, 0.90),
            (0.75, -0.46, -2.50, 1.33, -0.465, -2.548, 0.90),
            (1.4, -0.02, -2.42, 1.95, -0.02, -2.38, 0.85),
            (2.1, 0.30, -2.20, 3.90, 0.00, -1.45, 0.65),
            (2.8, 0.75, -2.00, 5.90, 0.00, -0.20, 0.50),
            (4.4, 1.90, -1.70, 7.60, 0.00, -0.20, 0.30),
            (7.0, 0.90, -1.20, 9.60, 0.00, 0.12, 0.10),
            (10.0, -1.90, -0.50, 10.60, 0.00, 0.12, 0.00),
            (12.5, -1.00, 0.30, 11.30, 0.00, 0.20, 0.00),
            (15.0, 0.70, 0.90, 11.00, 0.00, 0.24, 0.00)])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])
        rng = np.random.default_rng(bloom.SEED + 20)
        self.model, self.town = Lily(), town(rng)
        col = self.town[3]
        self.window = (col[:, :1] >= 1.5).float()
        fuse = Rocket([(-0.95, -2.57, 0.90), (-0.50, -2.55, 0.90), (-0.05, -2.57, 0.90)], -1.15, 2.4, rng, 0.024, 1.0, 0.36, (0.62, 0.40, 0.12))
        self.rockets, self.bursts = [fuse], []
        for n, (at, axis, size, when, tint) in enumerate(FLOWERS):
            p, a = np.array(at), np.array(axis) / np.linalg.norm(axis)
            if n == 0:
                points = [(-0.05, -2.57, 0.90), (0.05, -2.45, 0.86), KNOT + [0.02, 0, 0.12], (0.0, -0.50, 0.45), p - 0.06 * a]
                self.rockets.append(Rocket(points, 1.25, when - 1.25, rng, slow=0.75))
            else:                                                       # stems cross at the knot, like in a hand
                turn = 2.4 * n
                points = [KNOT + [-0.42 * p[0], -1.20, 0.1 * math.sin(turn)], KNOT + 0.07 * np.array([math.cos(turn), 0, math.sin(turn)]),
                          KNOT + 0.55 * (p - KNOT) + [0.10 * p[0], -0.12, -0.12], p - 0.06 * a]
                self.rockets.append(Rocket(points, when - 1.15, 1.15, rng))
            self.bursts.append(Burst(at, when, 1.75 * size, 190, rng, GOLD if tint is WHITE else (1.0, 0.86, 0.62)))
        for k in range(16):                                             # the finale, far behind the bouquet
            at = ((-1) ** k * rng.uniform(0.6, 3.3), rng.uniform(0.4, 3.9), rng.uniform(-3.6, -2.0))
            self.bursts.append(Burst(at, 11.0 + 0.21 * k, rng.uniform(1.5, 2.3), 230, rng, [GOLD, (0.9, 0.85, 1.0), (1.0, 0.42, 0.20)][k % 3], 2.4))
        self.bow = self.tie(9.9)
        self.twigs, self.puffs, self.phase = breath(np.random.default_rng(bloom.SEED + 21))
        self.stems = tuple(torch.cat(c) for c in zip(*[r.stem for r in self.rockets]))

    @staticmethod
    def tie(start):
        """A ribbon of light that turns the fireworks into a bouquet."""
        parts = []
        for P, U, V, col, c, born in bloom.bow(start):
            P = (P - T([0, bloom.WAIST, 0.27])) * 1.12 + T(KNOT + [0, 0, 0.16])
            parts.append((P, U * 1.12, V * 1.12, T(GOLD) * col.amax(1, keepdim=True) * 1.1, c, born))
        return tuple(torch.cat(x) for x in zip(*parts))

    def flash(self, t):
        """How strongly the sky lights up the town."""
        return sum(math.exp(-(t - b.start) / 0.45) * (1 - math.exp(-(t - b.start) / 0.07)) * (1.0 if n < len(FLOWERS) else 0.45)
                   for n, b in enumerate(self.bursts) if t > b.start)

    def cells(self, t):
        P, U, V, col, c, born = self.town
        dark = col * (0.75 + 1.9 * min(self.flash(t), 1.6))
        shine = (col - 1) * 0.95
        out = [grown((P, U, V, torch.where(self.window > 0, shine, dark), c, born), t, HOT)]
        wave = -3.0 + 6.8 * (t - 12.6) / 1.7                            # a last wave of light, ground to top
        lit = lambda P: 1 + 1.3 * torch.exp(-((P[:, 1:2] - wave) / 0.40) ** 2)
        P, U, V, col, c, born = self.puffs                             # the blossoms twinkle like crackling sparks
        puffs = P, U, V, col * (0.85 + 0.35 * torch.sin(2.6 * t + self.phase) ** 3)[:, None], c, born
        for (P, U, V, col, c, born), gain in ((self.stems, 1), (self.bow, 1), (self.twigs, 1), (puffs, 0.22)):
            out.append(grown((P, U, V, col * (1 + gain * (lit(P) - 1)), c, born), t, HOT))
        for i, (at, axis, size, when, tint) in enumerate(FLOWERS):
            age = t - when
            if age <= 0:
                continue
            pop = 1 - 0.94 * math.exp(-5.0 * age)
            nod = 0.035 * math.sin(1.2 * t + 1.7 * i)
            o = smooth(-0.25, 1.9, age)
            P, U, V, col, c, born = place(self.model.cells(o, size * pop, tint), np.array(axis) + [nod, 0.5 * nod, 0], at, 0.5 * i)
            col = col * lit(P) * (1 + 1.6 * math.exp(-age / 0.35))
            out.append(grown((P, U, V, col, c, when + born), t, HOT))
        for r in self.rockets:
            out += r.sparks(t)
        for b in self.bursts:
            out += b.cells(t)
        return out

    def view(self, t):
        p = self.path(t)
        return look(p[:3], p[3:]), float(np.linalg.norm(p[:3] - p[3:]))

    def shot(self, t):
        cam, d = self.view(t)
        return bloom.draw(self.cells(t), cam, (d + 1.0, d + 9.0))

    def frame(self, t):
        d = self.view(t)[1]
        img, emit, cover = bloom.expose(self.shot, t, d, lambda t: self.view(t)[0])
        stage = bloom.finish(img, emit * (0.75 + 0.55 * smooth(1.0, 7.0, d)), 1 + 1.4 * math.exp(-d / 1.3))
        p = self.path(t)
        pan = 0.5 * (p[4] - p[1]) / d
        sky = bloom.smoke(t, pan) * (0.75 + 0.5 * min(self.flash(t), 1.5)) + bloom.sparkles(t, 46, pan)
        return bloom.develop(stage + (1 - stage) * sky.clamp(0, 1) * (1 - cover), t)


if __name__ == "__main__":
    bloom.main(Night, "lily.mp4")
