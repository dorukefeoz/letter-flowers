"""Red spider lilies in a puddle, after dark, in a light rain that says i love you."""
import math

import numpy as np
import torch
import torch.nn.functional as F

import bloom
from bloom import CELL_H, CELL_W, DEV, FOCAL, SIDES, STAGE_H, T, W, curve, grown, look, sheet, smooth, unit, write_rows

# ---- change these ----
RED = (1.00, 0.018, 0.040)
DEEP = (0.42, 0.000, 0.030)
EDGE = (1.00, 0.30, 0.24)
GOLD = (1.00, 0.55, 0.16)
STEM = (0.13, 0.25, 0.08)
GRASS = (0.045, 0.15, 0.075)
EARTH = (0.070, 0.045, 0.050)
STONE = (0.13, 0.14, 0.17)
RAIN = (0.42, 0.54, 0.70)
HOT = (1.00, 0.42, 0.16)

bloom.AIR.update(seed=101, dim=(0.10, 0.10, 0.20), pale=(0.42, 0.36, 0.50), wide=1.5, tall=0.62)
bloom.TONES.update(string=(255, 176, 156), number=(255, 216, 198), keyword=(255, 66, 62),
                   name=(246, 232, 234), operator=(176, 140, 150), line=(62, 16, 20))
bloom.CRISP, bloom.APERTURE = 1.0, 0.0015
rad = math.pi / 180


# ---- one flower; no two are the same ----
class Flower:
    def __init__(self, rng, points, size, done, fine):
        """points: the way of the stem. done: when the stem reaches its full height."""
        self.way, self.length = curve(points)
        self.size, self.done, self.start = size, done, done - 1.15 * self.length
        self.root, self.head, self.phase = points[0], T(self.way[-1]), rng.uniform(0, 6.28)
        up = self.way[-1] - self.way[-25]                               # it looks where its stem points
        up = up / np.linalg.norm(up) + rng.normal(0, 0.06, 3)
        up = up / np.linalg.norm(up)
        east = np.cross(up, [math.sin(self.phase), 0, math.cos(self.phase)])
        east = east / np.linalg.norm(east)
        self.turn = T(np.stack([east, up, np.cross(east, up)]))
        self.full = rng.uniform(0.88, 1.0)
        self.petals(rng, fine)
        self.threads(rng, fine * 0.62)
        self.stalk(fine)

    def petals(self, rng, fine, florets=6):
        self.cw, self.ch = CELL_W * fine, CELL_H * fine
        n = florets * 6
        self.az = np.repeat(np.arange(florets) * 360 / florets + rng.normal(0, 7, florets), 6) * rad
        self.lean = np.repeat(rng.uniform(-9, 9, florets), 6)
        one = dict(L=rng.uniform(0.56, 0.72, n), half=rng.uniform(0.034, 0.043, n), a=rng.uniform(16, 34, n),
                   roll=rng.uniform(150, 265, n), side=rng.normal(0, 0.16, n), twist=rng.normal(0, 0.75, n),
                   q=(np.tile(np.arange(6) * 60, florets) + rng.normal(0, 6, n)) * rad, wave=rng.uniform(15, 23, n),
                   ph=rng.uniform(0, 6.28, n), pz=self.az, lean=self.lean)
        self.one = {k: T(v) for k, v in one.items()}
        cols = {k: [] for k in "n u w c".split()}
        for i in range(n):
            L, half = one["L"][i], one["half"][i]
            x, y, c = write_rows(L / 2, 2 * half + self.ch, self.cw, self.ch, 5 * i)
            u, w = x / L + 0.5, y - (y.max() + y.min()) / 2
            keep = np.abs(w) < half * np.sin(np.pi * np.clip(u, 0, 1) ** 0.72) ** 0.55 + self.ch * 0.2
            for k, v in dict(n=i, u=u, w=w / half, c=c).items():
                cols[k].append(np.broadcast_to(v, x.shape)[keep])
        for k, v in cols.items():
            setattr(self, "p" + k, T(np.concatenate(v)))
        self.pn, self.pc = self.pn.long(), self.pc.long()
        side = self.pw.abs().clamp(0, 1)[:, None]
        col = torch.lerp(T(DEEP), T(RED), (0.05 + 1.0 * side + 0.30 * self.pu[:, None]).clamp(0, 1))      # a dark middle vein
        self.pcol = torch.lerp(col, T(EDGE), 0.85 * side ** 4) * (0.45 + 0.70 * self.pu[:, None])
        self.pborn = 0.75 * self.pu + 0.02 * self.pn

    def petal(self, u, w, o):
        """Point (u, w) of every petal: it rolls back, bends aside, twists, and its edges are crimped."""
        g, n, K = self.one, self.pn, 96

        def angle(u, k):
            return rad * (4 + (g["a"][k] - 4) * o + (10 + (g["roll"][k] - 10) * o) * u.clamp_min(0) ** 1.7)
        mid = (torch.arange(K, device=DEV) + 0.5) / K
        th = angle(mid[None], torch.arange(len(g["L"]), device=DEV)[:, None])
        step = g["L"][:, None] / K
        r, h = (F.pad(torch.cumsum(f * step, 1), (1, 0)) for f in (th.sin(), th.cos()))
        k = (u * K).clamp(0, K - 0.001)
        i, f = k.long(), k - k.long()
        r, h = (torch.lerp(a[n, i], a[n, i + 1], f) for a in (r, h))
        L, half, th, tw = g["L"][n], g["half"][n], angle(u, n), g["twist"][n] * o * u
        across = g["side"][n] * L * o * u * u
        crimp = o * half * (0.62 * w * torch.sin(g["wave"][n] * u + g["ph"][n] + 1.1 * w.sign())
                            + 0.30 * w * torch.sin(2.3 * g["wave"][n] * u + 2 * g["ph"][n])) * (0.25 + u).clamp(0, 1)
        lift = crimp + 0.45 * half * w * w                              # and it is folded along the middle
        w = w * half * (0.55 + 0.45 * o)
        nr, nh = th.cos(), -th.sin()                                    # the way the petal faces
        out, along = w * tw.sin() + lift * tw.cos(), w * tw.cos() - lift * tw.sin() + across
        A, E1, E2 = axes(g["pz"][n], o, g["lean"][n])
        cq, sq = g["q"][n].cos()[:, None], g["q"][n].sin()[:, None]
        r, h = 0.010 + r + nr * out, 0.075 + h + nh * out
        return A * h[:, None] + (E1 * cq + E2 * sq) * r[:, None] + (E2 * cq - E1 * sq) * along[:, None]

    def threads(self, rng, fine):
        """Long stamens: lines of text that always face the camera."""
        self.tw, self.th = CELL_W * fine, CELL_H * fine
        cols = {k: [] for k in "s j c back end open up side pz q lean".split()}
        for j in range(len(self.az)):
            long = rng.uniform(0.74, 1.02)
            m = int(long / self.tw)
            c = bloom.line(m, 7 * j)
            row = dict(s=(np.arange(m) + 0.5) / m * long, j=j, c=c, back=c[::-1], end=long, open=rng.uniform(26, 50), up=rng.uniform(0.34, 0.62),
                       side=rng.normal(0, 0.12), pz=self.az[j], q=(j % 6 * 60 + 30 + rng.normal(0, 9)) * rad, lean=self.lean[j])
            for k, v in row.items():
                cols[k].append(np.broadcast_to(v, c.shape))
        self.line = {k: T(np.concatenate(v)) for k, v in cols.items()}
        g = self.line
        for k in ("j", "c", "back"):
            g[k] = g[k].long()
        count = torch.bincount(g["j"])
        self.middle = torch.cumsum(count, 0) - count // 2 - 1
        yn = g["s"] / g["end"]
        self.tip = ((g["s"] - g["end"] + 0.040) / 0.006).clamp(0, 1)
        self.tcol = torch.lerp(torch.lerp(T(DEEP) * 1.6, T(RED), yn[:, None]), T(GOLD) * 1.35, self.tip[:, None])
        self.tborn = 0.10 + 1.0 * yn

    def thread(self, s, o, t):
        g = self.line
        A, E1, E2 = axes(g["pz"], o, g["lean"])
        a = rad * (3 + (g["open"] - 3) * o)
        cq, sq = g["q"].cos()[:, None], g["q"].sin()[:, None]
        k = s * (0.45 + 0.55 * o)
        bow = torch.sin(a * (1 - 0.55 * k)) * k                         # leaves wide, then sweeps upwards
        P = A * (0.05 + k * a.cos())[:, None] + (E1 * cq + E2 * sq) * bow[:, None] + (E2 * cq - E1 * sq) * (g["side"] * o * s * s)[:, None]
        tremble = 0.018 * torch.sin(2.3 * t + 1.7 * g["j"] + self.phase) * s * s
        return P + torch.stack([tremble, g["up"] * o * s * s, 0.6 * tremble], -1)

    def stalk(self, fine):
        """A round stem that follows its way, a little thinner at the top."""
        way, n, half, scale = T(self.way), len(self.way), self.length / 2, fine * 0.9
        side = unit(torch.linalg.cross(torch.gradient(way, dim=0)[0], T([0.0, 0.0, 1.0]).expand_as(way)))
        thick = 0.027 * self.size ** 0.5

        def fn(x, y):
            k = ((x + half) / self.length * (n - 1)).clamp(0, n - 1.01)
            i, f = k.long(), k / (n - 1)
            r = thick * (1.10 - 0.42 * f + 0.55 * (1 - f) ** 12 + 0.35 * f ** 30)
            a = y / thick
            return torch.lerp(way[i], way[i + 1], (k - i)[:, None]) + r[:, None] * (T([0.0, 0, 1]) * a.cos()[:, None] - side[i] * a.sin()[:, None])

        def color(x, y):
            f = ((x + half) / self.length)[:, None]
            return torch.lerp(T(STEM) * (0.75 + 0.35 * torch.sin(9 * f + self.phase)), T(DEEP) * 0.9, 0.55 * (1 - f) ** 5 + 0.8 * f ** 7)
        cells = sheet(fn, half, 2 * math.pi * thick, color, scale=scale, born=lambda x, y: (x + half) / self.length)
        self.stem, self.rise = cells[:5], cells[5]

    def cells(self, t, eye, R):
        if t < self.start:
            return []
        breeze = T([0.030 * math.sin(1.3 * t + self.phase) + 0.012 * math.sin(2.9 * t + 2 * self.phase), 0, 0.020 * math.sin(1.1 * t + 1.6 * self.phase)])
        P, U, V, col, c = self.stem
        out = [grown((P + breeze * (self.rise ** 2)[:, None], U, V, col, c, self.start + (self.done - self.start) * self.rise), t, HOT)]
        if t < self.done - 0.1:
            return out
        k = min(max((t - self.done - 0.30) / 2.9, 0), 1)
        o = self.full * k * k * (3 - 2 * k)
        nod = 0.05 * o * math.sin(1.3 * t + self.phase + 0.6)
        turn = self.turn + T([[0, nod, 0], [-nod, 0, 0], [0, 0, 0]]) @ self.turn
        glow = 1 + 0.55 * math.exp(-((t - 12.6 - 0.25 * float(self.head[1])) / 0.45) ** 2)      # one last breath of light

        def put(q):
            return self.head + breeze + self.size * (q @ turn)
        P = put(self.petal(self.pu, self.pw, o))
        U = put(self.petal(self.pu + self.cw / 2 / self.one["L"][self.pn], self.pw, o)) - P
        V = put(self.petal(self.pu, self.pw + self.ch / 2 / self.one["half"][self.pn], o)) - P
        out.append(grown((P, U, V, self.pcol * glow, self.pc, self.done + self.pborn), t, HOT))
        g = self.line
        P = put(self.thread(g["s"], o, t))
        U = put(self.thread(g["s"] + self.tw / 2, o, t)) - P
        flip = torch.where(U[self.middle] @ R[0] < 0, -1.0, 1.0)[g["j"]]
        U, V = facing(P, U * flip[:, None], self.th / 2 * (0.85 + 0.75 * self.tip) * self.size ** 0.5, eye)
        out.append(grown((P, U, V, self.tcol * glow, torch.where(flip > 0, g["c"], g["back"]) * (1 + SIDES), self.done + self.tborn), t, HOT))
        return out


def axes(p, o, lean):
    """Direction of each small flower in the ring: upright as a bud, leaning out when open."""
    tilt = rad * (12 + (56 + lean) * o)
    c, s, z = tilt.cos(), tilt.sin(), 0 * p
    return (torch.stack([s * p.cos(), c + z, s * p.sin()], -1), torch.stack([c * p.cos(), z - s, c * p.sin()], -1),
            torch.stack([-p.sin(), z, p.cos()], -1))


def facing(P, U, half, eye):
    """Turn a line of text towards the camera."""
    return U, unit(torch.linalg.cross(unit(eye - P), U)) * half[:, None]


# ---- the puddle and its shore ----
def shore(x, z):
    """Below 1: water. Above 1: land."""
    dx, dz = x / 1.75, (z - 1.15) / 3.75
    a = torch.atan2(dz, dx)
    return torch.hypot(dx, dz) / (1 + 0.10 * torch.sin(2 * a + 1) + 0.08 * torch.sin(3 * a + 0.4) + 0.05 * torch.sin(5 * a + 2) + 0.02 * torch.sin(11 * a))


def land(x, z):
    d = ((shore(x, z) - 1) / 0.7).clamp(0, 1)
    return 0.20 * d * d * (3 - 2 * d) + 0.035 * d * (torch.sin(2.6 * x + 1) * torch.sin(2.1 * z) + 0.5 * torch.sin(5.1 * x) * torch.sin(4.3 * z + 1))


def ground(rng):
    def fn(x, y):
        z = 7.0 - y
        return torch.stack([x, land(x, z), z], -1)

    def color(x, y):
        z = 7.0 - y
        wet = torch.exp(-(shore(x, z) - 1).clamp_min(0) / 0.10)
        moss = (0.5 + 0.5 * torch.sin(1.7 * x + 2 * torch.sin(1.1 * z)) * torch.sin(1.3 * z + 1))[:, None]
        return torch.lerp(T(EARTH), T(GRASS) * 0.75, 0.6 * moss) * (0.85 + 0.9 * wet[:, None])

    def wake(x, z):
        return 0.9 + 1.1 * (shore(x, z) - 0.6).clamp(0, 4) + 0.12 * (z + 2).abs()
    parts = [sheet(fn, 5.5, 16.3, color, lambda x, y: (shore(T(x), 7.0 - T(y)) > 0.985).cpu().numpy(), 1.7, lambda x, y: wake(x, 7.0 - y))]
    for _ in range(150):                                                # pebbles, most of them at the water's edge
        a, far = rng.uniform(0, 6.28), 1.0 + abs(rng.normal(0, 0.10))
        k = far / float(shore(T(1.75 * math.cos(a)), T(1.15 + 3.75 * math.sin(a))))
        x0, z0, r = 1.75 * k * math.cos(a), 1.15 + 3.75 * k * math.sin(a), rng.uniform(0.035, 0.13) * (1.35 if rng.random() < 0.2 else 1)
        if z0 > 4.6:
            continue
        flat, long, turn, tone = rng.uniform(0.5, 0.8), rng.uniform(1.0, 1.5), rng.uniform(0, 3.14), rng.uniform(0.6, 1.25)
        y0, tint = float(land(T(x0), T(z0))) - 0.02, T(STONE) * tone + T([0.03, 0.01, 0]) * rng.uniform(-1, 1)

        def stone(x, y):
            u, v = x / r, y / r
            p, q = v.cos() * u.sin() * long, v.cos() * u.cos()
            return torch.stack([x0 + r * (p * math.cos(turn) + q * math.sin(turn)), y0 + r * flat * v.sin(), z0 + r * (q * math.cos(turn) - p * math.sin(turn))], -1)
        parts.append(sheet(stone, math.pi * r, math.pi / 2 * r, lambda x, y: tint.expand(len(x), 3), None, 0.8,
                           lambda x, y: float(wake(T(x0), T(z0))) + 0.2 + 3 * y))
    return tuple(torch.cat(c) for c in zip(*parts))


class Blades:
    """Thin grass on the shore, bent by its own weight."""

    def __init__(self, rng):
        cols = {k: [] for k in "x z s end az lean tone c born".split()}
        while len(cols["x"]) < 330:
            x0, z0 = rng.uniform(-3.4, 3.4), rng.uniform(-5.5, 3.2)
            far = float(shore(T(x0), T(z0)))
            if not 1.05 < far < 2.0:
                continue
            for _ in range(rng.integers(5, 13)):
                end = rng.uniform(0.14, 0.50)
                m = int(end / (CELL_W * 0.8))
                row = dict(x=x0 + rng.normal(0, 0.05), z=z0 + rng.normal(0, 0.05), s=(np.arange(m) + 0.5) / m, end=end, az=rng.uniform(0, 6.28),
                           lean=rng.uniform(0.3, 1.0), tone=rng.uniform(0.6, 1.4), c=bloom.line(m, rng.integers(99)), born=1.6 + 0.9 * far + rng.uniform(0, 0.8))
                for k, v in row.items():
                    cols[k].append(np.broadcast_to(v, m))
        for k, v in cols.items():
            setattr(self, k, T(np.concatenate(v)))
        self.y = land(self.x, self.z)

    def at(self, s, t):
        out = self.lean * s * s * self.end + 0.02 * torch.sin(1.6 * t + 2 * self.x + self.az) * s * s
        return torch.stack([self.x + out * self.az.cos(), self.y + self.end * (s - 0.32 * self.lean * s ** 3), self.z + out * self.az.sin()], -1)

    def cells(self, t, eye):
        P = self.at(self.s, t)
        U = self.at(self.s + CELL_W * 0.4 / self.end, t) - P
        U, V = facing(P, U, CELL_H * 0.40 * (1.15 - self.s), eye)
        return P, U, V, T(GRASS) * (self.tone * (0.6 + 0.8 * self.s))[:, None], self.c.long() * (1 + SIDES), self.born + 0.6 * self.s


# ---- rain ----
class Rain:
    """Every drop is a falling word; where it lands, a ring of words opens."""
    FALL, SPREAD, LIFE = 6.5, 0.42, 2.6

    def __init__(self, rng, flowers):
        drops = []
        while len(drops) < 58:
            x, z = rng.uniform(-1.9, 1.9), rng.uniform(-2.2, 4.4)
            if float(shore(T(x), T(z))) < 0.90:
                drops.append((x, z, 1.4 + 14.5 * len(drops) / 58 + rng.uniform(-0.3, 0.3), rng.uniform(0.6, 1.0)))
        self.falls = len(drops)
        drops += [(f.root[0], f.root[2], max(f.start, 0.6), 0.9) for f in flowers[1:]]      # a stem breaks the surface
        self.drops = np.array(drops)

    def slope(self, x, z, t):
        """How far the rings bend what the water mirrors."""
        gx, gz = 0.10 * torch.sin(3.1 * z + 1.1 * t + 1.5 * torch.sin(1.3 * x)), 0.10 * torch.sin(2.3 * x - 0.9 * t + z)
        for x0, z0, t0, power in self.drops[(self.drops[:, 2] < t) & (t < self.drops[:, 2] + 2 * self.LIFE)]:
            age, dx, dz = t - t0, x - x0, z - z0
            r = torch.hypot(dx, dz).clamp_min(0.01)
            d = r - self.SPREAD * age
            wave = power * 1.5 * math.exp(-age / 0.9) * min(1, age / 0.15) * torch.exp(-(d / 0.11) ** 2) * torch.sin(38 * d)
            gx, gz = gx + wave * dx / r, gz + wave * dz / r
        return gx, gz

    def cells(self, t):
        """The falling words, and the rings."""
        falling, rings = [], []
        for i, (x0, z0, t0, power) in enumerate(self.drops):
            age = t - t0
            if i < self.falls and -0.75 < age < 0:
                word = np.array(bloom.WORDS[i % len(bloom.WORDS)])
                n, size = len(word), 0.030
                k, o = np.arange(n), np.zeros(n)
                light = 0.75 * np.linspace(1, 0.2, n) * smooth(0, 0.2, age + 0.75)
                falling.append((T(np.stack([x0 + o, -self.FALL * age + (k + 0.5) * size * 0.58, z0 + o], 1)), T([0, size * 0.29, 0]).expand(n, 3),
                                T([-size / 2, 0, 0]).expand(n, 3), T(RAIN) * T(light)[:, None], T(word).long() * (1 + SIDES)))
            if 0 < age < self.LIFE:
                text = np.concatenate([np.r_[bloom.WORDS[(i + k) % len(bloom.WORDS)], 0] for k in range(3)]).astype(int)
                n, r = len(text), 0.02 + self.SPREAD * age
                a = 2 * math.pi * np.arange(n) / n + i
                h = min(2 * math.pi * r / n / 0.585, 0.085)
                sin, cos, o = np.sin(a), np.cos(a), 0 * a
                light = 0.80 * power * min(1, age / 0.25) * (1 - age / self.LIFE) ** 1.6
                ok = (shore(T(x0 + r * sin), T(z0 - r * cos)) < 0.97) & (T(text) > 0)
                part = (T(np.stack([x0 + r * sin, o + 0.002, z0 - r * cos], 1)), T(np.stack([cos, o, sin], 1)) * 0.29 * h,
                        T(np.stack([sin, o, -cos], 1)) * 0.5 * h, (T(RAIN) * light).expand(n, 3), T(text).long() * (1 + SIDES))
                rings.append(tuple(p[ok] for p in part))
        return falling, rings


# ---- the scene ----
class Night:
    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        rng = np.random.default_rng(bloom.SEED + 5)
        plants = [  # the way of each stem, size, when it is up
            ([(0.05, -0.03, 0.25), (0.13, 0.40, 0.27), (0.10, 0.85, 0.34), (0.20, 1.28, 0.42)], 0.62, -0.75),
            ([(-0.12, -0.03, 0.05), (-0.17, 0.55, 0.02), (-0.36, 1.10, 0.02), (-0.50, 1.72, 0.10)], 0.62, 3.6),
            ([(0.20, -0.03, -0.05), (0.32, 0.50, -0.10), (0.42, 1.05, -0.16), (0.72, 1.62, -0.10)], 0.60, 4.5),
            ([(-0.28, -0.03, 0.38), (-0.42, 0.32, 0.46), (-0.72, 0.62, 0.56), (-0.98, 0.96, 0.58)], 0.54, 5.3),
            ([(0.36, -0.03, 0.30), (0.55, 0.28, 0.38), (0.70, 0.56, 0.42), (0.94, 0.80, 0.50)], 0.50, 6.1),
            ([(0.02, -0.03, -0.30), (-0.04, 0.70, -0.42), (0.10, 1.45, -0.50), (0.08, 2.12, -0.42)], 0.58, 6.9),
            ([(-0.95, -0.03, -0.75), (-0.98, 0.40, -0.82), (-1.12, 0.80, -0.84), (-1.10, 1.22, -0.76)], 0.48, 7.4),
            ([(0.98, -0.03, -0.85), (1.02, 0.45, -0.95), (0.98, 0.90, -1.00), (1.20, 1.36, -0.96)], 0.48, 8.0)]
        self.flowers = [Flower(rng, p, s, d, 0.45 if k == 0 else 0.62) for k, (p, s, d) in enumerate(plants)]
        self.ground, self.blades, self.rain = ground(rng), Blades(rng), Rain(rng, self.flowers)
        keys = np.array([  # time, eye x y z, target x y z
            (0.0, 0.34, 1.62, 1.14, 0.20, 1.40, 0.42),
            (1.0, 0.26, 1.58, 1.30, 0.20, 1.38, 0.42),
            (2.8, -0.35, 1.05, 2.50, 0.14, 0.95, 0.35),
            (4.8, -0.95, 0.72, 3.60, 0.02, 0.62, 0.15),
            (7.5, -0.70, 0.95, 5.60, 0.00, 0.50, 0.00),
            (10.5, 0.40, 1.25, 6.90, 0.00, 0.26, 0.00),
            (15.0, 0.95, 1.40, 7.20, 0.00, 0.22, 0.00)])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])

    def view(self, t):
        p = self.path(t)
        return look(p[:3], p[3:])

    def surface(self, t):
        """For each pixel: is it water, and where does its mirror image come from?"""
        eye, R = self.view(t)
        y, x = torch.meshgrid(torch.arange(STAGE_H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
        ray = torch.stack([(x - W / 2) / FOCAL, (y - STAGE_H / 2) / FOCAL, torch.ones_like(x)], -1) @ R
        far = (eye[1] / (-ray[..., 1]).clamp_min(1e-3)).clamp(0, 60)
        hx, hz = eye[0] + ray[..., 0] * far, eye[2] + ray[..., 2] * far
        wet = (ray[..., 1] < -1e-3) & (shore(hx, hz) < 1.02)
        gx, gz = self.rain.slope(hx, hz, t)
        push = 0.050 * FOCAL / far.clamp_min(1.0)
        glance = (1 + ray[..., 1] / ray.norm(dim=-1)).clamp(0, 1)       # water mirrors best at a low angle
        return y, wet, x + push * gx, y + push * gz, 0.35 + 0.55 * glance ** 2

    @staticmethod
    def bent(im, sx, sy):
        at = torch.stack([sx / W * 2 - 1, sy / STAGE_H * 2 - 1], -1)[None]
        return F.grid_sample(im, at, align_corners=False, padding_mode="zeros")

    def shot(self, t):
        p = self.path(t)
        cam, near = self.view(t), float(np.linalg.norm(p[:3] - p[3:]))
        haze, down = (near + 1.5, near + 9), T([1, -1, 1])
        falling, rings = self.rain.cells(t)
        plants = [c for f in self.flowers for c in f.cells(t, *cam)] + [grown(self.blades.cells(t, cam[0]), t, HOT)] + falling
        img, emit, cover = bloom.draw(plants + [grown(self.ground, t, HOT)], cam, haze)
        img2, emit2, cover2 = bloom.draw([(P * down, U * down, V * down, col, c) for P, U, V, col, c in plants], cam, haze)
        _, wet, sx, sy, mirror = self.surface(t)
        mirror = mirror * wet
        img = img + (1 - cover) * self.bent(img2, sx, sy) * mirror
        emit = emit + (1 - cover) * self.bent(emit2, sx, sy) * mirror * 0.8
        if rings:
            ink = 0.8 * (1 - cover) * bloom.draw(rings, cam, haze)[1]
            img, emit = img + ink, emit + ink
        return img, emit, cover, self.bent(cover2, sx, sy)

    def frame(self, t):
        p = self.path(t)
        near = float(np.linalg.norm(p[:3] - p[3:]))
        img, emit, cover, cover2 = bloom.expose(self.shot, t, near, self.view)
        stage = bloom.finish(img, emit * (0.85 + 0.45 * smooth(1.0, 6.0, near)), 1 + 1.3 * math.exp(-near / 1.3))
        fall = (p[1] - p[4]) / math.hypot(p[0] - p[3], p[2] - p[5])
        horizon = 0.5 - fall * FOCAL / STAGE_H
        y, wet, sx, sy, _ = self.surface(t)
        pan = horizon - 0.42
        sky = (bloom.smoke(t, pan) + bloom.sparkles(t, 30, pan)).clamp(0, 1)
        under = self.bent(sky, sx, 2 * horizon * STAGE_H - sy) * 0.45 * (1 - cover2)
        back = torch.where(wet, under, sky * ((horizon * STAGE_H - y) / 60).clamp(0, 1))
        return bloom.develop(stage + (1 - stage) * back * (1 - cover), t)


if __name__ == "__main__":
    bloom.main(Night, "spider.mp4")
