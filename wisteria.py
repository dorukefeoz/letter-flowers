"""A storm takes every flower from a wisteria tree. It blooms again, and again, and again."""
import math

import numpy as np
import torch

import bloom
from bloom import CELL_H, CELL_W, DEV, GOLDEN, SIDES, T, grown, look, smooth, unit, write_rows
from cherry import Branch, Falling, Leaves, Meadow, aside, ease, facing, hill, skin, wander

# ---- change these ----
LILAC = (0.76, 0.58, 1.00)
VIOLET = (0.30, 0.07, 0.80)
ROSE = (0.80, 0.34, 0.92)
HONEY = (1.00, 0.74, 0.20)
BARK = (0.20, 0.15, 0.17)
MOSS = (0.030, 0.105, 0.075)
RAIN = (0.42, 0.62, 0.95)
BOLT = (0.80, 0.86, 1.00)
HOT = (0.85, 0.62, 1.00)

LAP = bloom.SECONDS         # the end of the film is its beginning
W = 2 * math.pi / LAP       # calm movements fit a whole number of times into one lap

# the evening:     calm            storm         silence       bloom
HOURS = [0.0, 4.2, 5.6, 8.2, 9.6, 11.5, 15.0]
DIM = [(0.26, 0.12, 0.46)] * 2 + [(0.05, 0.12, 0.24)] * 2 + [(0.05, 0.10, 0.18), (0.28, 0.12, 0.44), (0.26, 0.12, 0.46)]
PALE = [(0.70, 0.52, 0.98)] * 2 + [(0.40, 0.56, 0.78)] * 2 + [(0.30, 0.44, 0.62), (0.72, 0.53, 0.98), (0.70, 0.52, 0.98)]
STRIKE = 7.0                # when the lightning comes

bloom.AIR.update(seed=311, wide=1.10, tall=0.90)
bloom.TONES.update(string=(206, 184, 255), number=(255, 214, 140), keyword=(170, 120, 255),
                   name=(236, 226, 255), operator=(160, 148, 190), line=(44, 30, 68))
bloom.CRISP, bloom.APERTURE, bloom.LOOP = 1.0, 0.0020, True


def hour(colors, t):
    return tuple(np.interp(t % LAP, HOURS, [c[k] for c in colors]) for k in range(3))


def storm(t):
    t = t % LAP
    return smooth(4.4, 6.0, t) * (1 - smooth(8.1, 9.3, t))


def flash(t):
    return smooth(STRIKE, STRIKE + 0.10, t) * math.exp(-max(t - STRIKE - 0.10, 0) / 0.25)


def wind(p, t):
    """How hard the air pushes at the points p: gusts travel from left to right."""
    t = t % LAP
    e, a = storm(t), 1.0 * p[..., 0] + 0.5 * p[..., 2]
    gust = 1 + 0.30 * torch.sin(5.2 * t - 1.6 * a) + 0.16 * torch.sin(9.1 * t - 2.3 * a + 1)
    return 0.07 * torch.sin(3 * W * t - 0.8 * a) + 1.15 * e * gust


def sway(p, t):
    """The storm bends the whole crown, never the foot of the trunk."""
    high = (p[:, 1] - 0.7).clamp_min(0)
    k = wind(p, t) * (0.055 * high ** 1.4 + 0.030 * torch.hypot(p[:, 0], p[:, 2]) ** 1.4)
    return torch.stack([k, -0.22 * k, 0.25 * k * torch.sin(7 * W * t + p[:, 0])], -1)


# ---- wood ----
class Limb(Branch):
    def born(self, f):
        return -9.0 + 0 * f                       # this tree is older than the film


def in_the_way(p, tip, front):
    """Would this hide the first chain from the camera, or crowd it?"""
    q = np.asarray(p) - tip
    ahead = q @ front
    return (ahead > -0.30) & (np.linalg.norm(q[..., [0, 2]] - ahead[..., None] * front[[0, 2]], axis=-1) < 0.42)


def tree(rng):
    """Two old vines wind around each other and carry a wide, flat roof."""
    out, limbs = [], []
    s = np.linspace(0, 1, 70)
    for k in range(2):
        a = k * math.pi + 8.5 * s ** 0.85 + 0.5
        r = 0.125 - 0.040 * s + 0.16 * (1 - s) ** 6 + 0.012 * np.sin(17 * s + 2 * k)
        lean = 0.16 * np.sin(2.6 * s) - 0.10 * s
        way = np.stack([lean + r * np.cos(a), -0.15 + 2.15 * s, 0.05 * np.sin(4 * s) + r * np.sin(a)], 1)
        out.append(Limb(way, 0.118 - 0.025 * k, 0.075, 0, 0, True))
    for k in range(11):
        root = out[k % 2]
        f = 0.80 + 0.20 * k / 10
        p, _, r = root.at(f)
        a, low = k * GOLDEN + 0.35, k == 0
        d = np.array([math.sin(a), rng.uniform(0.45, 0.85), math.cos(a)])
        way = wander(rng, p, d / np.linalg.norm(d), 1.75 if low else rng.uniform(1.5, 2.05), -0.75, 0.26)
        limbs.append(Limb(way, r * 0.66, 0.024, f * root.length, 1, low))
    out, last = out + limbs, limbs
    for count, share in ((6, 0.46), (4, 0.50)):
        young = []
        for b in last:
            for k in range(count):
                f = 0.25 + 0.75 * (k + rng.uniform(0.2, 0.8)) / count
                p, d, r = b.at(f)
                d = aside(rng, d, rng.uniform(0.55, 1.0), k * GOLDEN + rng.uniform(-0.5, 0.5)) * [1, 0.6, 1]
                long = b.length * share * rng.uniform(0.75, 1.15) * (1.25 - 0.55 * f)
                way = wander(rng, p, d / np.linalg.norm(d), long, -0.35, 0.30)
                young.append(Limb(way, r * 0.66, 0.008 if b.level == 2 else 0.013, b.far + f * b.length, b.level + 1, b.early))
        out, last = out + young, young
    tip, front = limbs[0].at(0.97)[0], np.array([math.sin(0.35), 0, math.cos(0.35)])
    return [b for b in out if not (b.level > 1 and in_the_way(b.way, tip, front).any())]      # a free view for the first chain


def apart(spots, gap):
    """Leave some air between the chains."""
    keep = []
    for q in spots:
        if all(np.linalg.norm((q[0] - k[0]) * [1, 0.4, 1]) > gap for k in keep):
            keep.append(q)
    return keep


# ---- flowers ----
class Racemes:
    """Long hanging chains of pea flowers. They open from the top down and swing in the wind."""
    NODES = 14

    def __init__(self, rng, spots, length, size, count, fine, opens, leave, speed, blow):
        n = len(spots)
        self.spot, self.long, self.open = T(spots), T(length)[:, None], T(opens)[:, None]
        self.ph = T(rng.uniform(0, 6.28, n))[:, None]
        s = (np.arange(count) + 0.5) / count
        self.s = s = T(np.clip(s ** 0.92 + rng.normal(0, 0.006, (n, count)), 0, 0.999))
        az = T(np.arange(count) * GOLDEN + rng.normal(0, 0.25, (n, count)) + rng.uniform(0, 6.28, (n, 1)))
        self.az = az.cos()[..., None], az.sin()[..., None]
        self.size = size * (1.12 - 0.70 * s ** 1.3) * T(rng.uniform(0.86, 1.12, (n, count)))
        self.stalk = size * (1.30 - 1.18 * s ** 0.9)
        self.full = 1 - 0.92 * ease(0.78, 0.98, s)                       # the last ones stay buds
        cw, ch = CELL_W * fine / size, CELL_H * fine / size
        parts = []
        for part, half, tall in ((0, 0.62, 1.05), (1, 0.46, 0.90)):      # the banner, and the boat below it
            x, y, c = write_rows(half, tall, cw, ch, 4 + part)
            u = (y + 0.5 * (tall - ch * int(tall / ch))) / tall
            keep = np.abs(x) < half * np.sin(np.pi * np.clip(u, 0.02, 0.98) ** (0.72 if part else 0.85)) ** 0.62 + 0.35 * cw
            parts.append((u[keep], x[keep], np.full(keep.sum(), part), c[keep], np.full(keep.sum(), ch / tall)))
        self.u, self.w, self.part, c, self.dv = (T(np.concatenate(q)) for q in zip(*parts))
        self.c, self.cw = c.long(), cw
        tint = T(rng.uniform(0, 1, (n, 1, 1, 1))) ** 2 * 0.55
        light = torch.lerp(T(LILAC), T(ROSE), tint)
        deep = torch.lerp(light, T(VIOLET), (0.95 * s ** 0.9)[..., None, None])
        eye = torch.exp(-((self.u - 0.24) / 0.16) ** 2 - (self.w / 0.20) ** 2)[:, None] * (1 - self.part[:, None])
        edge = (0.50 + 0.75 * self.u ** 1.5)[:, None]
        banner = torch.lerp(deep * edge, T(HONEY) * 1.05, 0.85 * eye)
        self.col = torch.where(self.part[:, None] > 0, torch.lerp(deep, T(VIOLET), 0.62) * edge * 1.1, banner)
        self.fall = Falling(rng, (n, count), leave, speed, blow, (0.4, 1.6))
        self.last = self.fall.leave.amax(1, keepdim=True)
        self.text = T(np.stack([bloom.line(3 * self.NODES, j) for j in range(n)])).long() * (1 + SIDES)
        self.fine = fine

    def chain(self, t):
        """The path of every stalk: it hangs, and the wind lifts its free end."""
        k = (torch.arange(self.NODES, device=DEV) + 0.5) / self.NODES
        top = self.spot + sway(self.spot, t)
        push, calm = wind(self.spot, t)[:, None] * (0.45 + 1.0 * k), 0.05 + 0.22 * storm(t)
        d = torch.stack([push + calm * torch.sin(10 * W * t - 4 * k + self.ph), -torch.ones_like(push),
                         0.20 * push * torch.sin(self.ph) + calm * torch.sin(7 * W * t - 3 * k + 2 * self.ph)], -1)
        d = unit(d)
        step = self.long * (0.10 + 0.90 * ease(0.0, 1.5, t - self.open)) / self.NODES
        way = torch.cat([top[:, None], top[:, None] + torch.cumsum(d * step[..., None], 1)], 1)
        return way, d

    def along(self, way, d, s):
        k = s * self.NODES
        i = k.long().clamp(0, self.NODES - 1)
        pick = lambda q, i: torch.gather(q, 1, i[..., None].expand(*i.shape, 3))
        a = pick(way, i)
        return a + (pick(way, i + 1) - a) * (k - i)[..., None], pick(d, i)

    def petal(self, u, w, o):
        """Sideways, up and out. A closed flower is a small folded pod."""
        b = 1 - self.part
        side = w * (0.30 + 0.70 * o) * (b + (1 - b) * 0.75)
        up = b * (0.80 * u * (0.55 + 0.45 * o) - 0.18 * o * w * w) + (1 - b) * (-0.10 - 0.42 * u * o + 0.30 * u * u - 0.55 * w.abs())
        out = b * (0.12 + (0.60 - 0.42 * o) * u - 0.55 * o * u * u - 0.5 * w * w * (1 - 1.5 * o) + 0.05 * o * torch.sin(9 * w + 5 * u)) + (1 - b) * (0.10 + 0.80 * u)
        return side, up, out

    def cells(self, t, eye):
        on = ((t > self.open) & (t < self.last + 5))[:, 0]
        if not on.any():
            return []
        way, d = self.chain(t)
        born = self.open + 0.25 + 0.95 * self.s
        o = ease(0.0, 1.0, t - born - 0.15) * self.full
        big = self.size * (0.30 + 0.70 * ease(0.0, 0.9, t - born))
        at, d = self.along(way, d, self.s)
        e1 = unit(torch.linalg.cross(d, T([0.0, 0.0, 1.0]).expand_as(d)))
        e2 = torch.linalg.cross(d, e1)
        out = unit(e1 * self.az[0] + e2 * self.az[1] + 0.18 * d)
        side = torch.linalg.cross(d, out)
        up = torch.linalg.cross(side, out)
        up = up * torch.sign((up * -d).sum(-1, keepdim=True))
        at = at + out * (self.stalk * (0.35 + 0.65 * o))[..., None]

        def fn(u, w):
            x, y, z = self.petal(u, w, o[..., None])
            return at[:, :, None] + big[..., None, None] * (side[:, :, None] * x[..., None] + up[:, :, None] * y[..., None] + out[:, :, None] * z[..., None])
        P = fn(self.u, self.w)
        U, V = fn(self.u, self.w + self.cw / 2) - P, fn(self.u + self.dv / 2, self.w) - P
        P, U, V, left = self.fall.carry(t, at, P, U, V)
        m = (left > 0.02) & on[:, None, None]
        cells = [grown(tuple(q[m] for q in (P, U, V, self.col.expand_as(P), self.c.expand(left.shape), (born[..., None] + 0.15 * self.u).expand(left.shape))), t, HOT)]
        # the stalk stays a little longer than its flowers
        n = 3 * self.NODES
        k = ((torch.arange(n, device=DEV) + 0.5) / n).expand(len(way), n)
        P, d = self.along(way, self.chain(t)[1], k)
        rest = (1 - ease(-0.2, 1.0, t - self.last)) * (1.15 - 0.75 * k)
        U, V = facing(P, d * (self.long * rest / n / 2)[..., None], (0.011 * min(1, 1.3 * self.fine) * rest)[..., None], eye)
        m = (rest > 0.02) & on[:, None]
        col = torch.lerp(T([0.16, 0.30, 0.12]), T(VIOLET) * 0.7, k[..., None])
        return cells + [grown(tuple(q[m] for q in (P, U, V, col, self.text, (self.open + 0.9 * k))), t, HOT)]


# ---- weather ----
class Rain:
    """Every drop is a short falling sentence."""

    def __init__(self, rng, count=1500, letters=7):
        self.x, self.z = T(rng.uniform(-6.5, 4.0, count)), T(rng.uniform(-4.5, 3.6, count))
        self.speed, self.ph = T(rng.uniform(8.0, 11.0, count)), T(rng.random(count))
        self.on, self.off = T(rng.uniform(4.6, 6.6, count)), T(rng.uniform(7.9, 9.3, count))
        self.k = (torch.arange(letters, device=DEV) - letters / 2 + 0.5)
        self.c = T(np.stack([bloom.line(letters, j) for j in range(count)])).long() * (1 + SIDES)
        self.high = 6.0

    def cells(self, t, eye):
        power = (ease(0.0, 0.5, t - self.on) * (1 - ease(0.0, 0.5, t - self.off)))
        m = power > 0.02
        if not m.any():
            return []
        run = (self.ph + t * self.speed / self.high) % 1
        lean = 0.10 + 0.42 * storm(t)
        P = torch.stack([self.x + lean * run * self.high, self.high * (1 - run), self.z], -1)[m]
        d = unit(T([lean, -1.0, 0.0]))
        soft = (power * (run / 0.08).clamp(0, 1) * ((1 - run) / 0.05).clamp(0, 1))[m][:, None, None]
        P = P[:, None] + d * (self.k * 0.030)[None, :, None]
        U, V = facing(P, d.expand_as(P) * 0.013 * soft, 0.008 * soft, eye)
        tail = (0.25 + 0.75 * (self.k - self.k[0]) / (self.k[-1] - self.k[0]))[None, :, None]
        col = T(RAIN) * tail * 0.75
        return [tuple(q.reshape(-1, 3) for q in (P, U, V, col.expand_as(P))) + (self.c[m].reshape(-1),)]


class Lightning:
    """It climbs from the ground into the clouds, as real lightning does."""

    def __init__(self, rng, foot):
        def crack(p, d, n, step):
            way = [np.array(p, float)]
            for _ in range(n):
                way.append(way[-1] + (np.array(d) + rng.normal(0, 0.55, 3) * [1, 0.35, 0.3]) * step)
            return np.array(way)
        main = crack(foot, (0.10, 1.0, 0), 34, 0.24)
        paths = [(main, 0.0, 1.0)]
        for i, turn in ((10, -0.8), (16, 0.9), (22, -0.7), (25, 0.8)):
            paths.append((crack(main[i], (turn, 0.8, 0), 9, 0.20), i / 34, 0.4))
        rows = []
        for way, start, thick in paths:
            run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
            n = int(run[-1] / 0.020)
            f = (np.arange(n) + 0.5) / n * run[-1]
            P = np.stack([np.interp(f, run, way[:, k]) for k in range(3)], 1)
            i = np.clip(np.searchsorted(run, f) - 1, 0, len(way) - 2)
            d = (way[i + 1] - way[i]) / (run[i + 1] - run[i])[:, None]
            size = (0.6 + 0.4 * thick) * np.ones(n)
            rows.append((P, d, start + f / run[-1] * (1 - start), size, bloom.line(n, 3)))
        self.P, self.d, self.f, self.size, c = (T(np.concatenate(q)) for q in zip(*rows))
        self.c = c.long() * (1 + SIDES)

    def cells(self, t, eye):
        age = t - STRIKE - 0.12 * self.f
        k = ((age / 0.04).clamp(0, 1) * torch.exp(-(age - 0.12).clamp_min(0) / 0.22))[:, None]
        m = k[:, 0] > 0.03
        if not m.any():
            return []
        U, V = facing(self.P, self.d * 0.011, 0.034 * (self.size[:, None] * 2.5 - 1.5).clamp_min(0.35), eye)
        return [((self.P)[m], U[m], V[m], (T(BOLT) * 6.0 * k)[m], self.c[m])]


class Grass(Meadow):
    """Long grass that lies down under the wind."""

    def __init__(self, rng):
        super().__init__(rng)
        self.born, self.g["born"] = self.born - 9, self.g["born"] - 9
        self.g["end"] = self.g["end"] * 1.55

    def cells(self, t, eye):
        g, wet = self.g, 1 - 0.25 * storm(t)
        push = wind(torch.stack([g["x"], g["y"], g["z"]], -1), t)

        def blade(s):
            out, bend = g["lean"] * s * s * g["end"] * 0.8, 0.75 * push * s * s * g["end"]
            return torch.stack([g["x"] + out * g["az"].cos() + bend, g["y"] + g["end"] * (s - 0.3 * g["lean"] * s ** 3) * (1 - 0.25 * push.abs().clamp(0, 1.6) * s),
                                g["z"] + out * g["az"].sin()], -1)
        P = blade(g["s"])
        U, V = facing(P, blade(g["s"] + CELL_W * 0.45 / g["end"]) - P, (CELL_H * 0.42 * (1.15 - g["s"]))[:, None], eye)
        tint = T(MOSS) * (g["tone"] * (0.6 + 1.0 * g["s"]))[:, None] * 1.35 * wet
        return [grown((self.P, self.U, self.V, T(MOSS) * self.tone * wet, self.c, self.born), t, HOT),
                grown((P, U, V, tint, g["c"].long() * (1 + SIDES), g["born"] + g["s"]), t, HOT)]


class Fireflies:
    """Little golden hearts, woven from letters, that come out when the storm is over."""

    def __init__(self, rng, count=70):
        self.a, self.r = T(rng.uniform(0, 6.28, count)), T(rng.uniform(0.5, 2.7, count))
        self.y, self.ph = T(rng.uniform(0.25, 1.9, count)), T(rng.uniform(0, 6.28, count))
        self.start = T(rng.uniform(9.8, 13.0, count))
        a = np.concatenate([(np.arange(n) + 0.5) / n * 2 * math.pi for n in (18, 10, 4)])
        k = np.repeat([1.0, 0.58, 0.20], [18, 10, 4])
        self.x = T(k * np.sin(a) ** 3)[None, :, None]
        self.up = T(k * (13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)) / 16)[None, :, None]
        self.c = T(bloom.line(32, 0)).long() * (1 + SIDES)

    def cells(self, t, eye):
        t = t if t > 8 else t + LAP                   # the first seconds continue the last ones
        age = t - self.start
        k = ease(0.0, 1.2, age) * (1 - ease(LAP + 2.6, LAP + 4.4, T(t) + 0.1 * self.ph)) * (0.45 + 0.55 * torch.sin(2.3 * t + self.ph)).clamp_min(0.08)
        m = k > 0.03
        if not m.any():
            return []
        a = self.a + 0.10 * t
        P = torch.stack([self.r * a.sin() + 0.18 * torch.sin(1.1 * t + self.ph), self.y + 0.07 * age + 0.10 * torch.sin(1.7 * t + 2 * self.ph), self.r * a.cos()], -1)
        x = unit(torch.linalg.cross(T([0.0, 1.0, 0.0]).expand_as(P), unit(eye - P)))
        y = torch.linalg.cross(unit(eye - P), x)
        size, n = 0.030 * k.sqrt()[m][:, None, None], int(m.sum())
        x, y = x[m][:, None], y[m][:, None]
        P = P[m][:, None] + (x * self.x + y * self.up) * size
        U, V, col = x * size * 0.17, y * size * 0.22, T(HONEY) * 1.9 * k[m][:, None, None]
        return [tuple(q.expand(n, 32, 3).reshape(-1, 3) for q in (P, U, V, col)) + (self.c.repeat(n),)]

# ---- the scene ----
class Storm:
    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        rng = np.random.default_rng(bloom.SEED + 21)
        wood = tree(rng)
        P, U, V, col, c, born = (torch.cat(q) for q in zip(*[skin(b, 0.42 if b.early and b.level else (1.0, 0.85, 0.72, 0.62)[b.level]) for b in wood]))
        self.wood = P, U, V, col.mean(1, keepdim=True) / 0.15 * T(BARK), c, born
        tip = wood[2].at(0.97)[0]                     # the first chain hangs here
        side = math.atan2(tip[0], tip[2])
        front = np.array([math.sin(side), 0, math.cos(side)])
        near, far, green = [], [], []
        for b in wood:
            if b.level < 1:
                continue
            for f in (np.arange(20) + rng.random(20)) / 20:
                p, d, r = b.at(f)
                if rng.random() < b.length * (0, 0.16, 0.30, 0.55)[b.level] and (b.level > 1 or f > 0.4):
                    (near if b.early else far).append((p - [0, r, 0], b.born(f)))
                if rng.random() < b.length * 0.22:
                    w = aside(rng, d, rng.uniform(0.6, 1.4), rng.uniform(0, 6.28)) + [0, 0.5, 0]
                    green.append((p, w))
        near, far = (apart([q for q in spots if not in_the_way(q[0], tip, front)], 0.18) for spots in (near, far))
        self.batches = []
        for spots, fine, count in (([(tip, 0)], 0.34, 84), (near, 0.50, 64), (far, 0.75, 54)):
            P = np.array([q[0] for q in spots])
            n, first = len(P), fine == 0.34
            if not first:
                more = P[rng.random(n) < 0.35] + np.array([0.13, 0, 0.09])
                P = np.concatenate([P, more[~in_the_way(more, tip, front)]])
                n = len(P)
            opens = 9.2 + 0.52 * np.hypot(P[:, 0], P[:, 2]) + 0.35 * (P[:, 1] - 2) + rng.uniform(0, 0.7, n)
            long = np.full(n, 0.95) if first else np.minimum(0.55 + 1.05 * rng.random(n) ** 1.5, P[:, 1] - 0.70)
            # they open at the end of one lap, and the storm of the next lap takes them
            gone = LAP + 4.9 + 2.9 * rng.random((n, count)) + 0.12 * (P[:, :1] + 2)
            size = 0.092 if first else 0.068
            self.batches.append(Racemes(rng, P, long, size, count, fine, opens, gone, (0.35, 1.5), (3.0, 7.0)))
        P, w = (np.array(q) for q in zip(*[q for q in green if not in_the_way(q[0], tip, front)]))
        b = Leaves(rng, P, w, rng.uniform(0.11, 0.17, len(P)), 10.6 + rng.uniform(0, 1.6, len(P)), LAP + rng.uniform(5.0, 7.8, len(P)))
        b.turn, b.fall.wind, b.shade = b.turn + 99, b.fall.wind * 5, b.shade * 0.50
        self.batches.append(b)
        a = math.degrees(side)
        turn = side - math.radians(24)                # behind the tree, left of it, as the camera stands then
        foot = np.array([-4.2 * math.sin(turn) - 2.0 * math.cos(turn), -0.9, -4.2 * math.cos(turn) + 2.0 * math.sin(turn)])
        self.grass, self.rain, self.bolt, self.flies = Grass(rng), Rain(rng), Lightning(rng, foot), Fireflies(rng)
        keys = np.array([  # time, target x y z, distance, turned by, height in degrees
            (0.0, tip[0], tip[1] - 0.27, tip[2], 0.66, a + 6, 0),
            (1.1, tip[0], tip[1] - 0.42, tip[2], 0.98, a + 1, 3),
            (2.7, 0.6 * tip[0], 1.75, 0.6 * tip[2], 3.6, a - 10, 1),
            (4.4, 0.0, 1.62, 0, 8.0, a - 16, 2),
            (7.0, 0.15, 1.65, 0, 8.3, a - 24, 2),
            (9.3, 0.0, 1.85, 0, 6.2, a - 30, 0),
            (11.6, 0.0, 1.70, 0, 7.7, a - 20, 1),
            (12.7, 0.0, 1.70, 0, 7.2, a - 10, 1),
            (14.0, 0.8 * tip[0], tip[1] - 0.35, 0.8 * tip[2], 2.3, a + 6, 1)])
        keys[:, 4] = np.log(keys[:, 4])
        keys = np.concatenate([keys + [[lap * LAP, 0, 0, 0, 0, 0, 0]] for lap in (-1, 0, 1)])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])
    def place(self, t):
        x, y, z, d, a, e = self.path(t)
        k = 0.020 * storm(t)                          # the storm shakes the camera, too
        x, y = x + k * math.sin(11 * t) + 0.6 * k * math.sin(17 * t + 1), y + k * math.sin(13 * t + 2)
        d, a, e = math.exp(d), math.radians(a), math.radians(e)
        return (x + d * math.sin(a) * math.cos(e), y + d * math.sin(e), z + d * math.cos(a) * math.cos(e)), (x, y, z), d

    def view(self, t):
        eye, at, _ = self.place(t)
        return look(eye, at)

    def shot(self, t):
        cam, d = self.view(t), self.place(t)[2]
        P, U, V, col, c, born = self.wood
        out = [grown((P + sway(P, t), U, V, col * (0.45 + 0.55 * smooth(0.9, 3.6, d)), c, born), t, HOT)]
        for b in self.batches:
            dim = 1 if b is self.batches[0] else 0.30 + 0.70 * smooth(0.9, 3.2, d)      # up close, only one chain matters
            for now in (t, t + LAP):                  # what opens in this lap, and what the last one left
                cells = b.cells(now, cam[0], sway) if isinstance(b, Leaves) else b.cells(now, cam[0])
                out += [(P, U, V, col * dim, c) for P, U, V, col, c in cells]
        out += self.grass.cells(t, cam[0])
        power = (1 - 0.30 * storm(t)) * (1 + 1.1 * flash(t))
        out = [(P, U, V, col * power, c) for P, U, V, col, c in out]
        haze = d + 1.5, d + 9
        img, emit, cover = bloom.draw(out + self.flies.cells(t, cam[0]), cam, haze)
        for w, front in ((self.rain, 1), (self.bolt, 0)):                # these are light: they darken nothing
            cells = w.cells(t, cam[0])
            if cells:
                a, b, _ = bloom.draw(cells, cam, haze)
                seen = 1 if front else 1 - cover
                img, emit = img + a * seen, emit + b * seen
        return img, emit, cover

    def frame(self, t):
        bloom.AIR.update(dim=hour(DIM, t), pale=hour(PALE, t))
        d = self.place(t)[2]
        img, emit, cover = bloom.expose(self.shot, t, d, self.view)
        stage = bloom.finish(img, emit * (0.70 + 0.35 * smooth(1.0, 6.0, d)), 1 + 1.3 * math.exp(-d / 1.3))
        old = 1 - smooth(5.0, 8.4, t)                 # the storm brings new clouds
        sky = sum(k * bloom.backdrop(now) for k, now in ((old, t + LAP), (1 - old, t)) if k > 0)
        sky = (sky * (1 + 1.6 * flash(t)) + T([0.10, 0.12, 0.20])[None, :, None, None] * flash(t)).clamp(0, 1)
        return bloom.develop(stage + (1 - stage) * sky * (1 - cover), t)


if __name__ == "__main__":
    bloom.main(Storm, "wisteria.mp4")
