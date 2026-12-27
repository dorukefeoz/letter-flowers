"""An orchid rising from still water. The ripples say it in every language."""
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

import bloom
from bloom import CELL_H, CELL_W, DEV, FOCAL, STAGE_H, T, W, grown, look, place, sheet, smooth, write_rows

# ---- change these ----
MESSAGE = "i love you"
FACE = bloom.font_file("segoeuib.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf") or bloom.FONT
VIOLET = (0.50, 0.08, 1.00)
LILAC = (0.86, 0.52, 1.00)
VEIN = (0.95, 0.05, 0.75)
LIP = (1.00, 0.04, 0.42)
GOLD = (1.00, 0.70, 0.16)
WATER = (0.12, 0.62, 0.78)
HOT = (0.90, 0.55, 1.00)

bloom.AIR.update(seed=41, dim=(0.06, 0.24, 0.34), pale=(0.34, 0.86, 0.92), wide=1.5, tall=0.62)
bloom.TONES.update(string=(150, 226, 232), number=(255, 206, 140), keyword=(190, 110, 255),
                   name=(236, 220, 255), operator=(150, 130, 190), line=(44, 26, 70))


# ---- the flower ----
class Orchid:
    """Three narrow sepals, two wide petals and a small painted lip."""
    #        angle, length, half width, widest at, first and last tilt (open), kind
    PARTS = [(90, 0.56, 0.21, 0.55, 78, 98, 0), (218, 0.55, 0.21, 0.55, 80, 100, 0), (322, 0.55, 0.21, 0.55, 80, 100, 0),
             (12, 0.60, 0.40, 0.62, 70, 92, 1), (168, 0.60, 0.40, 0.62, 70, 92, 1),
             (270, 0.34, 0.13, 0.60, 34, 96, 2), (232, 0.20, 0.10, 0.60, 20, 30, 2), (308, 0.20, 0.10, 0.60, 20, 30, 2)]

    def __init__(self, fine=0.72):
        self.cw, self.ch = CELL_W * fine, CELL_H * fine
        cols = {k: [] for k in "x y c yn ang L W a b kind rim".split()}
        for n, (ang, L, half, wide, a, b, kind) in enumerate(self.PARTS):
            x, y, c = write_rows(half, L, self.cw, self.ch, 3 * n)
            yn = y / L
            p = math.log(0.5) / math.log(wide)                      # moves the widest point
            edge = half * np.sin(np.pi * np.clip(yn, 0, 1) ** p) ** (0.62 if kind == 1 else 0.8)
            keep = np.abs(x) < edge
            row = dict(x=x, y=y, c=c, yn=yn, ang=math.radians(ang), L=L, W=half, a=a, b=b, kind=kind,
                       rim=np.abs(x) / np.maximum(edge, 1e-6))
            for k, v in row.items():
                cols[k].append(np.broadcast_to(v, x.shape)[keep])
        for k, v in cols.items():
            setattr(self, k, T(np.concatenate(v)))
        self.born = 0.75 * self.yn + 0.25 * (0.5 + 0.5 * self.ang.sin())
        yn, rim = self.yn[:, None], self.rim[:, None]
        col = torch.lerp(T(VIOLET), T(LILAC), (0.95 * ((rim - 0.45) / 0.55).clamp(0, 1) ** 1.5 + 0.25 * yn ** 2).clamp(0, 1))
        fan = torch.sin(self.x / self.W / (0.25 + self.yn) * 13)[:, None].abs() ** 6      # veins open like a fan
        col = torch.lerp(col, T(VEIN), 0.9 * fan * (1 - yn) ** 0.7)
        lip = torch.lerp(T(GOLD), T(LIP), ((yn - 0.12) / 0.3).clamp(0, 1))
        self.col = torch.where(self.kind[:, None] == 2, lip * 1.25, col * (0.70 + 0.30 * yn))

    def bend(self, x, y, o):
        rad = math.pi / 180
        a = rad * (4 + (self.a - 4) * o)
        turn = rad * (26 + 30 * (1 - o)) * (1 - o) + rad * (self.b - self.a) * o
        turn = turn + 1e-3
        th = a + turn * y / self.L
        r = 0.02 + self.L / turn * (a.cos() - th.cos())
        f = self.L / turn * (th.sin() - a.sin())
        bowl = torch.where(self.kind == 1, 0.55, 1.6) * (1.3 - 0.5 * o)
        f = f + bowl * x * x + 0.018 * o * torch.sin(9 * x / self.W + self.ang) * (y / self.L) ** 2
        x = x * (0.45 + 0.55 * o)
        r = r + 0 * x
        ca, sa = self.ang.cos(), self.ang.sin()
        f = f + torch.where(self.kind == 2, 0.05, torch.where(self.kind == 1, 0.015, 0.0))
        return torch.stack([r * ca + x * sa, r * sa - x * ca, f], -1)

    def cells(self, o, size):
        P = self.bend(self.x, self.y, o)
        U = self.bend(self.x + self.cw / 2, self.y, o) - P
        V = self.bend(self.x, self.y + self.ch / 2, o) - P
        return P * size, U * size, V * size, self.col, self.c.long(), self.born


# ---- stems, buds, ripples ----
def curve(points, n=500):
    """A smooth path through points, evenly spaced along its length."""
    from scipy.interpolate import CubicSpline
    p = np.array(points, float)
    k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = CubicSpline(k, p)(np.linspace(0, k[-1], 4 * n))
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, run[-1], n), run, q[:, i]) for i in range(3)], 1), run[-1]


def tube(path, length, radius, start, seconds, color, scale=0.8):
    way, half, round_, n = T(path), length / 2, 2 * math.pi * radius, len(path)
    side = torch.gradient(way, dim=0)[0]
    side = bloom.unit(torch.linalg.cross(side, T([0.0, 0.0, 1.0]).expand_as(side)))

    def fn(x, y):
        k = ((x + half) / length * (n - 1)).clamp(0, n - 1.01)
        i = k.long()
        mid, s = torch.lerp(way[i], way[i + 1], (k - i)[:, None]), side[i]
        th = y / radius
        return mid + radius * (-s * th.sin()[:, None] + T([0.0, 0.0, 1.0]) * th.cos()[:, None])

    return sheet(fn, half, round_, lambda x, y: T(color) * (0.8 + 0.4 * ((x + half) / length)[:, None]),
                 scale=scale, born=lambda x, y: start + seconds * (x + half) / length)


def ripples():
    """Rings of text on the water. The first ones are written slowly."""
    out, r, k, word = [], 0.17, 0, 0
    while r < 16:
        h = 0.080 * (1 + r / 3.2)
        room, text, first = 2 * math.pi * r / (0.585 * h), [], len(bloom.WORDS[word % len(bloom.WORDS)])
        while len(text) < room - 5:                             # whole phrases only
            text += [*bloom.WORDS[word % len(bloom.WORDS)], 0]
            word += 1
        c, n = np.array(text), len(text)
        a = 2 * math.pi * (np.arange(n) - (first - 1) / 2) / n + (0 if k < 2 else 2.4 * k)   # clockwise from the far side
        turn = ((a + 1.35) % (2 * math.pi)) / (2 * math.pi)
        born = -0.55 + 0.34 * k + 1.7 * turn if k < 7 else 1.6 + 1.05 * np.log(r) * 1.3 + 0.6 * turn
        side = bloom.HALF[c]                                    # both halves of a wide letter share one angle
        a = a - side * math.pi / n
        x, z = r * np.sin(a) + 0.29 * h * side * np.cos(a), -r * np.cos(a) + 0.29 * h * side * np.sin(a)
        out.append(np.stack([x, 0 * a, z, a, 0 * a + h, c, 0 * a + born], 1)[c != 0])
        r, k = r + 1.5 * h, k + 1
    a = T(np.concatenate(out))
    z, h, ang = 0 * a[:, 0], a[:, 4], a[:, 3]
    U = torch.stack([ang.cos(), z, ang.sin()], -1) * (0.29 * h)[:, None]
    V = torch.stack([ang.sin(), z, -ang.cos()], -1) * (0.5 * h)[:, None]
    return a[:, :3], U, V, T(WATER).expand(len(a), 3), a[:, 5] * (1 + bloom.SIDES), a[:, 6]


def swell(r, t):
    """Slope of the ripples at distance r from the stem."""
    return torch.cos(7.5 * r - 4.2 * t) * torch.exp(-r / 5)


def letter_on_water(start):
    """The message once more, large, made of its own small letters."""
    font = ImageFont.truetype(FACE, 200)
    box = font.getbbox(MESSAGE)
    im = Image.new("L", (box[2] - box[0] + 8, box[3] - box[1] + 8))
    ImageDraw.Draw(im).text((4 - box[0], 4 - box[1]), MESSAGE, 255, font=font)
    ink = np.asarray(im) / 255.0
    wide, deep = 3.3, 1.75
    x, y, c = write_rows(wide / 2, deep, 0.019, 0.050)
    px = ((x / wide + 0.5) * (ink.shape[1] - 1)).astype(int)
    py = ((1 - y / deep) * (ink.shape[0] - 1)).astype(int)
    k = ink[py.clip(0, ink.shape[0] - 1), px.clip(0, ink.shape[1] - 1)] > 0.5
    x, y, c = T(x[k]), T(y[k]), T(c[k])
    o = 0 * x
    born = start + 1.5 * (x / wide + 0.5) + 0.7 * y / deep
    return torch.stack([x, o + 0.004, 3.15 - y], -1), T([0.0095, 0, 0]).expand(len(x), 3), \
        T([0, 0, -0.025]).expand(len(x), 3), T([0.95, 0.62, 1.00]).expand(len(x), 3) * 1.15, c, born


# ---- the scene ----
SPRAYS = [  # points of the stem, when it starts, flowers: (place along the stem, size)
    ([(0, -0.02, 0), (-0.42, 0.9, 0.02), (-0.62, 1.8, 0.05), (-0.10, 2.55, 0.12), (0.75, 2.62, 0.22), (1.45, 2.12, 0.32), (1.72, 1.55, 0.38)],
     1.9, [(0.42, 0.86), (0.515, 0.88), (0.60, 0.86), (0.685, 0.82), (0.765, 0.76), (0.84, 0.68)], [(0.91, 0.17), (0.96, 0.13), (1.0, 0.10)]),
    ([(0.03, -0.02, 0.03), (0.30, 0.55, 0.12), (0.28, 1.05, 0.22), (-0.25, 1.48, 0.34), (-0.95, 1.42, 0.42), (-1.42, 1.02, 0.46)],
     2.9, [(0.47, 0.74), (0.60, 0.74), (0.725, 0.70), (0.84, 0.60)], [(0.925, 0.14), (1.0, 0.10)])]


class Pond:
    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        keys = np.array([  # time, eye x y z, target x y z
            (0.0, 0.00, 1.10, 0.34, 0.00, 0.00, -0.10),
            (1.5, 0.05, 1.12, 0.52, 0.00, 0.00, -0.06),
            (3.2, 0.95, 0.72, 2.30, 0.00, 0.42, 0.00),
            (5.2, 2.60, 0.80, 4.30, 0.00, 1.10, 0.05),
            (8.0, 2.10, 1.05, 7.40, 0.05, 0.95, 0.10),
            (11.0, -0.90, 1.70, 8.90, 0.10, 0.75, 0.20),
            (15.0, -0.30, 3.05, 8.90, 0.10, 0.62, 0.35)])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])
        self.model, self.flowers, fixed = Orchid(), [], []
        green = (0.10, 0.46, 0.34)
        for n, (points, start, flowers, buds) in enumerate(SPRAYS):
            path, length = curve(points)
            seconds = 1.35 * length
            fixed.append(tube(path, length, 0.030, start, seconds, green))
            at = lambda s: path[min(int(s * 499), 499)]
            for k, (s, size) in enumerate(flowers):
                sway = (-1) ** k
                p = at(s) + np.array([0.0, 0.10 * sway, 0.20 + 0.34 * (k % 2)])
                stalk, l2 = curve([at(s), at(s) + [0.0, 0.07 * sway, 0.09], p])
                begin = start + seconds * s
                fixed.append(tube(stalk, l2, 0.018, begin, 0.35, green, 0.55))
                axis = np.array([0.16 * sway + 0.18 * p[0], -0.05 + 0.08 * sway, 1.0])
                self.flowers.append((p, axis, size, begin + 0.3, 0.12 * sway))
            for s, size in buds:
                q, L = at(s) + [0, -0.02, 0.06], 2.3 * size

                def bud(x, y, q=q, size=size, L=L):
                    r = size * 0.62 * torch.sin(math.pi * (y / L).clamp(0.01, 0.99) ** 0.8)
                    a = x / size * 1.7
                    return T(q) + torch.stack([r * a.sin(), y - L / 2, r * a.cos()], -1)
                fixed.append(sheet(bud, size * 1.85, L, lambda x, y, L=L: torch.lerp(T([0.20, 0.45, 0.42]), T([0.62, 0.20, 0.95]), (y / L)[:, None]),
                                   scale=0.55, born=lambda x, y, b=start + seconds * s, L=L: b + 0.7 * y / L))
        for k, (a, L) in enumerate([(-0.35, 1.35), (0.45, 1.25), (1.7, 1.10), (2.7, 1.0), (3.9, 1.05), (4.9, 1.15)]):
            P, U, V, col, c, born = bloom.leaf((0.05 * math.cos(a), 0.0, 0.05 * math.sin(a)), (math.cos(a), 0.62, math.sin(a)),
                                    L, 0.46, 0.17, start=2.4 + 0.25 * k)
            fixed.append((P, U, V, col * T([0.6, 0.62, 0.8]), c, born))
        self.fixed = tuple(torch.cat(c) for c in zip(*fixed))
        self.rings, self.words = ripples(), letter_on_water(11.2)

    def plant(self, t):
        out = [grown(self.fixed, t, HOT)]
        for i, (at, axis, size, start, spin) in enumerate(self.flowers):
            if t <= start:
                continue
            o = smooth(start + 0.9, start + 3.0, t)
            nod = 0.05 * math.sin(1.3 * t + 0.9 * i)
            P, U, V, col, c, born = place(self.model.cells(o, size), axis + [nod, 0.4 * nod, 0], at, spin)
            crest = t - 13.2 - 0.35 * at[1]                      # one last breath of light, rising
            col = col * (1 + 0.9 * math.exp(-(crest / 0.35) ** 2))
            out.append(grown((P, U, V, col, c, start + 1.7 * born), t, HOT))
        return out

    def water(self, t):
        P, U, V, col, c, born = self.rings
        r = torch.hypot(P[:, 0], P[:, 2])
        crest = (0.5 + 0.5 * torch.sin(7.5 * r - 4.2 * t)) ** 3
        early = math.exp(-max(t - 1.2, 0) / 1.2)
        light = 0.95 * early + (1 - early) * (0.10 + 0.85 * crest) * torch.exp(-r / 6)
        calm = smooth(10.6, 12.2, t) * ((P[:, 2] - 0.7) / 0.4).clamp(0, 1) * ((2.2 - P[:, 0].abs()) / 0.4).clamp(0, 1) \
            * ((3.9 - P[:, 2]) / 0.4).clamp(0, 1)
        out = [grown((P, U, V, col * (light * (1 - 0.88 * calm))[:, None], c, born), t, HOT)]
        if t > 11.2:
            P, U, V, col, c, born = self.words
            wave = 0.80 + 0.30 * torch.sin(7.5 * torch.hypot(P[:, 0], P[:, 2]) - 4.2 * t)
            P = P + torch.stack([0.018 * torch.sin(6 * P[:, 2] - 3 * t), 0 * P[:, 0], 0 * P[:, 0]], -1)
            out.append(grown((P, U, V, col * wave[:, None], c, born), t, HOT))
        return out

    def surface(self, t):
        """For each pixel: is it water, and which way do the ripples bend its view?"""
        p = self.path(t)
        eye, R = look(p[:3], p[3:])
        y, x = torch.meshgrid(torch.arange(STAGE_H, device=DEV) + 0.5, torch.arange(W, device=DEV) + 0.5, indexing="ij")
        ray = torch.stack([(x - W / 2) / FOCAL, (y - STAGE_H / 2) / FOCAL, torch.ones_like(x)], -1) @ R
        wet = ray[..., 1] < -1e-3
        far = (eye[1] / (-ray[..., 1]).clamp_min(1e-3)).clamp(0, 60)
        hx, hz = eye[0] + ray[..., 0] * far, eye[2] + ray[..., 2] * far
        r = torch.hypot(hx, hz)
        slope = swell(r, t) * (r / 0.4).clamp(0, 1)
        push = 0.055 * FOCAL / far.clamp_min(1.0)
        sx = x + push * (slope * hx / r.clamp_min(0.05) + 0.35 * torch.sin(5 * hz + 1.7 * t))
        return y, wet, sx, y + push * 0.8 * slope

    @staticmethod
    def bent(im, sx, sy):
        at = torch.stack([sx / W * 2 - 1, sy / STAGE_H * 2 - 1], -1)[None]
        return F.grid_sample(im, at, align_corners=False, padding_mode="zeros")

    def shot(self, t):
        p = self.path(t)
        cam, near = look(p[:3], p[3:]), float(np.linalg.norm(p[:3] - p[3:]))
        haze = (near + 1.5, near + 14)
        plant, down = self.plant(t), T([1, -1, 1])
        img, emit, cover = bloom.draw(plant, cam, haze)
        img2, emit2, cover2 = bloom.draw([(P * down, U * down, V * down, col * 0.62, c) for P, U, V, col, c in plant], cam, haze)
        _, emit3, _ = bloom.draw(self.water(t), cam, haze)
        _, wet, sx, sy = self.surface(t)
        away = (1 - 0.72 * smooth(10.8, 12.6, t)) * wet
        img = img + (1 - cover) * (self.bent(img2, sx, sy) * away + 1.3 * emit3)
        emit = emit + (1 - cover) * (0.55 * self.bent(emit2, sx, sy) * away + emit3)
        return img, emit, cover, self.bent(cover2, sx, sy)

    def frame(self, t):
        p = self.path(t)
        near = float(np.linalg.norm(p[:3] - p[3:]))
        img, emit, cover, cover2 = bloom.expose(self.shot, t, near, lambda t: look(self.path(t)[:3], self.path(t)[3:]))
        stage = bloom.finish(img, emit * (1 + 0.8 * smooth(1.0, 6.0, near)), 1 + 1.4 * math.exp(-near / 1.3))
        fall = (p[1] - p[4]) / math.hypot(p[0] - p[3], p[2] - p[5])
        horizon = 0.5 - fall * FOCAL / STAGE_H
        y, wet, sx, sy = self.surface(t)
        pan = horizon - 0.42
        sky = (bloom.smoke(t, pan) + bloom.sparkles(t, 40, pan)).clamp(0, 1)
        mirror = 2 * horizon * STAGE_H - sy
        under = self.bent(sky, sx, mirror) * 0.30 * (1 - cover2) * (mirror / 260).clamp(0, 1)   # fades towards the viewer
        back = torch.where(wet, under, sky * ((horizon * STAGE_H - y) / 40).clamp(0, 1))
        return bloom.develop(stage + (1 - stage) * back * (1 - cover), t)


if __name__ == "__main__":
    bloom.main(Pond, "orchid.mp4")
