"""New Year 2027 fireworks over a sleeping town. Every flower, ring, snowflake and heart wishes it in 18 languages."""
import math
import sys

import numpy as np
import torch

import bloom
import cherry
import lily
import rose
import wisteria
from bloom import DEV, SIDES, T, look, smooth

# ---- change these ----
GREETING = "HAPPY NEW YEAR"
YEAR = "2027"
GOLD = (1.00, 0.76, 0.26)
CHAMPAGNE = (1.00, 0.88, 0.64)
ROSE_GOLD = (1.00, 0.56, 0.52)
VIOLET = (0.76, 0.54, 1.00)
SNOW = (0.78, 0.86, 1.00)
HOT = (1.00, 0.72, 0.28)

NY_PHRASES = [
    "happy new year 2027", "feliz año nuevo", "明けましておめでとう",
    "bonne année 2027", "с новым годом", "buon anno 2027",
    "새해 복 많이 받으세요", "frohes neues jahr", "新年快乐 2027",
    "mutlu yıllar 2027", "καλή χρονιά", "สวัสดีปีใหม่",
    "feliz ano novo", "gelukkig nieuwjaar", "gott nytt år",
    "szczęśliwego nowego roku", "la mulți ani 2027", "šťastný nový rok",
]

# Re-register New Year phrases & atmosphere after importing the other films
bloom.write(*NY_PHRASES, f"{GREETING} {YEAR}")
bloom.WORDS[:] = bloom.WORDS[:len(NY_PHRASES)]
bloom.smoke_letters.cache_clear()
bloom.noise.cache_clear()
bloom.AIR.update(seed=2027, dim=(0.06, 0.08, 0.28), pale=(0.94, 0.72, 0.42), wide=1.15, tall=0.85)
bloom.TONES.update(string=(255, 220, 148), number=(255, 240, 198), keyword=(255, 166, 62),
                   name=(255, 248, 226), operator=(196, 174, 214), line=(84, 62, 28))
bloom.CRISP, bloom.APERTURE = 0.35, 0.0022


def title_line(text, y, z, w, h, color, born_start, born_step=0.08, arch=0.0):
    """A crisp cutout sky title centered at (0, y, z)."""
    c = bloom.spell(text)
    xs = (np.arange(len(c)) - (len(c) - 1) / 2) * w
    rows = np.stack([xs, 0 * xs, c, born_start + born_step * np.arange(len(c))], 1)[c > 0]
    x, _, cc, born = T(rows).T
    o = 0 * x
    P = torch.stack([x, y - arch * x * x, torch.full_like(x, z)], -1)
    U = torch.stack([o + w / 2, -arch * x * w, o], -1)
    V = T([0.0, h / 2, 0.0]).expand_as(P)
    return P, U, V, T(color).expand_as(P), cc * (1 + SIDES), born


def shockwave_ring(center, start, t, max_r=3.6, color=CHAMPAGNE, life=2.8):
    """Expanding circular firework text ring in the sky behind the year."""
    age = t - start
    if not 0.0 < age < life:
        return None
    frac = age / life
    r = 0.25 + max_r * (1 - (1 - frac) ** 2.2)
    text = np.tile(np.r_[bloom.WORDS[0], 0, bloom.WORDS[1 % len(bloom.WORDS)], 0], 3)
    n = len(text)
    a = 2 * math.pi * np.arange(n) / n + 0.28 * age
    h = min(2 * math.pi * r / n / 0.62, 0.13)
    sin, cos, o = np.sin(a), np.cos(a), 0 * a
    cx, cy, cz = center
    fade = math.sin(math.pi * min(1, age / 0.35) * 0.5) * (1 - frac) ** 1.35
    keep = text > 0
    P = T(np.stack([cx + r * sin, cy + r * cos, o + cz], 1)[keep])
    U = T(np.stack([cos, -sin, o], 1)[keep]) * (0.29 * h)
    V = T(np.stack([sin, cos, o], 1)[keep]) * (0.50 * h)
    col = (T(color) * (1.25 * fade)).expand(len(P), 3)
    return P, U, V, col, torch.as_tensor(text[keep], device=DEV).long() * (1 + SIDES)


class SoftSnow:
    """Gentle six-armed crystal snowflakes made of digits drifting over the town."""

    def __init__(self, rng, count=260):
        self.x0 = T(rng.uniform(-5.5, 5.5, count))
        self.z0 = T(rng.uniform(-3.0, 2.8, count))
        self.y0 = T(rng.uniform(0.0, 7.2, count))
        self.speed = T(rng.uniform(0.32, 0.72, count))
        self.ph = T(rng.uniform(0, 6.28, count))
        self.size = T(rng.uniform(0.018, 0.036, count))
        self.ax = bloom.unit(T(rng.normal(size=(count, 3))))
        self.ay = bloom.unit(torch.linalg.cross(self.ax, T(rng.normal(size=(count, 3)))))
        arm, k = np.arange(12) // 2 * math.pi / 3, np.arange(12) % 2 + 0.85
        self.arm = T(np.stack([np.cos(arm), np.sin(arm)], 1)), T(k)[:, None]
        self.c = T(np.tile([bloom.CODE[ch][0] for ch in (YEAR[0], YEAR[-1])], 6)).long() * (1 + SIDES)

    def cells(self, t):
        y = (self.y0 - self.speed * t) % 7.2 - 1.6
        x = self.x0 + 0.22 * torch.sin(0.9 * t + self.ph)
        z = self.z0 + 0.14 * torch.cos(0.7 * t + 2 * self.ph)
        edge = ((y + 1.6) / 0.8).clamp(0, 1) * ((5.6 - y) / 0.8).clamp(0, 1)
        m = edge > 0.05
        c, n = torch.stack([x, y, z], -1)[m][:, None], int(m.sum())
        turn = (0.75 * t + self.ph)[m][:, None]
        axis = torch.linalg.cross(self.ax, self.ay)[m]
        X = cherry.spin(self.ax[m], axis, turn)[:, None]
        Y = cherry.spin(self.ay[m], axis, turn)[:, None]
        (cs, k), size = self.arm, (self.size * edge)[m][:, None, None]
        d, e = X * cs[:, :1] + Y * cs[:, 1:], Y * cs[:, :1] - X * cs[:, 1:]
        P, U, V = c + d * k * size, d * size * 0.55, e * size * 0.45
        return [(P.reshape(-1, 3), U.reshape(-1, 3), V.reshape(-1, 3), (T(SNOW) * 0.95).expand(n * 12, 3), self.c.repeat(n))]


class ConfettiPetals:
    """Delicate falling heart confetti in rose-gold, gold, pink, and champagne."""

    def __init__(self, rng, count=56):
        self.x0 = rng.uniform(-4.4, 4.4, count)
        self.z0 = rng.uniform(-1.8, 1.8, count)
        self.y0 = rng.uniform(0.0, 8.5, count)
        self.speed = rng.uniform(0.45, 0.90, count)
        self.ph = rng.uniform(0, 6.28, count)
        self.size = rng.uniform(0.045, 0.085, count)
        palette = [ROSE_GOLD, GOLD, (1.00, 0.42, 0.68), CHAMPAGNE]
        self.tones = [palette[i % len(palette)] for i in range(count)]
        self.count = count

    def cells(self, t):
        if t < 2.2:
            return []
        fade = smooth(2.2, 4.2, t)
        ch = torch.as_tensor([bloom.CODE["♥"][0] * (1 + SIDES)], device=DEV).long()
        out = []
        for i in range(self.count):
            y = (self.y0[i] - self.speed[i] * t) % 8.5 - 2.3
            x = self.x0[i] + 0.35 * math.sin(0.95 * t + self.ph[i])
            z = self.z0[i] + 0.18 * math.cos(0.75 * t + self.ph[i])
            a, b = self.ph[i] + 1.3 * t, self.ph[i] * 2 + 0.9 * t
            u = T([math.cos(a), math.sin(a) * math.cos(b), math.sin(a) * math.sin(b)])
            v = bloom.unit(torch.linalg.cross(u, T([math.sin(b), 0.3, math.cos(b)])))
            s = self.size[i] * fade
            out.append((T([[x, y, z]]), (u * s * 0.85)[None], (v * s)[None], (T(self.tones[i]) * 1.15)[None], ch))
        return out


class NewYear2027:
    def __init__(self, clean=False):
        from scipy.interpolate import PchipInterpolator
        keys = np.array([  # time, eye x y z, target x y z
            (0.0,  -0.52, -2.51,  1.31,  -0.515, -2.55, 0.90),
            (0.75, -0.46, -2.50,  1.33,  -0.465, -2.548, 0.90),
            (1.4,  -0.02, -2.42,  1.95,  -0.02,  -2.38, 0.85),
            (2.1,   0.30, -2.20,  3.90,   0.00,  -1.45, 0.65),
            (2.8,   0.75, -2.00,  5.90,   0.00,  -0.20, 0.50),
            (4.4,   1.80, -1.55,  7.80,   0.00,   0.05 if clean else 0.00, 0.30),
            (7.0,   0.85, -1.00,  9.90,   0.00,   0.45 if clean else 0.35, 0.10),
            (9.8,  -1.40, -0.10, 11.90 if clean else 12.20, 0.00, 1.20 if clean else 0.95, 0.00),
            (12.4, -0.65,  0.65, 13.00 if clean else 13.80, 0.00, 1.38 if clean else 1.20, 0.00),
            (15.0,  0.40,  1.05, 13.10 if clean else 13.90, 0.00, 1.40 if clean else 1.22, 0.00),
        ])
        self.path = PchipInterpolator(keys[:, 0], keys[:, 1:])
        rng = np.random.default_rng(2027)
        self.model, self.town = lily.Lily(), lily.town(rng)
        self.window = (self.town[3][:, :1] >= 1.5).float()
        fuse = lily.Rocket([(-0.95, -2.57, 0.90), (-0.50, -2.55, 0.90), (-0.05, -2.57, 0.90)],
                           -1.15, 2.4, rng, 0.024, 1.0, 0.36, (0.62, 0.40, 0.12))
        self.rockets, self.bursts = [fuse], []
        for n, (at, axis, size, when, tint) in enumerate(lily.FLOWERS):
            p, a = np.array(at), np.array(axis) / np.linalg.norm(axis)
            if n == 0:
                points = [(-0.05, -2.57, 0.90), (0.05, -2.45, 0.86), lily.KNOT + [0.02, 0, 0.12],
                          (0.0, -0.50, 0.45), p - 0.06 * a]
                self.rockets.append(lily.Rocket(points, 1.25, when - 1.25, rng, slow=0.75))
            else:
                turn = 2.4 * n
                points = [lily.KNOT + [-0.42 * p[0], -1.20, 0.1 * math.sin(turn)],
                          lily.KNOT + 0.07 * np.array([math.cos(turn), 0, math.sin(turn)]),
                          lily.KNOT + 0.55 * (p - lily.KNOT) + [0.10 * p[0], -0.12, -0.12],
                          p - 0.06 * a]
                self.rockets.append(lily.Rocket(points, when - 1.15, 1.15, rng))
            self.bursts.append(lily.Burst(at, when, 1.75 * size, 190, rng, GOLD if tint is lily.WHITE else CHAMPAGNE))
        palette = [GOLD, CHAMPAGNE, VIOLET, ROSE_GOLD, (0.55, 0.82, 1.00)]
        for k, dx in enumerate((-1.26, -0.42, 0.42, 1.26)):
            self.bursts.append(lily.Burst((dx, 4.18, -1.6), 9.95 + 0.14 * k, 1.95, 220, rng, palette[k % len(palette)], 2.6))
        for k in range(24):
            side = -1 if k % 2 == 0 else 1
            at = (side * rng.uniform(1.4, 4.4), rng.uniform(0.8, 5.2), rng.uniform(-3.8, -2.0))
            self.bursts.append(lily.Burst(at, 10.6 + 0.18 * k, rng.uniform(1.5, 2.6), 240, rng, palette[k % len(palette)], 2.5))
        self.bow = lily.Night.tie(9.6)
        self.twigs, self.puffs, self.phase = lily.breath(np.random.default_rng(2028))
        self.stems = tuple(torch.cat(c) for c in zip(*[r.stem for r in self.rockets]))
        self.snow = SoftSnow(np.random.default_rng(2029))
        self.confetti = ConfettiPetals(np.random.default_rng(2030))
        self.flies = wisteria.Fireflies(np.random.default_rng(2031), count=85)
        self.flies.r = self.flies.r * 1.45
        self.flies.y = self.flies.y * 1.9 - 1.1
        self.flies.start = T(np.random.default_rng(2032).uniform(6.5, 11.5, 85))
        if clean:
            self.title_top = title_line(GREETING, 5.08, 0.0, 0.22, 0.37, CHAMPAGNE, 9.4, 0.06, arch=0.020)
            self.title_year = title_line(YEAR, 4.22, 0.08, 0.64, 1.08, (1.00, 0.78, 0.24), 9.95, 0.14)
        else:
            self.title_top = title_line(GREETING, 4.90, 0.0, 0.205, 0.35, CHAMPAGNE, 9.4, 0.06, arch=0.020)
            self.title_year = title_line(YEAR, 4.08, 0.08, 0.60, 1.02, (1.00, 0.78, 0.24), 9.95, 0.14)

    def flash(self, t):
        return sum(math.exp(-(t - b.start) / 0.45) * (1 - math.exp(-(t - b.start) / 0.07)) * (1.0 if n < len(lily.FLOWERS) else 0.50)
                   for n, b in enumerate(self.bursts) if t > b.start)

    def cells(self, t, eye):
        P, U, V, col, c, born = self.town
        dark = col * (0.78 + 1.9 * min(self.flash(t), 1.8))
        shine = (col - 1) * 1.02
        out = [bloom.grown((P, U, V, torch.where(self.window > 0, shine, dark), c, born), t, HOT)]
        wave = -3.0 + 7.6 * (t - 12.6) / 1.8
        lit = lambda P: 1 + 1.35 * torch.exp(-((P[:, 1:2] - wave) / 0.42) ** 2)
        P, U, V, col, c, born = self.puffs
        puffs = P, U, V, col * (0.85 + 0.35 * torch.sin(2.6 * t + self.phase) ** 3)[:, None], c, born
        for (P, U, V, col, c, born), gain in ((self.stems, 1), (self.bow, 1), (self.twigs, 1), (puffs, 0.22)):
            out.append(bloom.grown((P, U, V, col * (1 + gain * (lit(P) - 1)), c, born), t, HOT))
        for i, (at, axis, size, when, tint) in enumerate(lily.FLOWERS):
            age = t - when
            if age <= 0:
                continue
            pop = 1 - 0.94 * math.exp(-5.0 * age)
            nod = 0.035 * math.sin(1.2 * t + 1.7 * i)
            o = smooth(-0.25, 1.9, age)
            P, U, V, col, c, born = bloom.place(self.model.cells(o, size * pop, tint),
                                                np.array(axis) + [nod, 0.5 * nod, 0], at, 0.5 * i)
            col = col * lit(P) * (1 + 1.6 * math.exp(-age / 0.35))
            out.append(bloom.grown((P, U, V, col, c, when + born), t, HOT))
        if t > 3.5:
            out.append(rose.dust(t, eye.cpu().numpy(), max(float(eye[2]), 2.0), count=360))
        for r in self.rockets:
            out += r.sparks(t)
        for b in self.bursts:
            out += b.cells(t)
        for st, col, mr in ((9.95, GOLD, 3.8), (11.15, VIOLET, 4.2), (12.45, ROSE_GOLD, 4.4)):
            ring = shockwave_ring((0.0, 4.16, -1.4), st, t, max_r=mr, color=col, life=2.9)
            if ring is not None:
                out.append(ring)
        out += self.snow.cells(t) + self.confetti.cells(t) + self.flies.cells(t, eye)
        return out

    def view(self, t):
        p = self.path(t)
        return look(p[:3], p[3:]), float(np.linalg.norm(p[:3] - p[3:]))

    def shot(self, t):
        cam, d = self.view(t)
        cells = self.cells(t, cam[0])
        haze = (d + 1.0, d + 11.0)
        if t > 9.4:
            extras = []
            for part, hot in ((self.title_top, CHAMPAGNE), (self.title_year, GOLD)):
                bc = bloom.grown(part, t, hot, fade=True)
                if len(bc[0]):
                    pulse = 1.18 + 0.16 * math.sin(3.4 * t) if part is self.title_year else 1.12
                    extras.append((bc[0], bc[1], bc[2], bc[3] * pulse, bc[4]))
            if extras:
                cutout = torch.cat(
                    [torch.zeros(len(p[0]), dtype=torch.bool, device=DEV) for p in cells]
                    + [torch.ones(len(p[0]), dtype=torch.bool, device=DEV) for p in extras]
                )
                return bloom.draw(cells + extras, cam, haze, cutout=cutout)
        return bloom.draw(cells, cam, haze)

    def frame(self, t):
        d = self.view(t)[1]
        img, emit, cover = bloom.expose(self.shot, t, d, lambda t: self.view(t)[0])
        stage = bloom.finish(img, emit * (0.78 + 0.55 * smooth(1.0, 7.0, d)), 1 + 1.4 * math.exp(-d / 1.3))
        p = self.path(t)
        pan = 0.5 * (p[4] - p[1]) / d
        sky = bloom.smoke(t, pan) * (0.78 + 0.55 * min(self.flash(t), 1.6)) + bloom.sparkles(t, 64, pan)
        return bloom.develop(stage + (1 - stage) * sky.clamp(0, 1) * (1 - cover), t)


if __name__ == "__main__":
    clean = "--clean" in sys.argv
    if clean:
        sys.argv.remove("--clean")
        bloom.STAGE_H, bloom.FOCAL = 1920, 2150.0
        bloom.smoke_letters.cache_clear()
        bloom.noise.cache_clear()

        def develop_clean(stage, t):
            img = bloom.grade(stage).clamp(0, 1)
            img = img + (torch.rand_like(img[:, :1]) - 0.5) / 255
            return (img[0].clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy()

        bloom.develop = develop_clean
    bloom.main(lambda: NewYear2027(clean=clean), "newyear2027.mp4")
