#!/usr/bin/env python3
"""Astral Age Sprint: One Minute of Star Magic.

Generates a 60-second vertical pilot (1080x1920, H.264 + AAC) for an 80s
New Age space-magic fantasy series, entirely from original programmatic
art and synthesized sound: no borrowed footage, music, images or characters.

Pipeline:
  1. Render 8 shots (1080x1920 PNG) with numpy + PIL: nebula skies, chrome
     geometry, glowing sigils, crystals, and one original hooded traveller
     who appears in shot 1 and returns in shot 8.
  2. Slow push-in on each still (ffmpeg zoompan), crossfade between shots.
  3. Synthesize a 60s detuned synth-pad score with numpy, mix to stereo AAC.
  4. Build keyframes.jpg with the exact commands from the competition RULES.
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1080, 1920
SHOT_SEC = 7.5
N_SHOTS = 8
FPS = 30
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# 80s New Age palette
INK = (8, 6, 22)
VIOLET = (123, 47, 255)
MAGENTA = (255, 46, 136)
CYAN = (55, 230, 255)
TEAL = (25, 194, 184)
GOLD = (255, 215, 106)
PINK = (255, 122, 217)
ORANGE = (255, 138, 61)


# ---------------------------------------------------------------- helpers
def vgrad(top, bottom):
    """Vertical gradient as a float RGB array (H, W, 3)."""
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top = np.array(top, dtype=np.float32)
    bottom = np.array(bottom, dtype=np.float32)
    base = top[None, None, :] * (1 - t) + bottom[None, None, :] * t
    return np.repeat(base, W, axis=1)


def add_blob(arr, cx, cy, sigma, color, amp):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    g = np.exp(-d2 / (2 * sigma * sigma)) * amp
    arr += g[:, :, None] * np.array(color, dtype=np.float32)[None, None, :]
    return arr


def nebula(seed, top, bottom, blobs, noise=5.0):
    """Nebula sky: vertical gradient + soft colour blobs + grain."""
    rng = np.random.default_rng(seed)
    arr = vgrad(top, bottom)
    for (cx, cy, sigma, color, amp) in blobs:
        arr = add_blob(arr, cx, cy, sigma, color, amp)
    arr += rng.normal(0, noise, (H, W, 1)).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def starfield(img, seed, count=650, ymax=None):
    rng = np.random.default_rng(seed)
    ov = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(ov)
    ymax = ymax or H
    for _ in range(count):
        x = rng.uniform(0, W)
        y = rng.uniform(0, ymax)
        b = rng.uniform(0.35, 1.0)
        r = rng.uniform(0.6, 2.2)
        c = int(255 * b)
        tint = tuple(int(v) for v in rng.choice(
            [(c, c, c), (int(c * 0.8), int(c * 0.9), c),
             (c, int(c * 0.85), int(c * 0.8))]))
        d.ellipse([x - r, y - r, x + r, y + r], fill=tint)
        if b > 0.92:  # a few bright stars get a cross sparkle
            L = r * 5
            d.line([x - L, y, x + L, y], fill=tint, width=1)
            d.line([x, y - L, x, y + L], fill=tint, width=1)
    return ImageChops.screen(img, ov)


def glow_layer(draw_fn, blur=14):
    """Draw bright shapes on a black layer, blur, return for screen blend."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_fn(d)
    return layer.filter(ImageFilter.GaussianBlur(blur))


def screen(img, layer):
    return ImageChops.screen(img, layer)


def poly_gradient(img, points, top_color, bottom_color):
    """Fill a polygon with a vertical gradient (clipped to the polygon)."""
    ymin = max(0, int(min(p[1] for p in points)))
    ymax = min(H, int(max(p[1] for p in points)) + 1)
    grad = Image.new("RGB", (W, ymax - ymin))
    gd = ImageDraw.Draw(grad)
    for yy in range(ymax - ymin):
        t = yy / max(1, ymax - ymin - 1)
        col = tuple(int(top_color[i] * (1 - t) + bottom_color[i] * t)
                    for i in range(3))
        gd.line([(0, yy), (W, yy)], fill=col)
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    img.paste(grad, (0, ymin), mask.crop((0, ymin, W, ymax)))
    return img


def chrome_sphere(img, cx, cy, r, band_colors=(MAGENTA, GOLD, CYAN)):
    """An 80s chrome ball: rainbow band reflections + hot specular."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - cx) / r
    dy = (yy - cy) / r
    dist2 = dx * dx + dy * dy
    inside = dist2 <= 1.0
    # base: bright top-left, deep violet bottom-right
    light = np.clip(1.0 - (dx * 0.5 + dy * 0.7 + 0.4), 0.15, 1.0)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    base = np.array((26, 16, 64), dtype=np.float32)
    arr += base[None, None, :] * light[:, :, None]
    # horizontal rainbow bands by height on the sphere
    for i, col in enumerate(band_colors):
        band = np.exp(-((dy - (-0.45 + i * 0.45)) ** 2) / 0.02) * 0.85
        arr += band[:, :, None] * np.array(col, dtype=np.float32)[None, None, :]
    # specular hotspot
    spec = np.exp(-(((dx + 0.42) ** 2) + ((dy + 0.42) ** 2)) / 0.02)
    arr += spec[:, :, None] * 255.0
    # rim light on lower edge
    rim = np.exp(-((np.sqrt(dist2) - 0.97) ** 2) / 0.0004) * 0.9
    arr += rim[:, :, None] * np.array(CYAN, dtype=np.float32)[None, None, :]
    sphere = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    mask = Image.fromarray((inside * 255).astype(np.uint8), "L")
    img.paste(sphere, (0, 0), mask)
    return img


def draw_traveller(d, x, y, s, arm="down", rim_color=(168, 130, 255)):
    """Original hooded traveller silhouette. (x, y) = feet baseline, s = scale.

    Drawn twice: a violet offset copy for the rim light, then the dark body.
    """
    def shapes(dd, dx, dy, col):
        # cloak: shoulders -> flared hem
        dd.polygon([(x - 0.30 * s + dx, y - 1.52 * s + dy),
                    (x + 0.30 * s + dx, y - 1.52 * s + dy),
                    (x + 0.40 * s + dx, y - 0.85 * s + dy),
                    (x + 0.55 * s + dx, y + dy),
                    (x - 0.55 * s + dx, y + dy),
                    (x - 0.40 * s + dx, y - 0.85 * s + dy)], fill=col)
        # hood
        dd.ellipse([x - 0.33 * s + dx, y - 1.98 * s + dy,
                    x + 0.33 * s + dx, y - 1.34 * s + dy], fill=col)
        # hood point / cowl tip sweeping back
        dd.polygon([(x - 0.28 * s + dx, y - 1.85 * s + dy),
                    (x - 0.55 * s + dx, y - 1.55 * s + dy),
                    (x - 0.30 * s + dx, y - 1.45 * s + dy)], fill=col)
        if arm == "raised":
            dd.polygon([(x + 0.22 * s + dx, y - 1.45 * s + dy),
                        (x + 0.34 * s + dx, y - 1.50 * s + dy),
                        (x + 0.72 * s + dx, y - 2.15 * s + dy),
                        (x + 0.60 * s + dx, y - 2.20 * s + dy)], fill=col)
        elif arm == "out":
            dd.polygon([(x + 0.24 * s + dx, y - 1.42 * s + dy),
                        (x + 0.34 * s + dx, y - 1.52 * s + dy),
                        (x + 0.85 * s + dx, y - 1.30 * s + dy),
                        (x + 0.82 * s + dx, y - 1.18 * s + dy)], fill=col)

    shapes(d, 4, 0, rim_color)          # rim light, offset to the right
    shapes(d, 0, 0, (10, 7, 26))        # body
    # face shadow inside the hood (darker than the body)
    d.ellipse([x - 0.13 * s, y - 1.86 * s, x + 0.19 * s, y - 1.52 * s],
              fill=(2, 2, 10))
    # two faint star-eyes
    d.ellipse([x - 0.02 * s, y - 1.74 * s, x + 0.03 * s, y - 1.69 * s],
              fill=(200, 230, 255))
    d.ellipse([x + 0.09 * s, y - 1.74 * s, x + 0.14 * s, y - 1.69 * s],
              fill=(200, 230, 255))


def cliff(img, y_base, jag_seed=7, color=(12, 8, 30)):
    rng = np.random.default_rng(jag_seed)
    pts = [(0, H), (0, y_base)]
    x = 0
    while x < W:
        pts.append((x, y_base + rng.uniform(-26, 26)))
        x += rng.uniform(70, 160)
    pts += [(W, y_base), (W, H)]
    ImageDraw.Draw(img).polygon(pts, fill=color)
    return img


def title_block(img, title, subtitle):
    """Glowing 80s title: a blurred glow layer screen-blended underneath,
    then the same text drawn crisp on top so it stays readable."""
    f_big = ImageFont.truetype(FONT_BOLD, 92)
    f_small = ImageFont.truetype(FONT_REG, 40)
    spaced = " ".join(title)
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    tw = d.textlength(spaced, font=f_big)
    d.text(((W - tw) / 2, 300), spaced, font=f_big, fill=(255, 120, 200))
    sw = d.textlength(subtitle, font=f_small)
    d.text(((W - sw) / 2, 440), subtitle, font=f_small, fill=(150, 220, 255))
    d.line([(W / 2 - 150, 505), (W / 2 + 150, 505)], fill=GOLD, width=3)
    img = ImageChops.screen(img, layer.filter(ImageFilter.GaussianBlur(8)))
    d = ImageDraw.Draw(img)
    d.text(((W - tw) / 2, 300), spaced, font=f_big, fill=(255, 245, 252))
    d.text(((W - sw) / 2, 440), subtitle, font=f_small, fill=(225, 242, 255))
    d.line([(W / 2 - 150, 505), (W / 2 + 150, 505)], fill=GOLD, width=3)
    return img


def sigil_ring(d, cx, cy, r, color, width=5):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=width)
    d.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82],
              outline=color, width=3)
    for k in range(24):
        a = math.radians(k * 15)
        x1 = cx + math.cos(a) * r * 0.88
        y1 = cy + math.sin(a) * r * 0.88
        x2 = cx + math.cos(a) * r * 0.98
        y2 = cy + math.sin(a) * r * 0.98
        d.line([x1, y1, x2, y2], fill=color, width=3)
    # rune glyphs on the ring: triangles, bars, dots
    for k in range(12):
        a = math.radians(k * 30 + 7)
        gx = cx + math.cos(a) * r * 0.70
        gy = cy + math.sin(a) * r * 0.70
        if k % 3 == 0:
            d.polygon([(gx, gy - 16), (gx + 14, gy + 12), (gx - 14, gy + 12)],
                      outline=color, width=3)
        elif k % 3 == 1:
            d.line([gx - 12, gy - 12, gx + 12, gy + 12], fill=color, width=4)
            d.line([gx + 12, gy - 12, gx - 12, gy + 12], fill=color, width=4)
        else:
            d.ellipse([gx - 8, gy - 8, gx + 8, gy + 8], outline=color, width=3)
    # inner star
    pts = []
    for k in range(10):
        ang = math.radians(-90 + k * 36)
        rr = r * 0.55 if k % 2 == 0 else r * 0.24
        pts.append((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr))
    d.polygon(pts, outline=color, width=4)


def crystal(img, points, top_color, bottom_color, edge_color):
    poly_gradient(img, points, top_color, bottom_color)
    d = ImageDraw.Draw(img)
    d.line(points + [points[0]], fill=edge_color, width=4, joint="curve")
    # facet lines from the tip
    tip = points[0]
    for p in points[2:-1]:
        d.line([tip, p], fill=edge_color, width=2)
    return img


# ---------------------------------------------------------------- shots
def shot1():
    """Opening: the hooded traveller on a cliff under a nebula sky."""
    img = nebula(11, (10, 4, 38), (42, 10, 66),
                 [(260, 420, 320, MAGENTA, 0.55), (860, 700, 380, VIOLET, 0.5),
                  (540, 240, 260, (255, 120, 90), 0.35),
                  (700, 1250, 420, TEAL, 0.35)])
    img = starfield(img, 11, 800)
    # crescent moon
    glow = glow_layer(lambda d: d.ellipse([800, 150, 1010, 360], fill=(255, 244, 214)), 24)
    img = screen(img, glow)
    d = ImageDraw.Draw(img)
    d.ellipse([820, 170, 990, 340], fill=(255, 246, 220))
    d.ellipse([860, 150, 1010, 330], fill=(38, 12, 64))  # crescent cut
    img = cliff(img, 1560)
    # traveller, large, centre, back to camera
    d = ImageDraw.Draw(img)
    draw_traveller(d, 540, 1620, 300)
    # glow at the traveller's feet
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([430, 1560, 650, 1660], fill=(120, 80, 255)), 30))
    img = title_block(img, "ASTRAL AGE", "A PILOT IN STAR MAGIC")
    return img


def shot2():
    """Chrome pyramid over a neon grid horizon at dusk."""
    img = nebula(22, (46, 8, 60), (120, 30, 40),
                 [(540, 500, 420, (255, 90, 120), 0.6),
                  (200, 900, 300, ORANGE, 0.4), (900, 900, 300, VIOLET, 0.4)])
    img = starfield(img, 22, 500, ymax=1000)
    d = ImageDraw.Draw(img)
    # sun band on the horizon
    d.ellipse([390, 980, 690, 1280], fill=(255, 190, 120))
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([360, 950, 720, 1310], fill=(255, 140, 80)), 40))
    # perspective grid floor
    for i in range(-8, 9):
        d.line([(540 + i * 60, 1330), (540 + i * 340, 1920)],
               fill=(255, 90, 160), width=2)
    for k in range(7):
        y = 1330 + int((1920 - 1330) * (k / 6) ** 1.6)
        d.line([(0, y), (W, y)], fill=(200, 60, 180), width=2)
    d.rectangle([0, 1320, W, 1332], fill=(255, 150, 200))
    # chrome pyramid: three faces
    apex = (540, 620)
    left = (300, 1330)
    right = (780, 1330)
    mid = (540, 1330)
    poly_gradient(img, [apex, left, mid], (220, 240, 255), (90, 40, 160))
    poly_gradient(img, [apex, mid, right], (255, 255, 255), (150, 60, 200))
    poly_gradient(img, [apex, right, left], (140, 120, 220), (40, 20, 90))
    d = ImageDraw.Draw(img)
    d.line([apex, left, mid, apex], fill=(255, 255, 255), width=4, joint="curve")
    d.line([apex, right], fill=(255, 255, 255), width=4)
    d.line([apex, mid], fill=(200, 180, 255), width=3)
    # floating chrome spheres
    img = chrome_sphere(img, 210, 760, 90)
    img = chrome_sphere(img, 880, 900, 65)
    return img


def shot3():
    """The sigil: a glowing rune circle opens in the sky."""
    img = nebula(33, (6, 10, 44), (30, 6, 58),
                 [(540, 800, 420, VIOLET, 0.55), (540, 300, 260, CYAN, 0.3),
                  (180, 1400, 320, MAGENTA, 0.35)])
    img = starfield(img, 33, 700)
    # big glowing sigil ring
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    sigil_ring(ImageDraw.Draw(glow), 540, 780, 380, (90, 240, 255), 8)
    img = screen(img, glow.filter(ImageFilter.GaussianBlur(18)))
    d = ImageDraw.Draw(img)
    sigil_ring(d, 540, 780, 380, (190, 250, 255), 5)
    # core of light
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([440, 680, 640, 880], fill=(220, 250, 255)), 40))
    img = cliff(img, 1620)
    d = ImageDraw.Draw(img)
    draw_traveller(d, 540, 1700, 260, arm="raised")
    # beam from the raised hand to the sigil
    d.line([(700, 1150), (560, 860)], fill=(160, 230, 255), width=6)
    img = screen(img, glow_layer(
        lambda dd: dd.line([(700, 1150), (560, 860)], fill=(80, 200, 255), width=14), 12))
    return img


def shot4():
    """Crystal cavern: a giant singing crystal, traveller small before it."""
    img = nebula(44, (8, 20, 40), (20, 40, 60),
                 [(540, 900, 500, TEAL, 0.5), (200, 400, 300, VIOLET, 0.4),
                  (900, 1500, 300, MAGENTA, 0.3)])
    img = starfield(img, 44, 350, ymax=900)
    # giant central crystal
    crystal(img, [(540, 420), (700, 900), (640, 1500), (540, 1660),
                  (440, 1500), (380, 900)], (210, 250, 255), (30, 120, 160),
            (190, 240, 255))
    # side crystals
    crystal(img, [(230, 900), (330, 1150), (300, 1560), (230, 1620),
                  (170, 1560), (140, 1150)], (190, 230, 255), (40, 90, 150),
            (150, 220, 255))
    crystal(img, [(860, 980), (950, 1200), (920, 1560), (860, 1620),
                  (800, 1560), (770, 1200)], (200, 235, 255), (60, 60, 150),
            (170, 200, 255))
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([430, 800, 650, 1300], fill=(90, 220, 230)), 60))
    img = cliff(img, 1700)
    d = ImageDraw.Draw(img)
    draw_traveller(d, 540, 1760, 150)
    return img


def shot5():
    """Through the chrome gate: the traveller walks into a portal."""
    img = nebula(55, (12, 6, 40), (50, 14, 70),
                 [(540, 900, 460, MAGENTA, 0.55), (540, 500, 280, GOLD, 0.3),
                  (150, 1500, 320, CYAN, 0.35)])
    img = starfield(img, 55, 600)
    # portal: swirling ellipse of light
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for k in range(5):
        gd.ellipse([540 - 260 + k * 18, 560 + k * 26, 540 + 260 - k * 18,
                    1560 - k * 26], outline=(255, 180 - k * 20, 220), width=10)
    img = screen(img, glow.filter(ImageFilter.GaussianBlur(14)))
    d = ImageDraw.Draw(img)
    for k in range(5):
        d.ellipse([540 - 260 + k * 18, 560 + k * 26, 540 + 260 - k * 18,
                   1560 - k * 26], outline=(255, 235, 245), width=5)
    # swirl inside the portal
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([420, 700, 660, 1400], fill=(200, 120, 255)), 70))
    # chrome gate posts
    d = ImageDraw.Draw(img)
    poly_gradient(img, [(250, 560), (300, 560), (300, 1700), (250, 1700)],
                  (230, 240, 255), (70, 40, 140))
    poly_gradient(img, [(780, 560), (830, 560), (830, 1700), (780, 1700)],
                  (230, 240, 255), (70, 40, 140))
    d.line([(250, 560), (830, 560)], fill=(255, 255, 255), width=6)
    img = chrome_sphere(img, 180, 620, 70)
    img = chrome_sphere(img, 920, 700, 55)
    img = cliff(img, 1720)
    d = ImageDraw.Draw(img)
    draw_traveller(d, 540, 1780, 210, arm="out")
    return img


def shot6():
    """Nebula drift: chrome spheres and small sigils adrift in colour."""
    img = nebula(66, (16, 6, 48), (60, 16, 80),
                 [(300, 500, 380, MAGENTA, 0.6), (820, 1100, 420, CYAN, 0.45),
                  (540, 1600, 380, VIOLET, 0.5), (700, 300, 240, GOLD, 0.3)])
    img = starfield(img, 66, 900)
    img = chrome_sphere(img, 300, 620, 150)
    img = chrome_sphere(img, 800, 1080, 110)
    img = chrome_sphere(img, 620, 1560, 80)
    img = chrome_sphere(img, 880, 320, 60)
    # small sigils drifting
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    sigil_ring(ImageDraw.Draw(glow), 210, 1250, 130, (120, 230, 255), 5)
    sigil_ring(ImageDraw.Draw(glow), 830, 700, 100, (255, 150, 220), 5)
    img = screen(img, glow.filter(ImageFilter.GaussianBlur(10)))
    d = ImageDraw.Draw(img)
    sigil_ring(d, 210, 1250, 130, (200, 245, 255), 3)
    sigil_ring(d, 830, 700, 100, (255, 220, 245), 3)
    return img


def shot7():
    """The spell: the traveller casts, runes and sparks swirl."""
    img = nebula(77, (20, 6, 50), (70, 10, 60),
                 [(540, 900, 480, VIOLET, 0.6), (540, 500, 300, MAGENTA, 0.45),
                  (300, 1500, 320, CYAN, 0.35)])
    img = starfield(img, 77, 800)
    # burst of light above the traveller
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([340, 500, 740, 900], fill=(255, 220, 160)), 60))
    # orbiting runes
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    for k in range(10):
        a = math.radians(k * 36 + 18)
        gx = 540 + math.cos(a) * 300
        gy = 700 + math.sin(a) * 190
        gd.polygon([(gx, gy - 18), (gx + 16, gy + 14), (gx - 16, gy + 14)],
                   outline=(255, 230, 150), width=4)
    img = screen(img, glow.filter(ImageFilter.GaussianBlur(8)))
    d = ImageDraw.Draw(img)
    for k in range(10):
        a = math.radians(k * 36 + 18)
        gx = 540 + math.cos(a) * 300
        gy = 700 + math.sin(a) * 190
        d.polygon([(gx, gy - 18), (gx + 16, gy + 14), (gx - 16, gy + 14)],
                  outline=(255, 240, 180), width=3)
    # sparks
    rng = np.random.default_rng(77)
    for _ in range(90):
        x = rng.uniform(200, 880)
        y = rng.uniform(500, 1300)
        r = rng.uniform(1, 3.5)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 240, 190))
    img = cliff(img, 1620)
    d = ImageDraw.Draw(img)
    draw_traveller(d, 540, 1700, 280, arm="raised")
    # light orb in the raised hand
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([690, 1060, 770, 1140], fill=(255, 240, 180)), 24))
    d = ImageDraw.Draw(img)
    d.ellipse([700, 1070, 760, 1130], fill=(255, 250, 220))
    return img


def shot8():
    """Return: the traveller home under twin moons, echoing the opening."""
    img = nebula(88, (8, 6, 40), (40, 12, 68),
                 [(300, 500, 340, MAGENTA, 0.5), (800, 700, 380, VIOLET, 0.5),
                  (540, 1400, 420, TEAL, 0.35)])
    img = starfield(img, 88, 850)
    # twin moons
    img = screen(img, glow_layer(
        lambda dd: (dd.ellipse([180, 180, 330, 330], fill=(255, 240, 200)),
                    dd.ellipse([760, 120, 950, 310], fill=(200, 235, 255))), 26))
    d = ImageDraw.Draw(img)
    d.ellipse([195, 195, 315, 315], fill=(255, 244, 214))
    d.ellipse([775, 135, 935, 295], fill=(215, 240, 255))
    d.ellipse([800, 120, 935, 290], fill=(34, 14, 66))  # crescent cut
    # distant chrome pyramid on the horizon, small
    poly_gradient(img, [(540, 1180), (440, 1420), (540, 1420)],
                  (200, 220, 255), (80, 40, 150))
    poly_gradient(img, [(540, 1180), (540, 1420), (640, 1420)],
                  (255, 255, 255), (140, 60, 190))
    img = cliff(img, 1560)
    d = ImageDraw.Draw(img)
    draw_traveller(d, 540, 1620, 300)
    img = screen(img, glow_layer(
        lambda dd: dd.ellipse([430, 1560, 650, 1660], fill=(120, 80, 255)), 30))
    return img


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]


# ---------------------------------------------------------------- audio
def midi(m):
    return 440.0 * 2.0 ** ((m - 69) / 12.0)


def synth_pad(path, seconds):
    """Detuned synth-pad score: four dreamy chords, slow envelopes,
    a soft pentatonic shimmer and a low drone. Stereo 44.1kHz WAV."""
    sr = 44100
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    # Cmaj9 - Am9 - Fmaj9 - Gadd9, one chord per quarter of the video
    chords = [[48, 52, 55, 59, 62], [45, 48, 52, 55, 59],
              [41, 45, 48, 52, 55], [43, 48, 50, 55, 57]]
    chord_len = seconds / len(chords)
    mix = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(9)
    for ci, chord in enumerate(chords):
        start = int(ci * chord_len * sr)
        end = int(min(n, (ci + 1) * chord_len * sr + 2 * sr))
        seg_t = np.arange(end - start, dtype=np.float32) / sr
        seg = np.zeros(end - start, dtype=np.float32)
        for note in chord:
            f = midi(note)
            # two detuned sines + a quiet second harmonic = warm pad
            seg += 0.16 * np.sin(2 * np.pi * f * 1.0015 * seg_t)
            seg += 0.16 * np.sin(2 * np.pi * f * 0.9985 * seg_t)
            seg += 0.05 * np.sin(2 * np.pi * f * 2.0 * seg_t)
        # slow attack / release envelope, overlapping the next chord
        env = np.ones_like(seg)
        a = int(3.0 * sr)
        env[:a] = np.linspace(0, 1, a) ** 2
        r = int(3.0 * sr)
        env[-r:] = np.linspace(1, 0, r) ** 2
        mix[start:end] += seg * env
    # low root drone
    roots = [36, 33, 29, 31]
    for ci, root in enumerate(roots):
        start = int(ci * chord_len * sr)
        end = int(min(n, (ci + 1) * chord_len * sr))
        seg_t = np.arange(end - start, dtype=np.float32) / sr
        mix[start:end] += 0.10 * np.sin(2 * np.pi * midi(root) * seg_t)
    # pentatonic shimmer: soft high plucks, random but seeded
    penta = [72, 74, 76, 79, 81, 84, 86, 88]
    for _ in range(46):
        at = rng.uniform(1.0, seconds - 4.0)
        note = int(rng.choice(penta))
        dur = rng.uniform(1.5, 3.5)
        s0 = int(at * sr)
        s1 = min(n, s0 + int(dur * sr))
        tt = np.arange(s1 - s0, dtype=np.float32) / sr
        pluck = 0.05 * np.sin(2 * np.pi * midi(note) * tt) * np.exp(-tt * 1.4)
        mix[s0:s1] += pluck
    # master fade in / out
    mix[:sr] *= np.linspace(0, 1, sr) ** 2
    mix[-3 * sr:] *= np.linspace(1, 0, 3 * sr) ** 2
    peak = np.max(np.abs(mix))
    mix = mix / peak * 0.85
    # gentle stereo widening: detuned copy delayed by a few ms per channel
    left = mix.copy()
    right = np.roll(mix, 220)  # ~5 ms
    right[:220] = 0
    stereo = np.stack([left, right], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- build
def run(cmd, cwd=None):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return r


def main():
    os.makedirs(HERE, exist_ok=True)
    print("Rendering 8 shots ...", flush=True)
    for i, fn in enumerate(SHOTS):
        img = fn()
        img.save(os.path.join(HERE, f"shot-{i}.png"))
        print(f"  shot {i}: {fn.__doc__.strip()}", flush=True)

    print("Synthesizing audio ...", flush=True)
    total = N_SHOTS * SHOT_SEC - (N_SHOTS - 1) * 0.5  # 56.5 s with xfade
    synth_pad(os.path.join(HERE, "pad.wav"), total)

    print("Building zoompan segments ...", flush=True)
    for i in range(N_SHOTS):
        run(["ffmpeg", "-v", "error", "-y", "-loop", "1",
             "-i", os.path.join(HERE, f"shot-{i}.png"),
             "-vf", f"zoompan=z='min(zoom+0.00035,1.08)':d={FPS * 7}:"
                    f"s={W}x{H}:fps={FPS}",
             "-t", str(SHOT_SEC), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             os.path.join(HERE, f"seg-{i}.mp4")])

    print("Crossfading segments + audio ...", flush=True)
    inputs = []
    for i in range(N_SHOTS):
        inputs += ["-i", os.path.join(HERE, f"seg-{i}.mp4")]
    inputs += ["-i", os.path.join(HERE, "pad.wav")]
    filt = ""
    prev = "0:v"
    for k in range(1, N_SHOTS):
        out = f"x{k}" if k < N_SHOTS - 1 else "vout"
        filt += f"[{prev}][{k}:v]xfade=transition=fade:duration=0.5:" \
                f"offset={7.0 * k:.1f}[{out}];"
        prev = out
    filt = filt.rstrip(";")
    run(["ffmpeg", "-v", "error", "-y"] + inputs +
        ["-filter_complex", filt,
         "-map", "[vout]", "-map", f"{N_SHOTS}:a",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-c:a", "aac", "-b:a", "160k", "-shortest",
         os.path.join(HERE, "video.mp4")])

    print("Making keyframes.jpg (exact RULES commands) ...", flush=True)
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0",
                        os.path.join(HERE, "video.mp4")],
                       capture_output=True, text=True, check=True).stdout.strip()
    dur = float(d)
    for i in range(8):
        tt = (i + 0.5) * dur / 8
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{tt:.3f}",
             "-i", os.path.join(HERE, "video.mp4"), "-frames:v", "1",
             "-vf", "scale=248:441:force_original_aspect_ratio=decrease,"
                    "pad=248:441:(ow-iw)/2:(oh-ih)/2:black",
             os.path.join(HERE, f"still-{i}.png")])
    run(["ffmpeg", "-v", "error", "-y", "-i",
         os.path.join(HERE, "still-%d.png"),
         "-vf", "tile=4x2:padding=4:color=black", "-frames:v", "1",
         "-q:v", "3", os.path.join(HERE, "keyframes.jpg")])

    for f in [f"shot-{i}.png" for i in range(N_SHOTS)] + \
             [f"seg-{i}.mp4" for i in range(N_SHOTS)] + ["pad.wav"]:
        os.remove(os.path.join(HERE, f))
    print(f"Done. video duration {dur:.3f}s", flush=True)
    print(os.path.join(HERE, "video.mp4"), flush=True)
    print(os.path.join(HERE, "keyframes.jpg"), flush=True)


if __name__ == "__main__":
    main()
