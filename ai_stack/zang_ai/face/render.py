"""Reference face renderer for Zang's chest TFT (the canonical algorithm).

The studio (web/face.js) and the P4 firmware (display/face_sdf.c) implement EXACTLY this signed-distance algorithm
on the parameters of config/faces.json. tools/gen_face_goldens.py renders every emotion here as the golden images the
firmware host test compares against. Change the algorithm here first, then port it, then regenerate the goldens.

Conventions: 240x240 panel, coordinates relative to the panel centre, +x right, +y DOWN, units px. Every shape has a
signed distance d (negative inside). Coverage = clamp(0.5 - d, 0, 1) gives 1-px anti-aliasing. Colour =
bg*(1-a) + ink*a, with blush under the ink.
"""
import colorsys
import json
import math

import numpy as np

from .. import paths

LIB = json.load(open(paths.config("faces.json"), encoding="utf-8"))
PARAMS = [p["name"] for p in LIB["params"]]
EMOTIONS = [e["name"] for e in LIB["emotions"]]
BASE = LIB["base"]


def resolve(emotion="neutral", overrides=None):
    """Base parameters, then the emotion's, then explicit overrides. -> dict (+ '_wink' flag)."""
    p = dict(BASE)
    e = LIB["emotions"][EMOTIONS.index(emotion)]["p"] if isinstance(emotion, str) else LIB["emotions"][emotion]["p"]
    p.update(e)
    p.update(overrides or {})
    return p


def blend(a, b, u):
    """Linear blend of two parameter sets (u: 0 = a, 1 = b). Symbol and wink switch at the midpoint; hue takes the
    shortest way round the colour wheel."""
    out = {}
    for k in set(a) | set(b):
        va, vb = a.get(k, BASE.get(k, 0)), b.get(k, BASE.get(k, 0))
        if k in ("symbol", "_wink"):
            out[k] = vb if u >= 0.5 else va
        elif k == "hue":
            dh = ((vb - va + 180) % 360) - 180
            out[k] = (va + dh * u) % 360
        else:
            out[k] = va + (vb - va) * u
    return out


def ink_rgb(p):
    r, g, b = colorsys.hsv_to_rgb((p["hue"] % 360) / 360.0, float(np.clip(p["sat"], 0, 1)), 1.0)
    return np.array([r, g, b]) * 255


# ---- signed distance primitives (vectorised over the pixel grid) --------------------------------------------
def sd_round_box(x, y, cx, cy, w, h, r):
    qx = np.abs(x - cx) - (w / 2 - r)
    qy = np.abs(y - cy) - (h / 2 - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def sd_segment(x, y, ax, ay, bx, by, r):
    px, py, ex, ey = x - ax, y - ay, bx - ax, by - ay
    t = np.clip((px * ex + py * ey) / max(ex * ex + ey * ey, 1e-9), 0, 1)
    return np.hypot(px - ex * t, py - ey * t) - r


def sd_ellipse(x, y, cx, cy, rx, ry):
    """Approximate ellipse distance (exact on the axes, good enough for 1-px AA)."""
    k = np.hypot((x - cx) / rx, (y - cy) / ry)
    return (k - 1) * min(rx, ry)


def sd_heart(x, y, cx, cy, s):
    """Inigo Quilez heart, point up = tip down; s = height px."""
    px = np.abs(x - cx) / s
    py = -(y - cy) / s + 0.5
    a = np.hypot(px - 0.25, py - 0.75) - math.sqrt(2) / 4
    m = np.maximum(px + py, 0) * 0.5
    b = np.sqrt(np.minimum(px ** 2 + (py - 1) ** 2, (px - m) ** 2 + (py - m) ** 2)) * np.sign(px - py)
    return np.where(py + px > 1, a, b) * s


def cover(d):
    return np.clip(0.5 - d, 0, 1)


# ---- the face ---------------------------------------------------------------------------------------------------
def eye_sd(x, y, p, s, open_scale=1.0):
    """Signed distance of one eye (s = -1 viewer's left, +1 viewer's right)."""
    cx = s * p["eye_dx"] + p["gaze_x"]
    cy = p["eye_y"] + p["gaze_y"]
    w = p["eye_w"]
    h = max(p["eye_h"] * p["eye_open"] * open_scale, 4.0)
    r = p["eye_round"] * min(w, h) / 2
    d = sd_round_box(x, y, cx, cy, w, h, r)
    if p["lid_top"] > 0.001:  # slanted upper lid: keep the part below the lid line
        k = math.tan(math.radians(p["lid_angle"])) * (-s)
        y_line = cy - h / 2 + p["lid_top"] * h
        d = np.maximum(d, -(y - y_line - k * (x - cx)) / math.sqrt(1 + k * k))
    if p["lid_bot"] > 0.001:  # happy squint: an arc pushes up from below, keep outside the circle
        R = w * 0.9
        c2y = cy + h / 2 + R - p["lid_bot"] * h
        d = np.maximum(d, R - np.hypot(x - cx, y - c2y))
    return d


def mouth_sd(x, y, p):
    """Closed: an arc line. Opening (speech, laughs): the line shrinks into a growing oval, so talking animates
    smoothly; a wide-open smile becomes a flat-topped 'D' (laugh)."""
    w0, my, t = p["mouth_w"], p["mouth_y"], p["mouth_thick"]
    if w0 < 1:
        return np.full_like(x, 1e9)
    op = p["mouth_open"]
    sg = p["mouth_curve"] * w0 * 0.35  # sagitta; + = middle lower = smile
    w = w0 * max(0.0, 1 - 1.6 * op)    # the line shrinks as the mouth opens
    d = _arc_sd(x, y, w, my, sg * (w / w0), t) if w >= 1 else np.full_like(x, 1e9)
    if op > 0.02:
        ry = 4 + 22 * op
        rx = w0 * (0.30 + 0.2 * op)
        cy = my + sg * 0.3
        oval = sd_ellipse(x, y, 0, cy, rx, ry)
        if p["mouth_curve"] > 0.3 and op > 0.3:  # laugh: cut the top flat
            oval = np.maximum(oval, (cy - ry * 0.25) - y)
        d = np.minimum(d, oval)
    return d


def _arc_sd(x, y, w, my, sg, t):
    ex = w / 2
    if abs(sg) < 0.5:
        return sd_segment(x, y, -ex, my, ex, my, t / 2)
    R = (ex * ex + sg * sg) / (2 * abs(sg))
    ccy = my + sg / 2 - math.copysign(R, sg)
    e_y = my - sg / 2
    on_arc = (np.abs(x) <= ex) & (np.sign(y - ccy) == math.copysign(1, sg))
    d_arc = np.abs(np.hypot(x, y - ccy) - R) - t / 2
    d_cap = np.minimum(np.hypot(x + ex, y - e_y), np.hypot(x - ex, y - e_y)) - t / 2
    return np.where(on_arc, d_arc, d_cap)


def symbol_sd(x, y, p):
    sym = int(round(p["symbol"]))
    big = np.full_like(x, 1e9)
    cyy = p["eye_y"] + p["gaze_y"]
    if sym == 3:  # zzz: two Z glyphs top right
        d = big
        for zx, zy, zs in ((62, -82, 16), (86, -102, 11)):
            d = np.minimum(d, sd_segment(x, y, zx, zy, zx + zs, zy, 2.5))
            d = np.minimum(d, sd_segment(x, y, zx + zs, zy, zx, zy + zs, 2.5))
            d = np.minimum(d, sd_segment(x, y, zx, zy + zs, zx + zs, zy + zs, 2.5))
        return d
    if sym == 4:  # tear under the viewer's left eye
        tx = -p["eye_dx"] + p["gaze_x"]
        ty = cyy + p["eye_h"] * p["eye_open"] / 2 + 16
        return np.minimum(sd_ellipse(x, y, tx, ty, 6, 7), sd_segment(x, y, tx, ty - 12, tx, ty - 4, 2.5))
    if sym == 5:  # sparkle by the viewer's right eye
        sx = p["eye_dx"] + p["gaze_x"] + p["eye_w"] / 2 + 12
        sy = cyy - p["eye_h"] / 2 - 6
        d = np.minimum(sd_segment(x, y, sx - 11, sy, sx + 11, sy, 2), sd_segment(x, y, sx, sy - 11, sx, sy + 11, 2))
        return np.minimum(d, sd_segment(x, y, sx - 5, sy - 5, sx + 5, sy + 5, 1.5))
    return big


def render(p, size=240, bg=None, blink=1.0):
    """Parameters -> uint8 RGB image (size x size). blink scales eye_open (1 = as given, ~0.05 = mid-blink).
    Dispatches on config/faces.json panel.style: "anime" (v2, default) or the original flat style."""
    if int(round(p.get("screen", 0))) > 0:
        return render_screen(p, size)
    if LIB["panel"].get("style") == "anime":
        return render_anime(p, size, blink)
    bg = np.array(bg if bg is not None else LIB["panel"]["bg"], float)
    s = size / 240.0
    ii = (np.arange(size) + 0.5) / s - 120
    x, y = np.meshgrid(ii, ii)
    ink = ink_rgb(p)
    a = np.zeros_like(x)
    sym = int(round(p["symbol"]))
    for side in (-1, 1):
        cx, cyy = side * p["eye_dx"] + p["gaze_x"], p["eye_y"] + p["gaze_y"]
        if sym == 1:
            d = sd_heart(x, y, cx, cyy, p["eye_w"] * 1.25)
        elif sym == 2:
            L = p["eye_w"] * 0.45
            d = np.minimum(sd_segment(x, y, cx - L, cyy - L, cx + L, cyy + L, 4),
                           sd_segment(x, y, cx - L, cyy + L, cx + L, cyy - L, 4))
        else:
            wink = 0.07 if (p.get("_wink", 0) >= 0.5 and side == 1) else 1.0
            d = eye_sd(x, y, p, side, blink * wink)
        a = np.maximum(a, cover(d / s if s != 1 else d))
        if p["brow"] > 0.02:
            by = cyy - p["eye_h"] / 2 + p["brow_y"]
            L = p["eye_w"] * 0.55
            dy = math.tan(math.radians(p["brow_angle"])) * L * (-side)
            bd = sd_segment(x, y, cx - L, by - dy, cx + L, by + dy, 4)
            a = np.maximum(a, p["brow"] * cover(bd))
    a = np.maximum(a, cover(mouth_sd(x, y, p)))
    a = np.maximum(a, cover(symbol_sd(x, y, p)))
    img = bg[None, None] * (1 - a[..., None]) + ink[None, None] * a[..., None]
    if p["blush"] > 0.01:
        pink = np.array(colorsys.hsv_to_rgb(340 / 360, 0.55, 1.0)) * 255
        ba = np.zeros_like(x)
        for side in (-1, 1):
            ba = np.maximum(ba, cover(sd_ellipse(x, y, side * (p["eye_dx"] + 8), p["eye_y"] + p["eye_h"] / 2 + 18, 16, 8)))
        ba *= 0.5 * p["blush"] * (1 - a)
        img = img * (1 - ba[..., None]) + pink[None, None] * ba[..., None]
    if LIB["panel"]["round"]:
        img[np.hypot(x, y) > 120] = bg
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def write_ppm(path, img):
    with open(path, "wb") as fh:
        fh.write(f"P6\n{img.shape[1]} {img.shape[0]}\n255\n".encode() + img.tobytes())


# ==================================================================================================================
# Style v2: cartoon / anime eyes on a face-coloured panel (config/faces.json panel.style = "anime").
# Same parameter model and SDF primitives as above; drawn as coloured LAYERS composited back to front:
#   face_bg -> blush -> sclera -> iris (vertical gradient + darker limbal ring) -> pupil -> glints -> lash/outline
#   -> brows -> mouth (line, or filled oval with tongue) -> symbols -> indicator ring -> status icons
# Every layer is clipped by the eye shape (lids included), so lids, squints and blinks just work.
# ==================================================================================================================
def _rgb(c):
    return np.asarray(c, float)


def _over(img, color, a):
    """Composite a solid colour with per-pixel alpha a onto img (in place)."""
    a = a[..., None]
    img *= 1 - a
    img += _rgb(color)[None, None] * a
    return img


def _hsv(h, s, v):
    r, g, b = colorsys.hsv_to_rgb((h % 360) / 360.0, float(np.clip(s, 0, 1)), float(np.clip(v, 0, 1)))
    return np.array([r, g, b]) * 255


def _anime_eye(img, x, y, p, side, open_scale, pal):
    cx = side * p["eye_dx"] + 0.35 * p["gaze_x"]
    cy = p["eye_y"] + 0.35 * p["gaze_y"]
    w, h_full = p["eye_w"], p["eye_h"]
    h = h_full * p["eye_open"] * open_scale
    lw = p["line_w"]
    if h < 10:  # closed: a single arc (^ when happy-squinting, a soft u otherwise)
        sg = -7.0 if p["lid_bot"] > 0.25 else 5.0
        d = _arc_sd(x - cx, y, w * 0.9, cy + h / 2, sg, lw * 1.3)
        return _over(img, pal["line"], cover(d))
    q = dict(p, gaze_x=0.35 * p["gaze_x"], gaze_y=0.35 * p["gaze_y"])
    E = eye_sd(x, y, q, side, open_scale)                       # eye opening with lids
    inside = cover(E)
    _over(img, pal["sclera"], inside)
    # iris: moves with the gaze inside the eye (most of the gaze), clipped by the eye
    R = p["iris"] * min(w, h_full) / 2
    ix = cx + np.clip(0.65 * p["gaze_x"], -(w / 2 - R * 0.6), w / 2 - R * 0.6)
    iy = cy + np.clip(0.65 * p["gaze_y"], -(h_full / 2 - R * 0.6), h_full / 2 - R * 0.6)
    di = np.hypot(x - ix, y - iy)
    a_iris = np.minimum(cover(di - R), inside)
    v = np.clip((y - (iy - R)) / (2 * R + 1e-6), 0, 1)        # darker top, lighter bottom
    shade = (0.42 + 0.58 * v) * np.where(di > 0.8 * R, 0.62, 1.0)  # limbal ring
    base = _hsv(p["hue"], p["sat"], 1.0)
    iris_col = base[None, None] * shade[..., None]
    img *= 1 - a_iris[..., None]
    img += iris_col * a_iris[..., None]
    if p["pupil"] > 0.01:
        _over(img, pal["pupil"], np.minimum(cover(di - p["pupil"] * R), inside))
    if p["glint"] > 0.01:
        g1 = sd_ellipse(x, y, ix - 0.36 * R, iy - 0.38 * R, 0.27 * R, 0.23 * R)
        g2 = sd_ellipse(x, y, ix + 0.32 * R, iy + 0.30 * R, 0.12 * R, 0.12 * R)
        _over(img, (255, 255, 255), p["glint"] * np.minimum(cover(np.minimum(g1, g2)), inside))
    # outline: thick upper lash line, thin lower line, two outer lash strokes
    upper = y < cy + 0.15 * h
    ring = np.abs(E) - np.where(upper, lw * (0.5 + 0.5 * p["lash"]), lw * 0.3)
    _over(img, pal["line"], cover(ring))
    if p["lash"] > 0.05:
        ox, oy = cx + side * w * 0.46, cy - h * 0.30
        d = np.minimum(sd_segment(x, y, ox, oy, ox + side * 9, oy - 7, lw * 0.45),
                       sd_segment(x, y, ox - side * 4, oy - 4, ox + side * 3, oy - 13, lw * 0.42))
        _over(img, pal["line"], p["lash"] * cover(d))
    return img


def _ring(img, x, y, p, accent):
    mode = int(round(p["ring_mode"]))
    if mode == 0:
        return img
    r = np.hypot(x, y)
    ang = (np.arctan2(y, x) / (2 * np.pi)) % 1.0
    lvl = float(np.clip(p["ring_level"], 0, 1))
    if mode == 2:   # thinking: a quarter-arc spinner
        on = ((ang - p["ring_phase"]) % 1.0) < 0.25
        a = cover(np.abs(r - 112) - 5.0) * on
    else:           # listening / speaking: full ring, thickness and brightness follow the level
        thick = 1.5 + 5.0 * lvl
        a = cover(np.abs(r - 113) - thick) * (0.35 + 0.65 * lvl)
        if mode == 3:  # speaking: 12 segments
            a *= ((ang * 12) % 1.0) < 0.7
    return _over(img, accent, a)


def _status(img, x, y, p, pal):
    if p["status"] < 0.5:
        return img
    # battery: outline + fill, at the top centre
    bx, by = 12.0, -92.0
    outline = np.abs(sd_round_box(x, y, bx, by, 38, 18, 3.5)) - 1.6
    tip = sd_round_box(x, y, bx + 21.5, by, 4, 8, 1.5)
    lvl = float(np.clip(p["battery"], 0, 1))
    fill_col = (220, 60, 60) if lvl < 0.2 else pal["line"]
    fill = sd_round_box(x, y, bx - 15 + 15 * lvl, by, max(30 * lvl, 0.01), 11, 1.5)
    _over(img, pal["line"], cover(np.minimum(outline, tip)))
    _over(img, fill_col, cover(fill))
    # Wi-Fi: up to 3 arcs left of the battery
    wx, wy = -26.0, -82.0
    rr = np.hypot(x - wx, y - wy)
    ang = np.degrees(np.arctan2(y - wy, x - wx))
    cone = (ang > -135) & (ang < -45)
    for k, rad in enumerate((5.0, 12.0, 19.0)):
        on = 1.0 if p["wifi"] >= k + 1 else 0.25
        d = (np.abs(rr - rad) - 2.0) if k else (rr - 3.2)
        _over(img, pal["line"], on * cover(d) * (cone if k else 1.0))
    return img


def render_anime(p, size=240, blink=1.0):
    pal = {k: LIB["panel"][k] for k in ("line", "sclera", "pupil", "mouth_fill", "tongue", "blush")}
    s = size / 240.0
    ii = (np.arange(size) + 0.5) / s - 120
    x, y = np.meshgrid(ii, ii)
    img = np.zeros((size, size, 3)) + _rgb(LIB["panel"]["face_bg"])[None, None]
    if p["blush"] > 0.01:
        b = np.minimum(*(sd_ellipse(x, y, side * (p["eye_dx"] + 6), p["eye_y"] + p["eye_h"] / 2 + 14, 15, 7.5)
                         for side in (-1, 1)))
        _over(img, pal["blush"], 0.55 * p["blush"] * cover(b - 2.5))
    sym = int(round(p["symbol"]))
    for side in (-1, 1):
        cx, cy = side * p["eye_dx"] + 0.35 * p["gaze_x"], p["eye_y"] + 0.35 * p["gaze_y"]
        if sym == 1:      # hearts
            _over(img, (236, 62, 98), cover(sd_heart(x, y, cx, cy, p["eye_w"] * 1.2)))
        elif sym == 2:    # X eyes
            L = p["eye_w"] * 0.42
            d = np.minimum(sd_segment(x, y, cx - L, cy - L, cx + L, cy + L, p["line_w"]),
                           sd_segment(x, y, cx - L, cy + L, cx + L, cy - L, p["line_w"]))
            _over(img, pal["line"], cover(d))
        else:
            wink = 0.07 if (p.get("_wink", 0) >= 0.5 and side == 1) else 1.0
            _anime_eye(img, x, y, p, side, blink * wink, pal)
        if p["brow"] > 0.02:
            by = cy - p["eye_h"] / 2 + p["brow_y"]
            L = p["eye_w"] * 0.5
            dy = math.tan(math.radians(p["brow_angle"])) * L * (-side)
            _over(img, pal["line"], p["brow"] * cover(sd_segment(x, y, cx - L, by - dy, cx + L, by + dy, p["line_w"] * 0.8)))
    # mouth: an arc line; when open, a filled oval with a tongue, outlined
    op = p["mouth_open"]
    if p["mouth_w"] >= 1:
        sg = p["mouth_curve"] * p["mouth_w"] * 0.35
        if op > 0.04:
            ry, rx = 4 + 20 * op, p["mouth_w"] * (0.32 + 0.18 * op)
            cyy = p["mouth_y"] + sg * 0.3
            oval = sd_ellipse(x, y, 0, cyy, rx, ry)
            if p["mouth_curve"] > 0.3 and op > 0.3:
                oval = np.maximum(oval, (cyy - ry * 0.25) - y)
            _over(img, pal["mouth_fill"], cover(oval))
            _over(img, pal["tongue"], cover(np.maximum(oval + 1.5, sd_ellipse(x, y, 0, cyy + ry * 0.75, rx * 0.65, ry * 0.55))))
            _over(img, pal["line"], cover(np.abs(oval) - p["line_w"] * 0.45))
        else:
            _over(img, pal["line"], cover(_arc_sd(x, y, p["mouth_w"], p["mouth_y"], sg, p["line_w"])))
    if sym in (3, 4, 5):
        col = {3: pal["line"], 4: (90, 170, 240), 5: (255, 200, 40)}[sym]
        _over(img, col, cover(symbol_sd(x, y, p)))
    _ring(img, x, y, p, _hsv(p["hue"], max(p["sat"], 0.6), 0.95))
    _status(img, x, y, p, pal)
    img[np.hypot(x, y) > 120] = _rgb(LIB["panel"]["bg"])
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


# ==================================================================================================================
# System screens (style v2): shown instead of the face for boot / setup / connection / power / error / clock.
# Shape-only (no font), so Python, JS and C draw them identically; the spoken system voice line carries the words.
#   params: screen (id, below), progress 0..1, ring_phase 0..1 (animation), clock_min 0..1439, battery 0..1, hue
# ==================================================================================================================
SCREENS = ["face", "boot", "setup", "connecting", "paired", "low_battery", "charging", "error", "clock", "shutdown"]
_SEG = {  # 7-segment digits: a b c d e f g
    0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg", 9: "abcdfg"}


def _digit_sd(x, y, cx, cy, n, h=44.0, t=5.0):
    """Signed distance of a 7-segment digit centred at (cx, cy), height h, stroke t."""
    w, hh = h * 0.5, h / 2
    seg = {"a": (cx - w / 2, cy - hh, cx + w / 2, cy - hh), "g": (cx - w / 2, cy, cx + w / 2, cy),
           "d": (cx - w / 2, cy + hh, cx + w / 2, cy + hh), "f": (cx - w / 2, cy - hh, cx - w / 2, cy),
           "b": (cx + w / 2, cy - hh, cx + w / 2, cy), "e": (cx - w / 2, cy, cx - w / 2, cy + hh),
           "c": (cx + w / 2, cy, cx + w / 2, cy + hh)}
    d = np.full_like(x, 1e9)
    for s in _SEG[int(n) % 10]:
        ax, ay, bx, by = seg[s]
        d = np.minimum(d, sd_segment(x, y, ax, ay, bx, by, t / 2))
    return d


def _progress_ring(img, x, y, frac, col, r=104.0, t=5.0):
    r_ = np.hypot(x, y)
    ang = ((np.arctan2(x, -y) / (2 * np.pi)) % 1.0)          # 0 at 12 o'clock, clockwise
    _over(img, (60, 66, 80), cover(np.abs(r_ - r) - t / 2) * 0.6)
    return _over(img, col, cover(np.abs(r_ - r) - t / 2) * (ang <= frac))


def render_screen(p, size=240):
    scr = int(round(p.get("screen", 0)))
    s = size / 240.0
    ii = (np.arange(size) + 0.5) / s - 120
    x, y = np.meshgrid(ii, ii)
    img = np.zeros((size, size, 3)) + _rgb(LIB["panel"]["bg"])[None, None]
    accent = _hsv(p["hue"], max(p["sat"], 0.6), 0.95)
    white, red, green = (240, 244, 250), (232, 64, 64), (70, 200, 120)
    ph = float(p.get("ring_phase", 0.0)) % 1.0
    if scr == 1:      # boot: "Z" mark + progress ring
        d = np.minimum(np.minimum(sd_segment(x, y, -30, -32, 30, -32, 6), sd_segment(x, y, 30, -32, -30, 32, 6)),
                       sd_segment(x, y, -30, 32, 30, 32, 6))
        _over(img, white, cover(d))
        _progress_ring(img, x, y, p.get("progress", 0.0), accent)
    elif scr == 2:    # setup: rotating gear
        r_ = np.hypot(x, y)
        a = np.arctan2(y, x) + 2 * np.pi * ph
        teeth = 44 + 7 * (np.cos(8 * a) > 0.3)
        _over(img, white, cover(r_ - teeth) * (1 - cover(r_ - 16)))
        _progress_ring(img, x, y, p.get("progress", 0.0), accent)
    elif scr == 3:    # connecting: Wi-Fi arcs filling one by one
        wy = 34.0
        rr = np.hypot(x, y - wy)
        ang = np.degrees(np.arctan2(y - wy, x))
        cone = (ang > -135) & (ang < -45)
        lit = int(ph * 4)
        _over(img, white, cover(rr - 7))
        for k, rad in enumerate((26.0, 46.0, 66.0)):
            _over(img, white if k < lit else (70, 76, 92), cover(np.abs(rr - rad) - 5) * cone)
    elif scr == 4:    # paired / connected: check mark in a circle
        _over(img, green, cover(np.abs(np.hypot(x, y) - 62) - 5))
        d = np.minimum(sd_segment(x, y, -30, 2, -8, 24, 6), sd_segment(x, y, -8, 24, 32, -22, 6))
        _over(img, white, cover(d))
    elif scr in (5, 6):  # low battery / charging: big battery, level, bolt when charging
        lvl = float(np.clip(p.get("battery", 0.1), 0, 1))
        _over(img, white, cover(np.abs(sd_round_box(x, y, -6, 0, 120, 60, 10)) - 3))
        _over(img, white, cover(sd_round_box(x, y, 60, 0, 10, 24, 3)))
        col = red if (scr == 5 or lvl < 0.2) else green
        _over(img, col, cover(sd_round_box(x, y, -6 - 52 + 52 * lvl, 0, max(104 * lvl, 0.01), 44, 6)))
        if scr == 6:
            bolt = np.minimum(sd_segment(x, y, 6, -26, -10, 4, 4), np.minimum(sd_segment(x, y, -10, 4, 10, 2, 4),
                                                                             sd_segment(x, y, 10, 2, -6, 28, 4)))
            _over(img, (255, 220, 60), cover(bolt))
    elif scr == 7:    # error: triangle with "!"
        edge = np.minimum(np.minimum(sd_segment(x, y, 0, -58, -64, 48, 5), sd_segment(x, y, -64, 48, 64, 48, 5)),
                          sd_segment(x, y, 64, 48, 0, -58, 5))
        _over(img, red, cover(edge))
        _over(img, white, cover(np.minimum(sd_segment(x, y, 0, -24, 0, 14, 6), sd_ellipse(x, y, 0, 32, 6, 6))))
    elif scr == 8:    # clock HH:MM (7-segment)
        m = int(p.get("clock_min", 0)) % 1440
        digits = (m // 600, (m // 60) % 10, (m % 60) // 10, m % 10)
        for k, cx in enumerate((-78, -38, 38, 78)):
            _over(img, white, cover(_digit_sd(x, y, cx, 0, digits[k])))
        blink = 1.0 if ph < 0.5 else 0.25
        _over(img, accent, blink * cover(np.minimum(sd_ellipse(x, y, 0, -12, 4, 4), sd_ellipse(x, y, 0, 12, 4, 4))))
    elif scr == 9:    # shutdown: power symbol, fading with progress
        r_ = np.hypot(x, y)
        ang = np.degrees(np.arctan2(x, -y))
        arc = cover(np.abs(r_ - 40) - 5) * (np.abs(ang) > 35)
        k = 1.0 - 0.8 * float(p.get("progress", 0.0))
        _over(img, white, k * np.maximum(arc, cover(sd_segment(x, y, 0, -54, 0, -14, 5))))
    img[np.hypot(x, y) > 120] = _rgb(LIB["panel"]["bg"])
    return np.clip(np.round(img), 0, 255).astype(np.uint8)
