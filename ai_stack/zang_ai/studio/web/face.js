// Zang chest-TFT face, JS port of zang_ai/face/render.py (the canonical SDF algorithm; firmware: display/face_sdf.c).
// Keep the three in step: change render.py first, then this file and the C port, then regenerate the goldens.
// Coordinates: panel centre origin, +x right, +y down, px of a 240x240 panel.
//
// Style v2 ("anime", faces.json panel.style) is ported EXACTLY: same maths, same layer order (face_bg -> blush -> per eye:
// sclera, iris, pupil, glints, outline, lashes, brow -> mouth -> symbols -> ring -> status), same rounding. The old flat
// style stays as the fallback when panel.style is not "anime". tools/check_face_parity.py compares this file against the
// Python renderer pixel by pixel.
//
// Culling: every shape has a bounding box outside which its coverage is provably exactly 0 (box = the shape's reach plus
// its stroke half-width plus the 0.5 px of anti-aliasing plus 1 px slack), so skipping the distance function there does
// not change a single pixel. cull=false disables it (the parity check renders both ways).

let PANEL = {
  w: 240, h: 240, round: true, bg: [4, 6, 10], style: "flat", face_bg: [248, 236, 226], line: [46, 34, 52], sclera: [252, 252, 255],
  pupil: [18, 14, 30], mouth_fill: [150, 42, 58], tongue: [236, 118, 130], blush: [255, 150, 165],
};

export class FaceLib {
  constructor(lib) {
    this.lib = lib;
    this.names = lib.emotions.map((e) => e.name);
    this.params = lib.params.map((p) => p.name);
    this.panel = { ...PANEL, ...(lib.panel || {}) };
    PANEL = this.panel;
  }
  resolve(emotion = "neutral", over = {}) {
    const e = typeof emotion === "number" ? this.lib.emotions[emotion] : this.lib.emotions[this.names.indexOf(emotion)];
    return { ...this.lib.base, ...(e ? e.p : {}), ...over };
  }
  // neutral -> emotion by intensity (0..1), exactly like the firmware's FACE_SET intensity
  withIntensity(emotion, intensity) { return blend(this.resolve("neutral"), this.resolve(emotion), intensity); }
}

export function blend(a, b, u) {
  const out = {};
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const va = a[k] ?? b[k], vb = b[k] ?? a[k];
    if (k === "symbol" || k === "_wink") out[k] = u >= 0.5 ? vb : va;
    else if (k === "hue") { const dh = ((vb - va + 540) % 360) - 180; out[k] = (va + dh * u + 360) % 360; }
    else out[k] = va + (vb - va) * u;
  }
  return out;
}

// ---- helpers --------------------------------------------------------------------------------------------------------
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));          // = np.clip (upper bound wins when a > b)
const cover = (d) => clamp(0.5 - d, 0, 1);
const hyp = (a, b) => Math.sqrt(a * a + b * b);
const mod1 = (v) => v - Math.floor(v);                           // Python float % 1.0
const pyRound = (v) => { const f = Math.floor(v), d = v - f; return d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1); };  // round half to even
function hsv(h, s, v) {
  h = ((h % 360) + 360) % 360; s = clamp(s, 0, 1); v = clamp(v, 0, 1);
  const f = (n) => { const k = (n + h / 60) % 6; return v - v * s * Math.max(0, Math.min(k, 4 - k, 1)); };
  return [f(5) * 255, f(3) * 255, f(1) * 255];
}
function sdRoundBox(x, y, cx, cy, w, h, r) {
  const qx = Math.abs(x - cx) - (w / 2 - r), qy = Math.abs(y - cy) - (h / 2 - r);
  return hyp(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
}
function sdSeg(x, y, ax, ay, bx, by, r) {
  const px = x - ax, py = y - ay, ex = bx - ax, ey = by - ay;
  const t = clamp((px * ex + py * ey) / Math.max(ex * ex + ey * ey, 1e-9), 0, 1);
  return hyp(px - ex * t, py - ey * t) - r;
}
function sdEllipse(x, y, cx, cy, rx, ry) { return (hyp((x - cx) / rx, (y - cy) / ry) - 1) * Math.min(rx, ry); }
function sdHeart(x, y, cx, cy, s) {
  const px = Math.abs(x - cx) / s, py = -(y - cy) / s + 0.5;
  if (py + px > 1) return (hyp(px - 0.25, py - 0.75) - Math.SQRT2 / 4) * s;
  const m = Math.max(px + py, 0) * 0.5;
  return Math.sqrt(Math.min(px * px + (py - 1) ** 2, (px - m) ** 2 + (py - m) ** 2)) * Math.sign(px - py) * s;
}
function eyeSd(x, y, p, s, openScale) {   // flat style eye
  const cx = s * p.eye_dx + p.gaze_x, cy = p.eye_y + p.gaze_y, w = p.eye_w;
  const h = Math.max(p.eye_h * p.eye_open * openScale, 4);
  const r = p.eye_round * Math.min(w, h) / 2;
  let d = sdRoundBox(x, y, cx, cy, w, h, r);
  if (p.lid_top > 0.001) {
    const k = Math.tan(p.lid_angle * Math.PI / 180) * (-s), yl = cy - h / 2 + p.lid_top * h;
    d = Math.max(d, -(y - yl - k * (x - cx)) / Math.sqrt(1 + k * k));
  }
  if (p.lid_bot > 0.001) {
    const R = w * 0.9, c2y = cy + h / 2 + R - p.lid_bot * h;
    d = Math.max(d, R - hyp(x - cx, y - c2y));
  }
  return d;
}
function arcSd(x, y, w, my, sg, t) {
  const ex = w / 2;
  if (Math.abs(sg) < 0.5) return sdSeg(x, y, -ex, my, ex, my, t / 2);
  const R = (ex * ex + sg * sg) / (2 * Math.abs(sg)), ccy = my + sg / 2 - Math.sign(sg) * R, ey = my - sg / 2;
  if (Math.abs(x) <= ex && Math.sign(y - ccy) === Math.sign(sg)) return Math.abs(hyp(x, y - ccy) - R) - t / 2;
  return Math.min(hyp(x + ex, y - ey), hyp(x - ex, y - ey)) - t / 2;
}
// Bounding box of cover(arcSd(...)) > 0 (distance < t/2 + 0.5): the arc branch only exists for |x| <= w/2, there the
// distance to the circle is < m, i.e. radius R-m..R+m from the circle centre; the caps are discs around the end points.
function arcBox(w, my, sg, t) {
  const ex = w / 2, m = t / 2 + 1.5;
  if (Math.abs(sg) < 0.5) return [-ex - m, ex + m, my - m, my + m];
  const R = (ex * ex + sg * sg) / (2 * Math.abs(sg)), s = Math.sign(sg), ccy = my + sg / 2 - s * R, ey = my - sg / 2;
  const lo = Math.max(R - m, 0), u0 = Math.sqrt(Math.max(lo * lo - ex * ex, 0)), u1 = R + m;
  const ya = ccy + s * u0, yb = ccy + s * u1;
  return [-ex - m, ex + m, Math.min(ya, yb, ey - m), Math.max(ya, yb, ey + m)];
}
const inBox = (b, x, y) => b === null || (x >= b[0] && x <= b[1] && y >= b[2] && y <= b[3]);
const boxOf = (cull, b) => (cull ? b : null);

// ---- flat style (v1 fallback) ------------------------------------------------------------------------------------------
function mouthSd(x, y, p) {
  const w0 = p.mouth_w, my = p.mouth_y, t = p.mouth_thick, op = p.mouth_open;
  if (w0 < 1) return 1e9;
  const sg = p.mouth_curve * w0 * 0.35, w = w0 * Math.max(0, 1 - 1.6 * op);
  let d = w >= 1 ? arcSd(x, y, w, my, sg * (w / w0), t) : 1e9;
  if (op > 0.02) {
    const ry = 4 + 22 * op, rx = w0 * (0.3 + 0.2 * op), cy = my + sg * 0.3;
    let oval = sdEllipse(x, y, 0, cy, rx, ry);
    if (p.mouth_curve > 0.3 && op > 0.3) oval = Math.max(oval, (cy - ry * 0.25) - y);
    d = Math.min(d, oval);
  }
  return d;
}
function symbolSd(x, y, p) {
  const sym = pyRound(p.symbol), cyy = p.eye_y + p.gaze_y;
  if (sym === 3) {
    let d = 1e9;
    for (const [zx, zy, zs] of [[62, -82, 16], [86, -102, 11]]) {
      d = Math.min(d, sdSeg(x, y, zx, zy, zx + zs, zy, 2.5), sdSeg(x, y, zx + zs, zy, zx, zy + zs, 2.5), sdSeg(x, y, zx, zy + zs, zx + zs, zy + zs, 2.5));
    }
    return d;
  }
  if (sym === 4) {
    const tx = -p.eye_dx + p.gaze_x, ty = cyy + p.eye_h * p.eye_open / 2 + 16;
    return Math.min(sdEllipse(x, y, tx, ty, 6, 7), sdSeg(x, y, tx, ty - 12, tx, ty - 4, 2.5));
  }
  if (sym === 5) {
    const sx = p.eye_dx + p.gaze_x + p.eye_w / 2 + 12, sy = cyy - p.eye_h / 2 - 6;
    return Math.min(sdSeg(x, y, sx - 11, sy, sx + 11, sy, 2), sdSeg(x, y, sx, sy - 11, sx, sy + 11, 2), sdSeg(x, y, sx - 5, sy - 5, sx + 5, sy + 5, 1.5));
  }
  return 1e9;
}
// symbol box (zzz / tear / sparkle), the same in both styles (symbol_sd is shared)
function symbolBox(p, sym) {
  if (sym === 3) return [56, 110, -110, -58];
  if (sym === 4) { const tx = -p.eye_dx + p.gaze_x, ty = p.eye_y + p.gaze_y + p.eye_h * p.eye_open / 2 + 16; return [tx - 12, tx + 12, ty - 18, ty + 12]; }
  if (sym === 5) { const sx = p.eye_dx + p.gaze_x + p.eye_w / 2 + 12, sy = p.eye_y + p.gaze_y - p.eye_h / 2 - 6; return [sx - 16, sx + 16, sy - 16, sy + 16]; }
  return [1, 0, 1, 0];   // empty
}

function shapeBoxes(p, eyes, sym) {
  const B = { eyes: [], brows: [], mouth: null, symbol: null, blush: null };
  const w = p.eye_w, h = Math.max(p.eye_h, 4), m = 3;
  for (const e of eyes) {
    const rx = sym === 1 ? w * 0.9 : sym === 2 ? w * 0.45 + 6 : w / 2 + m;
    const ry = sym === 1 ? w * 0.9 : sym === 2 ? w * 0.45 + 6 : h / 2 + m;
    B.eyes.push([e.cx - rx, e.cx + rx, e.cy - ry, e.cy + ry]);
    if (p.brow > 0.02) {
      const L = w * 0.55, by = e.cy - p.eye_h / 2 + p.brow_y, dy = Math.abs(Math.tan(p.brow_angle * Math.PI / 180) * L);
      B.brows.push([e.cx - L - 6, e.cx + L + 6, by - dy - 6, by + dy + 6]);
    }
  }
  if (p.mouth_w >= 1) {
    const sg = Math.abs(p.mouth_curve * p.mouth_w * 0.35), rx = p.mouth_w * 0.55 + p.mouth_thick + 4, my = p.mouth_y;
    B.mouth = [-rx, rx, my - sg - 34, my + sg + 34];
  }
  if (sym >= 3 && sym <= 5) B.symbol = symbolBox(p, sym);
  if (p.blush > 0.01) { const bx = p.eye_dx + 8, by = p.eye_y + p.eye_h / 2 + 18; B.blush = [-bx - 20, bx + 20, by - 12, by + 12]; }
  return B;
}

function renderFlatRGBA(p, size, blink, cull, panel) {
  const D = new Uint8ClampedArray(size * size * 4), s = size / 240, bg = panel.bg;
  const ink = hsv(p.hue, p.sat, 1), pink = hsv(340, 0.55, 1);
  const sym = pyRound(p.symbol);
  const eyes = [-1, 1].map((side) => ({ side, cx: side * p.eye_dx + p.gaze_x, cy: p.eye_y + p.gaze_y,
    wink: (p._wink ?? 0) >= 0.5 && side === 1 ? 0.07 : 1 }));
  const B = cull ? shapeBoxes(p, eyes, sym) : null;
  for (let j = 0; j < size; j++) {
    const y = (j + 0.5) / s - 120;
    for (let i = 0; i < size; i++) {
      const x = (i + 0.5) / s - 120, o = 4 * (j * size + i);
      if (x * x + y * y > 14400) { D[o] = bg[0]; D[o + 1] = bg[1]; D[o + 2] = bg[2]; D[o + 3] = 255; continue; }
      let a = 0;
      for (let k = 0; k < 2; k++) {
        const e = eyes[k];
        if (!B || inBox(B.eyes[k], x, y)) {
          let d;
          if (sym === 1) d = sdHeart(x, y, e.cx, e.cy, p.eye_w * 1.25);
          else if (sym === 2) { const L = p.eye_w * 0.45; d = Math.min(sdSeg(x, y, e.cx - L, e.cy - L, e.cx + L, e.cy + L, 4), sdSeg(x, y, e.cx - L, e.cy + L, e.cx + L, e.cy - L, 4)); }
          else d = eyeSd(x, y, p, e.side, blink * e.wink);
          a = Math.max(a, cover(d));
        }
        if (p.brow > 0.02 && (!B || inBox(B.brows[k], x, y))) {
          const by = e.cy - p.eye_h / 2 + p.brow_y, L = p.eye_w * 0.55, dy = Math.tan(p.brow_angle * Math.PI / 180) * L * (-e.side);
          a = Math.max(a, p.brow * cover(sdSeg(x, y, e.cx - L, by - dy, e.cx + L, by + dy, 4)));
        }
      }
      if (!B || inBox(B.mouth, x, y)) a = Math.max(a, cover(mouthSd(x, y, p)));
      if (!B || inBox(B.symbol, x, y)) a = Math.max(a, cover(symbolSd(x, y, p)));
      let r = bg[0] * (1 - a) + ink[0] * a, g = bg[1] * (1 - a) + ink[1] * a, b = bg[2] * (1 - a) + ink[2] * a;
      if (p.blush > 0.01 && (!B || inBox(B.blush, x, y))) {
        let ba = 0;
        for (const side of [-1, 1]) ba = Math.max(ba, cover(sdEllipse(x, y, side * (p.eye_dx + 8), p.eye_y + p.eye_h / 2 + 18, 16, 8)));
        ba *= 0.5 * p.blush * (1 - a);
        r = r * (1 - ba) + pink[0] * ba; g = g * (1 - ba) + pink[1] * ba; b = b * (1 - ba) + pink[2] * ba;
      }
      D[o] = r; D[o + 1] = g; D[o + 2] = b; D[o + 3] = 255;
    }
  }
  return D;
}

// ---- style v2 (anime): faces ---------------------------------------------------------------------------------------------
const WHITE = [255, 255, 255], HEART = [236, 62, 98], LOW_BATT = [220, 60, 60];
const SYMBOL_COL = { 4: [90, 170, 240], 5: [255, 200, 40] };

// Per-eye constants (everything that does not depend on the pixel), mirrors _anime_eye.
function makeEye(p, side, blink, wink, sym, lw, cull) {
  const cx = side * p.eye_dx + 0.35 * p.gaze_x, cy = p.eye_y + 0.35 * p.gaze_y;
  const w = p.eye_w, hFull = p.eye_h, os = blink * wink, h = hFull * p.eye_open * os;
  const e = { side, cx, cy, kind: "open", box: null, browBox: null, lash: false, lashBox: null };
  if (sym === 1) {
    e.kind = "heart"; e.s = w * 1.2;
    e.box = boxOf(cull, [cx - 0.72 * e.s - 2, cx + 0.72 * e.s + 2, cy - 0.72 * e.s - 2, cy + 0.72 * e.s + 2]);
  } else if (sym === 2) {
    e.kind = "x"; e.L = w * 0.42;
    const r = e.L + lw + 1.5;
    e.box = boxOf(cull, [cx - r, cx + r, cy - r, cy + r]);
  } else if (h < 10) {      // closed: one arc centred on the eye
    e.kind = "closed"; e.sg = p.lid_bot > 0.25 ? -7.0 : 5.0; e.aw = w * 0.9; e.ay = cy + h / 2; e.at = lw * 1.3;
    { const b = arcBox(e.aw, e.ay, e.sg, e.at); e.box = boxOf(cull, [b[0] + cx, b[1] + cx, b[2], b[3]]); }
  } else {
    e.h = h; e.w = w;
    e.rr = p.eye_round * Math.min(w, Math.max(h, 4)) / 2;       // eye_sd: r from min(w, max(h, 4)); h >= 10 here
    e.hw = w / 2 - e.rr; e.hh = Math.max(h, 4) / 2 - e.rr; e.eh = Math.max(h, 4);
    e.lidTop = p.lid_top > 0.001;
    if (e.lidTop) { e.k = Math.tan(p.lid_angle * Math.PI / 180) * (-side); e.yl = cy - e.eh / 2 + p.lid_top * e.eh; e.kn = Math.sqrt(1 + e.k * e.k); }
    e.lidBot = p.lid_bot > 0.001;
    if (e.lidBot) { e.RB = w * 0.9; e.c2y = cy + e.eh / 2 + e.RB - p.lid_bot * e.eh; }
    e.R = p.iris * Math.min(w, hFull) / 2;
    const rx = w / 2 - e.R * 0.6, ry = hFull / 2 - e.R * 0.6;
    e.ix = cx + clamp(0.65 * p.gaze_x, -rx, rx); e.iy = cy + clamp(0.65 * p.gaze_y, -ry, ry);
    e.upperY = cy + 0.15 * h;
    e.tU = lw * (0.5 + 0.5 * p.lash); e.tL = lw * 0.3;
    const m = Math.max(e.tU, e.tL) + 1.5;
    e.box = boxOf(cull, [cx - w / 2 - m, cx + w / 2 + m, cy - e.eh / 2 - m, cy + e.eh / 2 + m]);
    if (p.lash > 0.05) {
      e.lash = true;
      e.ox = cx + side * w * 0.46; e.oy = cy - h * 0.30;
      const xs = [e.ox, e.ox + side * 9, e.ox - side * 4, e.ox + side * 3], mm = lw * 0.45 + 1.5;
      e.lashBox = boxOf(cull, [Math.min(...xs) - mm, Math.max(...xs) + mm, e.oy - 13 - mm, e.oy + mm]);
    }
  }
  if (p.brow > 0.02) {
    const L = p.eye_w * 0.5, by = cy - p.eye_h / 2 + p.brow_y, dy = Math.tan(p.brow_angle * Math.PI / 180) * L * (-side), rad = lw * 0.8;
    e.brow = { L, by, dy, rad };
    e.browBox = boxOf(cull, [cx - L - rad - 1.5, cx + L + rad + 1.5, by - Math.abs(dy) - rad - 1.5, by + Math.abs(dy) + rad + 1.5]);
  }
  return e;
}

export function renderAnimeRGBA(p, size = 240, blink = 1, cull = true, panel = PANEL) {
  const D = new Uint8ClampedArray(size * size * 4), s = size / 240, bg = panel.bg, face = panel.face_bg;
  const line = panel.line, sclera = panel.sclera, pupil = panel.pupil;
  const lw = p.line_w, sym = pyRound(p.symbol);
  const eyes = [-1, 1].map((side) => makeEye(p, side, blink, (p._wink ?? 0) >= 0.5 && side === 1 ? 0.07 : 1, sym, lw, cull));
  const irisBase = hsv(p.hue, p.sat, 1), accent = hsv(p.hue, Math.max(p.sat, 0.6), 0.95);
  // blush
  const blushOn = p.blush > 0.01, bcy = p.eye_y + p.eye_h / 2 + 14;
  const blushBox = blushOn ? boxOf(cull, [-(p.eye_dx + 6) - 22, p.eye_dx + 6 + 22, bcy - 11.5, bcy + 11.5]) : null;
  // mouth
  const mw = p.mouth_w, mop = p.mouth_open, mouthOn = mw >= 1;
  let mouth = null;
  if (mouthOn) {
    const sg = p.mouth_curve * mw * 0.35;
    if (mop > 0.04) {
      const ry = 4 + 20 * mop, rx = mw * (0.32 + 0.18 * mop), cyy = p.mouth_y + sg * 0.3, mn = Math.min(rx, ry);
      const m = lw * 0.45 + 0.5 + 1, f = 1 + m / mn;
      mouth = { open: true, ry, rx, cyy, flat: p.mouth_curve > 0.3 && mop > 0.3,
        box: boxOf(cull, [-rx * f, rx * f, cyy - ry * f, cyy + ry * f]) };
    } else {
      mouth = { open: false, sg, box: boxOf(cull, arcBox(mw, p.mouth_y, sg, lw)) };
    }
  }
  const symOn = sym >= 3 && sym <= 5, symCol = sym === 3 ? line : SYMBOL_COL[sym];
  const symB = symOn ? boxOf(cull, symbolBox(p, sym)) : null;
  // ring / status
  const ringMode = pyRound(p.ring_mode), lvl = clamp(p.ring_level, 0, 1), ringPhase = p.ring_phase;
  const statusOn = p.status >= 0.5, battLvl = clamp(p.battery, 0, 1), battFill = battLvl < 0.2 ? LOW_BATT : line;
  const statusBox = statusOn ? boxOf(cull, [-52, 40, -108, -76]) : null;
  const TWO_PI = 2 * Math.PI;

  let R = 0, G = 0, B = 0;
  const over = (c, a) => { R = R * (1 - a) + c[0] * a; G = G * (1 - a) + c[1] * a; B = B * (1 - a) + c[2] * a; };

  for (let j = 0; j < size; j++) {
    const y = (j + 0.5) / s - 120;
    for (let i = 0; i < size; i++) {
      const x = (i + 0.5) / s - 120, o = 4 * (j * size + i);
      if (x * x + y * y > 14400) { D[o] = bg[0]; D[o + 1] = bg[1]; D[o + 2] = bg[2]; D[o + 3] = 255; continue; }
      R = face[0]; G = face[1]; B = face[2];
      if (blushOn && inBox(blushBox, x, y)) {
        const b = Math.min(sdEllipse(x, y, -(p.eye_dx + 6), bcy, 15, 7.5), sdEllipse(x, y, p.eye_dx + 6, bcy, 15, 7.5));
        over(panel.blush, 0.55 * p.blush * cover(b - 2.5));
      }
      for (let k = 0; k < 2; k++) {
        const e = eyes[k];
        if (inBox(e.box, x, y)) {
          if (e.kind === "open") {
            const qx = Math.abs(x - e.cx) - e.hw, qy = Math.abs(y - e.cy) - e.hh;
            let E = hyp(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - e.rr;
            if (e.lidTop) E = Math.max(E, -(y - e.yl - e.k * (x - e.cx)) / e.kn);
            if (e.lidBot) E = Math.max(E, e.RB - hyp(x - e.cx, y - e.c2y));
            const inside = cover(E);
            over(sclera, inside);
            if (inside > 0) {
              const Ri = e.R, di = hyp(x - e.ix, y - e.iy);
              const aI = Math.min(cover(di - Ri), inside);
              if (aI > 0) {
                const v = clamp((y - (e.iy - Ri)) / (2 * Ri + 1e-6), 0, 1);
                const shade = (0.42 + 0.58 * v) * (di > 0.8 * Ri ? 0.62 : 1.0);
                R = R * (1 - aI) + irisBase[0] * shade * aI; G = G * (1 - aI) + irisBase[1] * shade * aI; B = B * (1 - aI) + irisBase[2] * shade * aI;
              }
              if (p.pupil > 0.01) over(pupil, Math.min(cover(di - p.pupil * Ri), inside));
              if (p.glint > 0.01) {
                const g1 = sdEllipse(x, y, e.ix - 0.36 * Ri, e.iy - 0.38 * Ri, 0.27 * Ri, 0.23 * Ri);
                const g2 = sdEllipse(x, y, e.ix + 0.32 * Ri, e.iy + 0.30 * Ri, 0.12 * Ri, 0.12 * Ri);
                over(WHITE, p.glint * Math.min(cover(Math.min(g1, g2)), inside));
              }
            }
            over(line, cover(Math.abs(E) - (y < e.upperY ? e.tU : e.tL)));
          } else if (e.kind === "closed") {
            over(line, cover(arcSd(x - e.cx, y, e.aw, e.ay, e.sg, e.at)));
          } else if (e.kind === "heart") {
            over(HEART, cover(sdHeart(x, y, e.cx, e.cy, e.s)));
          } else {
            const L = e.L;
            over(line, cover(Math.min(sdSeg(x, y, e.cx - L, e.cy - L, e.cx + L, e.cy + L, lw), sdSeg(x, y, e.cx - L, e.cy + L, e.cx + L, e.cy - L, lw))));
          }
        }
        if (e.lash && inBox(e.lashBox, x, y)) {
          const sd = e.side;
          const d = Math.min(sdSeg(x, y, e.ox, e.oy, e.ox + sd * 9, e.oy - 7, lw * 0.45), sdSeg(x, y, e.ox - sd * 4, e.oy - 4, e.ox + sd * 3, e.oy - 13, lw * 0.42));
          over(line, p.lash * cover(d));
        }
        if (e.brow && inBox(e.browBox, x, y)) {
          const br = e.brow;
          over(line, p.brow * cover(sdSeg(x, y, e.cx - br.L, br.by - br.dy, e.cx + br.L, br.by + br.dy, br.rad)));
        }
      }
      if (mouth && inBox(mouth.box, x, y)) {
        if (mouth.open) {
          let oval = sdEllipse(x, y, 0, mouth.cyy, mouth.rx, mouth.ry);
          if (mouth.flat) oval = Math.max(oval, (mouth.cyy - mouth.ry * 0.25) - y);
          over(panel.mouth_fill, cover(oval));
          over(panel.tongue, cover(Math.max(oval + 1.5, sdEllipse(x, y, 0, mouth.cyy + mouth.ry * 0.75, mouth.rx * 0.65, mouth.ry * 0.55))));
          over(line, cover(Math.abs(oval) - lw * 0.45));
        } else {
          over(line, cover(arcSd(x, y, mw, p.mouth_y, mouth.sg, lw)));
        }
      }
      if (symOn && inBox(symB, x, y)) over(symCol, cover(symbolSd(x, y, p)));
      if (ringMode !== 0) {
        const r2 = x * x + y * y;
        if (!cull || r2 >= 105 * 105) {
          const r = Math.sqrt(r2), ang = mod1(Math.atan2(y, x) / TWO_PI);
          let a;
          if (ringMode === 2) {
            a = cover(Math.abs(r - 112) - 5.0) * (mod1(ang - ringPhase) < 0.25 ? 1 : 0);
          } else {
            a = cover(Math.abs(r - 113) - (1.5 + 5.0 * lvl)) * (0.35 + 0.65 * lvl);
            if (ringMode === 3) a *= mod1(ang * 12) < 0.7 ? 1 : 0;
          }
          over(accent, a);
        }
      }
      if (statusOn && inBox(statusBox, x, y)) {
        const bx = 12.0, by = -92.0;
        const outline = Math.abs(sdRoundBox(x, y, bx, by, 38, 18, 3.5)) - 1.6;
        const tip = sdRoundBox(x, y, bx + 21.5, by, 4, 8, 1.5);
        const fill = sdRoundBox(x, y, bx - 15 + 15 * battLvl, by, Math.max(30 * battLvl, 0.01), 11, 1.5);
        over(line, cover(Math.min(outline, tip)));
        over(battFill, cover(fill));
        const wx = -26.0, wy = -82.0, rr = hyp(x - wx, y - wy), ang = Math.atan2(y - wy, x - wx) * 180 / Math.PI;
        const cone = ang > -135 && ang < -45;
        for (let k = 0; k < 3; k++) {
          const rad = k === 0 ? 5.0 : k === 1 ? 12.0 : 19.0, on = p.wifi >= k + 1 ? 1.0 : 0.25;
          const d = k ? Math.abs(rr - rad) - 2.0 : rr - 3.2;
          over(line, on * cover(d) * (k ? (cone ? 1 : 0) : 1.0));
        }
      }
      D[o] = R; D[o + 1] = G; D[o + 2] = B; D[o + 3] = 255;
    }
  }
  return D;
}

// ---- system screens (render_screen) -------------------------------------------------------------------------------------------
const SEG = { 0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg", 9: "abcdfg" };
function digitSd(x, y, cx, cy, n, h = 44.0, t = 5.0) {
  const w = h * 0.5, hh = h / 2, w2 = w / 2;
  const seg = { a: [cx - w2, cy - hh, cx + w2, cy - hh], g: [cx - w2, cy, cx + w2, cy], d: [cx - w2, cy + hh, cx + w2, cy + hh],
    f: [cx - w2, cy - hh, cx - w2, cy], b: [cx + w2, cy - hh, cx + w2, cy], e: [cx - w2, cy, cx - w2, cy + hh], c: [cx + w2, cy, cx + w2, cy + hh] };
  let d = 1e9;
  for (const sname of SEG[((n % 10) + 10) % 10]) { const [ax, ay, bx, by] = seg[sname]; d = Math.min(d, sdSeg(x, y, ax, ay, bx, by, t / 2)); }
  return d;
}
const SCREEN_COL = { white: [240, 244, 250], red: [232, 64, 64], green: [70, 200, 120], dim: [70, 76, 92], track: [60, 66, 80], yellow: [255, 220, 60] };

export function renderScreenRGBA(p, size = 240, cull = true, panel = PANEL) {
  const D = new Uint8ClampedArray(size * size * 4), s = size / 240, bg = panel.bg;
  const scr = pyRound(p.screen ?? 0), accent = hsv(p.hue, Math.max(p.sat, 0.6), 0.95);
  const { white, red, green, dim, track, yellow } = SCREEN_COL;
  const ph = mod1(p.ring_phase ?? 0.0), progress = p.progress ?? 0.0, TWO_PI = 2 * Math.PI;
  const lvl = clamp(p.battery ?? 0.1, 0, 1);
  const mclock = (() => { const m = Math.trunc(p.clock_min ?? 0) % 1440; return m < 0 ? m + 1440 : m; })();
  const digits = [Math.floor(mclock / 600), Math.floor(mclock / 60) % 10, Math.floor((mclock % 60) / 10), mclock % 10];
  const lit = Math.trunc(ph * 4);
  let R = 0, G = 0, B = 0;
  const over = (c, a) => { R = R * (1 - a) + c[0] * a; G = G * (1 - a) + c[1] * a; B = B * (1 - a) + c[2] * a; };
  const progressRing = (x, y, frac, col, r0 = 104.0, t = 5.0) => {
    const r = Math.sqrt(x * x + y * y);
    const c = cover(Math.abs(r - r0) - t / 2);
    if (c === 0 && cull) return;      // coverage 0: neither the track nor the fill changes anything
    const ang = mod1(Math.atan2(x, -y) / TWO_PI);
    over(track, c * 0.6);
    over(col, c * (ang <= frac ? 1 : 0));
  };
  const digitX = [-78, -38, 38, 78];
  for (let j = 0; j < size; j++) {
    const y = (j + 0.5) / s - 120;
    for (let i = 0; i < size; i++) {
      const x = (i + 0.5) / s - 120, o = 4 * (j * size + i);
      if (x * x + y * y > 14400) { D[o] = bg[0]; D[o + 1] = bg[1]; D[o + 2] = bg[2]; D[o + 3] = 255; continue; }
      R = bg[0]; G = bg[1]; B = bg[2];
      if (scr === 1) {
        const d = Math.min(Math.min(sdSeg(x, y, -30, -32, 30, -32, 6), sdSeg(x, y, 30, -32, -30, 32, 6)), sdSeg(x, y, -30, 32, 30, 32, 6));
        over(white, cover(d));
        progressRing(x, y, progress, accent);
      } else if (scr === 2) {
        const r = Math.sqrt(x * x + y * y), a = Math.atan2(y, x) + TWO_PI * ph;
        const teeth = 44 + 7 * (Math.cos(8 * a) > 0.3 ? 1 : 0);
        over(white, cover(r - teeth) * (1 - cover(r - 16)));
        progressRing(x, y, progress, accent);
      } else if (scr === 3) {
        const wy = 34.0, rr = hyp(x, y - wy), ang = Math.atan2(y - wy, x) * 180 / Math.PI, cone = ang > -135 && ang < -45;
        over(white, cover(rr - 7));
        for (let k = 0; k < 3; k++) over(k < lit ? white : dim, cover(Math.abs(rr - (26.0 + 20 * k)) - 5) * (cone ? 1 : 0));
      } else if (scr === 4) {
        over(green, cover(Math.abs(hyp(x, y) - 62) - 5));
        over(white, cover(Math.min(sdSeg(x, y, -30, 2, -8, 24, 6), sdSeg(x, y, -8, 24, 32, -22, 6))));
      } else if (scr === 5 || scr === 6) {
        over(white, cover(Math.abs(sdRoundBox(x, y, -6, 0, 120, 60, 10)) - 3));
        over(white, cover(sdRoundBox(x, y, 60, 0, 10, 24, 3)));
        over(scr === 5 || lvl < 0.2 ? red : green, cover(sdRoundBox(x, y, -6 - 52 + 52 * lvl, 0, Math.max(104 * lvl, 0.01), 44, 6)));
        if (scr === 6) {
          const bolt = Math.min(sdSeg(x, y, 6, -26, -10, 4, 4), Math.min(sdSeg(x, y, -10, 4, 10, 2, 4), sdSeg(x, y, 10, 2, -6, 28, 4)));
          over(yellow, cover(bolt));
        }
      } else if (scr === 7) {
        const edge = Math.min(Math.min(sdSeg(x, y, 0, -58, -64, 48, 5), sdSeg(x, y, -64, 48, 64, 48, 5)), sdSeg(x, y, 64, 48, 0, -58, 5));
        over(red, cover(edge));
        over(white, cover(Math.min(sdSeg(x, y, 0, -24, 0, 14, 6), sdEllipse(x, y, 0, 32, 6, 6))));
      } else if (scr === 8) {
        for (let k = 0; k < 4; k++) {
          const cx = digitX[k];
          if (cull && (Math.abs(x - cx) > 16.5 || Math.abs(y) > 27.5)) continue;   // digit reach: 11 + 2.5 (+0.5 AA) horizontally, 22 + 2.5 vertically
          over(white, cover(digitSd(x, y, cx, 0, digits[k])));
        }
        const blink = ph < 0.5 ? 1.0 : 0.25;
        over(accent, blink * cover(Math.min(sdEllipse(x, y, 0, -12, 4, 4), sdEllipse(x, y, 0, 12, 4, 4))));
      } else if (scr === 9) {
        const r = Math.sqrt(x * x + y * y), ang = Math.atan2(x, -y) * 180 / Math.PI;
        const arc = cover(Math.abs(r - 40) - 5) * (Math.abs(ang) > 35 ? 1 : 0);
        const k = 1.0 - 0.8 * progress;
        over(white, k * Math.max(arc, cover(sdSeg(x, y, 0, -54, 0, -14, 5))));
      }
      D[o] = R; D[o + 1] = G; D[o + 2] = B; D[o + 3] = 255;
    }
  }
  return D;
}

// Parameters -> RGBA bytes (size x size). Dispatches like render.py render(): screen > 0 -> screens, style "anime" -> v2,
// else the flat v1 face. blink scales eye_open (1 = as given, ~0.05 = mid-blink).
export function renderFaceRGBA(p, size = 240, blink = 1, cull = true, panel = PANEL) {
  if (pyRound(p.screen ?? 0) > 0) return renderScreenRGBA(p, size, cull, panel);
  if (panel.style === "anime") return renderAnimeRGBA(p, size, blink, cull, panel);
  return renderFlatRGBA(p, size, blink, cull, panel);
}

// Draw parameters p into a canvas 2D context at size x size.
export function renderFace(ctx, p, size = 240, blink = 1, panel = PANEL) {
  ctx.putImageData(new ImageData(renderFaceRGBA(p, size, blink, true, panel), size, size), 0, 0);
}

// ---- live animator ---------------------------------------------------------------------------------------------------------------
// Emotion blending, idle blink + gaze drift, talking mouth; plus the state of the indicators (ring), status icons and
// system screens that the Display tab drives. Same behaviour as the firmware (ring / status / screen are plain parameters).
export class FaceAnimator {
  constructor(lib) {
    this.lib = lib;
    this.cur = lib.resolve("neutral");
    this.from = this.cur; this.to = this.cur; this.t0 = 0; this.dur = 1;
    this.override = {};      // designer parameter overrides
    this.talking = false; this.hold = false;
    this.nextBlink = 2000; this.blinkUntil = 0; this.drift = [0, 0]; this.nextDrift = 1500;
    this.ring = { mode: 0, level: 0.5 };                        // manual indicator: 0 off, 1 listening, 2 thinking, 3 speaking
    this.icons = { on: false, battery: 1, wifi: 3 };            // status icons
    this.screen = { id: 0, progress: 0, clock_min: null };      // system screen (0 = face)
    this.phase = null;                                          // fixed ring_phase (screenshots); null = animate
    this.mouthLvl = 0;
  }
  set(emotion, intensity = 1, blendMs = 250, now = performance.now()) {
    this.from = this.current(now);
    this.to = this.lib.withIntensity(emotion, intensity);
    this.t0 = now; this.dur = Math.max(1, blendMs);
  }
  current(now) { return blend(this.from, this.to, clamp((now - this.t0) / this.dur, 0, 1)); }
  // ext: { p: base params (e.g. the composed face track), gaze: [x, y] (gaze track), blink: 0..1 (track blink),
  //        speech: { level } (real audio envelope 0..1, or a word-based stand-in) }
  frame(now, ext = {}) {
    const p = { ...(ext.p || this.current(now)), ...this.override };
    let blink = 1;
    if (!this.hold) {   // idle blink and saccades, as before
      if (now > this.nextBlink) { this.blinkUntil = now + 140; this.nextBlink = now + 2500 + Math.random() * 3000; }
      if (now < this.blinkUntil) blink = 0.05;
      if (now > this.nextDrift) { this.drift = [(Math.random() - 0.5) * 6, (Math.random() - 0.5) * 4]; this.nextDrift = now + 1200 + Math.random() * 2000; }
      if (!ext.gaze) { p.gaze_x += this.drift[0]; p.gaze_y += this.drift[1]; }
    }
    if (ext.gaze) { p.gaze_x += ext.gaze[0]; p.gaze_y += ext.gaze[1]; blink = Math.min(blink, ext.blink ?? 1); }
    // speaking: ring mode 3 (segments) at the speech level, the mouth follows the level
    let ringMode = this.ring.mode, ringLevel = this.ring.level;
    if (ext.speech) {
      this.mouthLvl = ext.speech.level;
      p.mouth_w = Math.max(p.mouth_w, 24);
      p.mouth_open = Math.max(0.5 * p.mouth_open, 0.9 * ext.speech.level);
      ringMode = 3; ringLevel = ext.speech.level;
    } else if (this.talking) {
      p.mouth_open = Math.max(p.mouth_open, 0.15 + 0.5 * Math.abs(Math.sin(now / 90)));
    }
    if (ringMode) { p.ring_mode = ringMode; p.ring_level = ringLevel; }
    if (ringMode === 2) p.ring_phase = this.phase ?? mod1(now / 1000 * 1.1);
    if (this.icons.on) { p.status = 1; p.battery = this.icons.battery; p.wifi = this.icons.wifi; }
    if (this.screen.id > 0) {
      const sc = this.screen, rate = { 2: 0.45, 3: 0.7, 8: 1.0 }[sc.id] ?? 0;
      p.screen = sc.id; p.progress = sc.progress;
      p.ring_phase = this.phase ?? mod1(now / 1000 * rate);
      p.clock_min = sc.clock_min ?? (new Date().getHours() * 60 + new Date().getMinutes());
      if (sc.battery != null) p.battery = sc.battery;
    }
    return { p, blink };
  }
}

// Face track playback (compose result `face` keys on the motion clock) -> parameters at time t
export function trackParams(lib, keys, t) {
  if (!keys || !keys.length) return lib.resolve("neutral");
  let i = 0;
  while (i + 1 < keys.length && keys[i + 1].t <= t) i++;
  const k = keys[i], prev = i ? keys[i - 1] : k;
  const a = lib.withIntensity(prev.emotion, prev.intensity), b = lib.withIntensity(k.emotion, k.intensity);
  return t < k.t ? a : blend(a, b, clamp((t - k.t) / (k.blend_ms / 1000), 0, 1));
}

// Gaze track playback (compose result `gaze` keys [{t, x, y, blink}]): keys are emitted where the gaze changes, so the eyes
// hold the previous target and glance to the new one within GLANCE seconds of the key (smoothstep); keys flagged `blink`
// close the lids for BLINK seconds from the key's time. -> { x, y, blink } (blink = eye-open scale 0.05..1)
const GLANCE = 0.18, BLINK = 0.16;
export function gazeAt(keys, t) {
  if (!keys || !keys.length) return null;
  let x = 0, y = 0, px = 0, py = 0, kt = -1e9, blink = 1;
  for (const k of keys) {                       // keys are sorted by t; blink keys repeat the gaze of that moment
    if (k.t > t) break;
    if (k.x !== x || k.y !== y) { px = x; py = y; x = k.x; y = k.y; kt = k.t; }
    if (k.blink) {
      const u = (t - k.t) / BLINK;
      if (u >= 0 && u <= 1) blink = Math.min(blink, 1 - 0.95 * Math.sin(Math.PI * u));
    }
  }
  const u = clamp((t - kt) / GLANCE, 0, 1), e = u * u * (3 - 2 * u);
  return { x: px + (x - px) * e, y: py + (y - py) * e, blink };
}
