// Cockpit scene for the demo build (the chest window seen from OUTSIDE: the pilot faces the viewer): a JS mirror of firmware/zang_p4/components/demo/cockpit.c (same primitives, same
// integer hash, same drawing order, RGB565 colours), so the studio shows what the robot's chest TFT shows.
// Change both together. Styles, routines and lines come from config/demo.json (GET /api/demo).
//
// Inputs: {yaw, sway, bob} demo channels (deg, deg, mm), voice 0..1, t_ms, flags (F_*), label.

export const F_TORQUE = 1, F_ESTOP = 2, F_LINK = 4, F_PLAYING = 8;   // F_ESTOP is the only one drawn
const S = 240, CX = 120, CY = 120, D2R = 0.017453292;
const COLORS = ["sky0", "sky1", "ground", "city", "frame", "hud", "accent", "warn", "suit", "visor", "glow"];

// ---------------------------------------------------------------------------------------------------- primitives
export function hash(x) {
  x >>>= 0;
  x = (x ^ (x >>> 16)) >>> 0;
  x = Math.imul(x, 0x7feb352d) >>> 0;
  x = (x ^ (x >>> 15)) >>> 0;
  x = Math.imul(x, 0x846ca68b) >>> 0;
  return (x ^ (x >>> 16)) >>> 0;
}
const u32 = (v) => Math.trunc(v) >>> 0;
const hf = (x) => (hash(x) & 0xffff) / 65535;
const ifloor = Math.floor, iceil = Math.ceil;
const tq = (t) => Math.max(0, Math.min(256, ifloor(t * 256)));
function mix(a, b, t) {
  let r = (a >> 11) & 31, g = (a >> 5) & 63, bl = a & 31;
  const r2 = (b >> 11) & 31, g2 = (b >> 5) & 63, b2 = b & 31;
  r += ((r2 - r) * t) >> 8; g += ((g2 - g) * t) >> 8; bl += ((b2 - bl) * t) >> 8;
  return (r << 11) | (g << 5) | bl;
}
export function rgb565(hex) {
  const h = hex.replace("#", ""), r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16);
  return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
}

class Canvas565 {
  constructor() { this.px = new Uint16Array(S * S); }
  put(x, y, c) { if (x >= 0 && x < S && y >= 0 && y < S) this.px[y * S + x] = c; }
  get(x, y) { return this.px[y * S + x]; }
  hspan(y, x0, x1, c) {
    if (y < 0 || y >= S) return;
    if (x0 < 0) x0 = 0;
    if (x1 > S - 1) x1 = S - 1;
    if (x1 >= x0) this.px.fill(c, y * S + x0, y * S + x1 + 1);
  }
  rect(x, y, w, h, c) { for (let j = y; j < y + h; j++) this.hspan(j, x, x + w - 1, c); }
  disc(cx, cy, r, c) {
    for (let y = ifloor(cy - r); y <= ifloor(cy + r); y++) {
      const dy = y + 0.5 - cy, d2 = r * r - dy * dy;
      if (d2 < 0) continue;
      const dx = Math.sqrt(d2);
      this.hspan(y, iceil(cx - dx - 0.5), ifloor(cx + dx - 0.5), c);
    }
  }
  ring(cx, cy, r0, r1, c) {
    for (let y = ifloor(cy - r1); y <= ifloor(cy + r1); y++) {
      const dy = y + 0.5 - cy, o2 = r1 * r1 - dy * dy;
      if (o2 < 0) continue;
      const o = Math.sqrt(o2), i2 = r0 * r0 - dy * dy;
      if (i2 <= 0) { this.hspan(y, iceil(cx - o - 0.5), ifloor(cx + o - 0.5), c); continue; }
      const inn = Math.sqrt(i2);
      this.hspan(y, iceil(cx - o - 0.5), ifloor(cx - inn - 0.5), c);
      this.hspan(y, iceil(cx + inn - 0.5), ifloor(cx + o - 0.5), c);
    }
  }
  arc(cx, cy, r0, r1, a0, a1, c) {
    const span = a1 - a0;
    for (let y = ifloor(cy - r1); y <= ifloor(cy + r1); y++) {
      const dy = y + 0.5 - cy;
      for (let x = ifloor(cx - r1); x <= ifloor(cx + r1); x++) {
        const dx = x + 0.5 - cx, d2 = dx * dx + dy * dy;
        if (d2 < r0 * r0 || d2 > r1 * r1) continue;
        const a = Math.atan2(dx, -dy) / D2R;
        if ((a - a0 + 720) % 360 <= span) this.put(x, y, c);
      }
    }
  }
  poly(xs, ys, c) {
    const n = xs.length;
    let y0 = ys[0], y1 = ys[0];
    for (let i = 1; i < n; i++) { if (ys[i] < y0) y0 = ys[i]; if (ys[i] > y1) y1 = ys[i]; }
    for (let y = iceil(y0 - 0.5); y <= ifloor(y1 - 0.5); y++) {
      const yc = y + 0.5;
      let xl = 1e9, xr = -1e9;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, ya = ys[i], yb = ys[j];
        if ((ya <= yc && yb > yc) || (yb <= yc && ya > yc)) {
          const x = xs[i] + (yc - ya) * (xs[j] - xs[i]) / (yb - ya);
          if (x < xl) xl = x;
          if (x > xr) xr = x;
        }
      }
      if (xl <= xr) this.hspan(y, iceil(xl - 0.5), ifloor(xr - 0.5), c);
    }
  }
  line(x0, y0, x1, y1, w, c) {
    const dx = x1 - x0, dy = y1 - y0, len = Math.sqrt(dx * dx + dy * dy);
    if (w <= 1 || len < 0.01) {
      const n = ifloor(Math.max(Math.abs(dx), Math.abs(dy))) + 1;
      for (let i = 0; i <= n; i++) { const t = i / n; this.put(ifloor(x0 + dx * t), ifloor(y0 + dy * t), c); }
      return;
    }
    const nx = -dy / len * w * 0.5, ny = dx / len * w * 0.5;
    this.poly([x0 + nx, x1 + nx, x1 - nx, x0 - nx], [y0 + ny, y1 + ny, y1 - ny, y0 - ny], c);
  }
  ellipse(cx, cy, rx, ry, c) {
    for (let y = ifloor(cy - ry); y <= ifloor(cy + ry); y++) {
      const dy = (y + 0.5 - cy) / ry, k = 1 - dy * dy;
      if (k < 0) continue;
      const dx = rx * Math.sqrt(k);
      this.hspan(y, iceil(cx - dx - 0.5), ifloor(cx + dx - 0.5), c);
    }
  }
  shadeEll(cx, cy, rx, ry, dark, base, light) {   // lit ellipsoid, light from the upper left
    for (let y = ifloor(cy - ry); y <= ifloor(cy + ry); y++) {
      const ny = (y + 0.5 - cy) / ry;
      for (let x = ifloor(cx - rx); x <= ifloor(cx + rx); x++) {
        const nx = (x + 0.5 - cx) / rx, q = 1 - nx * nx - ny * ny;
        if (q < 0) continue;
        const d = -0.48 * nx - 0.56 * ny + 0.675 * Math.sqrt(q);
        this.put(x, y, d < 0.35 ? mix(dark, base, tq(d / 0.35)) : mix(base, light, tq((d - 0.35) / 0.65)));
      }
    }
  }
  shadeDisc(cx, cy, r, dark, base, light) { this.shadeEll(cx, cy, r, r, dark, base, light); }
  polyG(xs, ys, top, bot, ya, yb) {   // convex polygon, vertical gradient top (ya) -> bot (yb)
    const n = xs.length;
    let y0 = ys[0], y1 = ys[0];
    for (let i = 1; i < n; i++) { if (ys[i] < y0) y0 = ys[i]; if (ys[i] > y1) y1 = ys[i]; }
    for (let y = iceil(y0 - 0.5); y <= ifloor(y1 - 0.5); y++) {
      const yc = y + 0.5;
      let xl = 1e9, xr = -1e9;
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n, ya_ = ys[i], yb_ = ys[j];
        if ((ya_ <= yc && yb_ > yc) || (yb_ <= yc && ya_ > yc)) {
          const x = xs[i] + (yc - ya_) * (xs[j] - xs[i]) / (yb_ - ya_);
          if (x < xl) xl = x;
          if (x > xr) xr = x;
        }
      }
      if (xl <= xr) this.hspan(y, iceil(xl - 0.5), ifloor(xr - 0.5), mix(top, bot, tq((yc - ya) / (yb - ya))));
    }
  }
  tri(x0, y0, x1, y1, x2, y2, c) { this.poly([x0, x1, x2], [y0, y1, y2], c); }
  text(font, x, y, s, c) {
    for (const ch of s) {
      let code = ch.charCodeAt(0);
      if (code > 127) code = 63;
      const g = font[code];
      for (let cx = 0; cx < 8; cx++) for (let cy = 0; cy < 8; cy++) if ((g[cx] >> cy) & 1) this.put(x + cx, y + cy, c);
      x += 8;
    }
  }
}
const fmt3 = (v) => String((((v % 360) + 360) % 360)).padStart(3, "0");

// ---------------------------------------------------------------------------------------------------- scene
export class Cockpit {
  constructor(cfg, font) {
    this.font = font;
    this.styles = cfg.styles.map((s) => ({ ...s, col: Object.fromEntries(COLORS.map((k) => [k, rgb565(s.c[k])])) }));
    this.cv = new Canvas565();
    this.img = null;
  }

  render(styleId, inp) {
    const st = this.styles[styleId % this.styles.length], C = st.col;
    const yr = inp.yaw * D2R * 1.3;
    const sc = { st, inp, C, heading: -inp.yaw, sa: Math.sin(yr), ca: Math.cos(yr), t: (inp.t_ms % 3600000) / 1000 };
    const art = st.art || "cockpit";
    if (art === "realistic") this.artRealistic(sc);
    else if (art === "anime") this.artAnime(sc);
    else if (art === "comic") this.artComic(sc);
    else if (art === "pixel") this.artPixel(sc);
    else if (art === "sketch") this.artSketch(sc);
    else if (art === "portrait") this.artPortrait(sc);
    else if (art === "clay") this.artClay(sc);
    else this.artCockpit(sc);
    this.estop(sc);
    this.post(sc);
    return this.cv.px;
  }

  artCockpit(sc) {
    const st = sc.st, inp = sc.inp;
    this.wall(sc);
    if (st.fx === "grid") this.grid(sc);
    if (st.fx === "stars") this.rearWindow(sc);
    let s = 1.12, base = 240;
    if (st.view === "wide") { s = 0.85; base = 226; }
    if (st.view === "close") { s = 1.6; base = 310; }
    if (st.pilots === 2) {
      s = st.view === "close" ? 0.95 : 0.72;
      base = st.view === "close" ? 270 : 224;
      this.seat(sc, CX - 50, base, s); this.seat(sc, CX + 50, base, s);
      if (st.view !== "close") this.consoles(sc);
      this.linkBeam(sc, CX - 50, CX + 50, base - 82 * s + inp.bob * 1.2 * s - 22 * s);
      for (let o = 1; o >= 0; o--) { this.pilot(sc, CX - 50, base, s, o); this.pilot(sc, CX + 50, base, s, o); }
    } else {
      this.seat(sc, CX, base, s);
      if (st.view !== "close") this.consoles(sc);
      this.pilot(sc, CX, base, s, 1);
      this.pilot(sc, CX, base, s, 0);
    }
  }

  // RGB565 -> canvas (any size: drawn at 240 then scaled by the browser)
  blit(ctx, size = 240) {
    if (!this.img) { this.tmp = document.createElement("canvas"); this.tmp.width = this.tmp.height = S; this.img = this.tmp.getContext("2d").createImageData(S, S); }
    const d = this.img.data, px = this.cv.px;
    for (let i = 0, j = 0; i < px.length; i++, j += 4) {
      const v = px[i];
      d[j] = ((v >> 11) & 31) * 255 / 31; d[j + 1] = ((v >> 5) & 63) * 255 / 63; d[j + 2] = (v & 31) * 255 / 31; d[j + 3] = 255;
    }
    if (size === S) { ctx.putImageData(this.img, 0, 0); return; }
    this.tmp.getContext("2d").putImageData(this.img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(this.tmp, 0, 0, size, size);
  }


  wall(sc) {
    const c = this.cv, C = sc.C;
    for (let y = 0; y < S; y++) c.hspan(y, 0, S - 1, mix(C.sky0, C.sky1, tq(y / 240)));
    const pl = mix(C.sky1, C.frame, 140), edge = mix(C.frame, C.hud, 70);
    for (let k = 0; k < 4; k++) c.line(30 + k * 60, 0, 30 + k * 60, 240, 3, pl);
    c.hspan(52, 0, S - 1, pl); c.hspan(53, 0, S - 1, edge);
    for (let k = 0; k < 2; k++) {
      const x = k ? 176 : 34, y = 66;
      c.rect(x - 1, y - 1, 32, 22, edge); c.rect(x, y, 30, 20, C.frame);
      const off = ifloor(((sc.heading * 1.5) % 6) + 6) % 6;
      for (let u = x + off; u < x + 30; u += 6) c.rect(u, y + 12, 1, 6, C.hud);
      c.hspan(y + 6, x + 2, x + 27, mix(C.frame, C.glow, 140));
    }
    for (let k = 0; k < 8; k++) {
      const on = hash(u32(k * 17 + u32(sc.t * 1.5))) % 3 !== 0;
      c.disc(36 + k * 24, 40, 2, on ? C.glow : edge);
    }
  }

  grid(sc) {
    const c = this.cv, g = mix(sc.C.sky0, sc.C.city, 150);
    for (let x = 0; x < S; x += 24) for (let y = 0; y < S; y++) c.put(x, y, g);
    for (let y = 6; y < S; y += 24) c.hspan(y, 0, S - 1, g);
  }

  rearWindow(sc) {
    const c = this.cv, C = sc.C;
    c.rect(64, 58, 112, 34, mix(C.frame, C.hud, 60));
    c.rect(66, 60, 108, 30, C.sky0);
    for (let i = 0; i < 26; i++) {
      const x = 66 + ((hf(i + 40) * 108 + sc.heading * 1.5 + 1080) % 108);
      const tw = hash(u32(i * 7 + u32(sc.t * 3))) & 3;
      c.put(ifloor(x), 61 + ifloor(hf(i + 70) * 18), tw ? mix(C.sky1, C.accent, 120 + tw * 40) : C.accent);
    }
    for (let i = 0; i < 12; i++) {
      const x = 66 + ((hf(i + 90) * 108 + sc.heading * 1.5 + 1080) % 108);
      const h = 3 + ifloor(hf(i + 110) * 8), w = 3 + ifloor(hf(i + 130) * 6);
      const x0 = ifloor(x), x1 = x0 + w > 173 ? 173 : x0 + w;
      for (let y = 90 - h; y < 90; y++) c.hspan(y, x0, x1, C.city);
    }
  }

  seat(sc, cx, base, s) {
    const c = this.cv, C = sc.C, shell = mix(C.frame, C.suit, 90), edge = mix(C.frame, C.hud, 80);
    const xs = [cx - 40 * s, cx + 40 * s, cx + 48 * s, cx - 48 * s], ys = [base - 108 * s, base - 108 * s, base, base];
    c.poly(xs, ys, shell);
    c.line(xs[0], ys[0], xs[3], ys[3], 1, edge);
    c.line(xs[1], ys[1], xs[2], ys[2], 1, edge);
    c.rect(ifloor(cx - 16 * s), ifloor(base - 128 * s), ifloor(32 * s), ifloor(22 * s), shell);
    c.disc(cx - 16 * s, base - 117 * s, 11 * s, shell);
    c.disc(cx + 16 * s, base - 117 * s, 11 * s, shell);
  }

  consoles(sc) {
    const c = this.cv, C = sc.C, pod = mix(C.frame, C.suit, 40), edge = mix(C.frame, C.hud, 90);
    for (let k = 0; k < 2; k++) {
      const m = k ? -1 : 1, o = k ? 240 : 0;
      const xs = [o, o + m * 64, o + m * 80, o], ys = [204, 212, 240, 240];
      c.poly(xs, ys, pod);
      c.line(xs[0], ys[0], xs[1], ys[1], 1, edge);
      for (let j = 0; j < 3; j++) {
        const on = (hash(u32((j + k * 5) * 31 + u32(sc.t * 2))) & 1) !== 0;
        c.disc(o + m * (14 + j * 14), 220 + j * 1.5, 1.8, on ? (j === 2 ? C.warn : C.glow) : edge);
      }
    }
  }

  pilot(sc, cx, base, s, outline) {
    const c = this.cv, C = sc.C, inp = sc.inp, g = outline ? 2 : 0, rim = mix(C.frame, C.glow, 110);
    const O = (col) => (outline ? rim : col);
    const sa = sc.sa, ca = sc.ca, v = inp.voice;
    const drop = inp.bob * 1.2 * s, hx = cx + inp.sway * 1.0 * s, sx = hx + inp.sway * 1.6 * s;
    const sy = base - 82 * s + drop, W = 36 * s, lift = -W * sa * 0.25, tilt = inp.sway * 0.5 * s;
    const lx = sx + W * ca, ly = sy + lift - tilt, rx = sx - W * ca, ry = sy - lift + tilt;
    const suit = C.suit, suitHi = mix(C.suit, C.accent, 50), suitLo = mix(C.suit, C.frame, 110);
    const hy = sy + 46 * s, hlx = cx + 66 * s + sa * 6 * s, hrx = cx - 66 * s + sa * 6 * s;
    if (!outline) {
      c.line(hlx, hy, hlx, hy + 40 * s, 5 * s, mix(C.frame, C.hud, 50));
      c.line(hrx, hy, hrx, hy + 40 * s, 5 * s, mix(C.frame, C.hud, 50));
    }
    const wx = 26 * s;
    c.poly([lx + g, rx - g, hx - (wx + g), hx + (wx + g)], [ly - g, ry - g, base, base], O(suit));
    if (!outline) {
      c.line(lx - 6 * s, ly + 2 * s, hx - 10 * s, base, 3 * s, suitLo);
      c.line(rx + 6 * s, ry + 2 * s, hx + 10 * s, base, 3 * s, suitLo);
      const r = 6 * s + v * 4 * s;
      c.disc(sx, sy + 26 * s, r + 2 * s, suitLo);
      c.disc(sx, sy + 26 * s, r, mix(C.glow, C.accent, tq(v)));
    }
    const ex = [lx + 14 * s, rx - 14 * s], ey = [ly + 28 * s, ry + 28 * s];
    const hxs = [hlx, hrx], sxs = [lx, rx], sys = [ly, ry];
    for (let k = 0; k < 2; k++) {
      c.line(sxs[k], sys[k], ex[k], ey[k], 11 * s + 2 * g, O(suitHi));
      c.line(ex[k], ey[k], hxs[k], hy, 9 * s + 2 * g, O(suit));
      c.disc(sxs[k], sys[k], 7 * s + g, O(suitHi));
      c.disc(ex[k], ey[k], 4.5 * s + g, O(suitHi));
      if (!outline) c.ring(hxs[k], hy, 4 * s, 7 * s, C.glow);
    }
    const nx = sx + sa * 4 * s, hcx = sx + sa * 7 * s, hcy = sy - 22 * s - v * 1.5 * s;
    c.rect(ifloor(nx - 6 * s - g), ifloor(hcy), ifloor(12 * s + 2 * g), ifloor(sy - hcy + 2), O(suitLo));
    c.disc(hcx, hcy, 19 * s + g, O(suitHi));
    if (outline) return;
    const vx = hcx + sa * 8 * s, vy = hcy - 1 * s;
    c.poly([vx - 14 * s, vx + 14 * s, vx + 12 * s, vx - 12 * s], [vy - 6 * s, vy - 6 * s, vy + 7 * s, vy + 7 * s], mix(C.frame, C.visor, 90));
    c.line(vx - 10 * s, vy - 4 * s, vx - 2 * s, vy - 4 * s, 1, C.accent);
    for (let k = 0; k < 5; k++) {
      const a = inp.voice * (0.3 + 0.7 * hf(u32(k * 13 + u32(sc.t * 14)))) * 5 * s + 0.5;
      c.line(vx - 6 * s + k * 3 * s, vy + 1.5 * s - a, vx - 6 * s + k * 3 * s, vy + 1.5 * s + a, 1, C.visor);
    }
    const lamp = v > 0.15 || (hash(u32(u32(sc.t * 1.2) + 77)) & 3) === 0;
    c.disc(hcx, hcy - 19 * s, 2.5 * s, lamp ? C.glow : suitLo);
  }

  linkBeam(sc, x0, x1, y) {
    const c = this.cv, C = sc.C, p = 0.5 + 0.5 * Math.sin(sc.t * 4);
    c.line(x0, y, x1, y, 2, mix(C.glow, C.accent, tq(p)));
    for (let k = 0; k < 3; k++) { const f = (sc.t * 0.8 + k / 3) % 1; c.disc(x0 + (x1 - x0) * f, y, 2, C.accent); }
  }

  // ---------------------------------------------------------------------------------------------- art styles
  // The same pilot in other techniques (demo.json "art"). The human is the subject: no overlays.
  poseOf(sc, cx, base, s) {
    const inp = sc.inp, sa = sc.sa, ca = sc.ca, P = { s, base };
    P.hx = cx + inp.sway * s;
    P.sx = P.hx + inp.sway * 1.6 * s;
    P.sy = base - 82 * s + inp.bob * 1.2 * s;
    const W = 36 * s, lift = -W * sa * 0.25, tilt = inp.sway * 0.5 * s;
    P.lx = P.sx + W * ca; P.ly = P.sy + lift - tilt;
    P.rx = P.sx - W * ca; P.ry = P.sy - lift + tilt;
    P.hy = P.sy + 46 * s;
    P.hxs = [cx + 66 * s + sa * 6 * s, cx - 66 * s + sa * 6 * s];
    P.ex = [P.lx + 14 * s, P.rx - 14 * s];
    P.ey = [P.ly + 28 * s, P.ry + 28 * s];
    P.hcx = P.sx + sa * 7 * s;
    P.hcy = P.sy - 22 * s - inp.voice * 1.5 * s;
    return P;
  }

  torso(P, g, top, bot) {
    const c = this.cv, s = P.s, wx = 26 * s;
    c.polyG([P.lx + g, P.rx - g, P.hx - (wx + g), P.hx + (wx + g)], [P.ly - g, P.ry - g, P.base, P.base], top, bot, Math.min(P.ly, P.ry), P.base);
  }

  body(P, g, top, bot, armUp, armLo) {
    const c = this.cv, s = P.s;
    this.torso(P, g, top, bot);
    const sxs = [P.lx, P.rx], sys = [P.ly, P.ry];
    for (let k = 0; k < 2; k++) {
      c.line(sxs[k], sys[k], P.ex[k], P.ey[k], 11 * s + 2 * g, armUp);
      c.line(P.ex[k], P.ey[k], P.hxs[k], P.hy, 9 * s + 2 * g, armLo);
      c.disc(sxs[k], sys[k], 7 * s + g, armUp);
      c.disc(P.ex[k], P.ey[k], 4.5 * s + g, armUp);
    }
  }

  seatShape(cx, base, s, top, bot) {
    const c = this.cv;
    c.polyG([cx - 40 * s, cx + 40 * s, cx + 48 * s, cx - 48 * s], [base - 108 * s, base - 108 * s, base, base], top, bot, base - 128 * s, base);
    c.rect(ifloor(cx - 16 * s), ifloor(base - 128 * s), ifloor(32 * s), ifloor(22 * s), top);
    c.disc(cx - 16 * s, base - 117 * s, 11 * s, top);
    c.disc(cx + 16 * s, base - 117 * s, 11 * s, top);
  }

  gradient(top, bot) { for (let y = 0; y < S; y++) this.cv.hspan(y, 0, S - 1, mix(top, bot, tq(y / 240))); }

  vignette(strength) {
    const c = this.cv;
    for (let y = 0; y < S; y++) {
      const dy = (y + 0.5 - CY) / 120;
      for (let x = 0; x < S; x++) {
        const dx = (x + 0.5 - CX) / 120, r2 = dx * dx + dy * dy;
        if (r2 > 0.35) c.put(x, y, mix(c.get(x, y), 0, tq((r2 - 0.35) * strength)));
      }
    }
  }

  pixelate(block, pal) {
    const c = this.cv, luma = (v) => ((((v >> 11) & 31) * 8) * 77 + (((v >> 5) & 63) * 4) * 150 + ((v & 31) * 8) * 29) >> 8;
    const pl = pal.map(luma);
    for (let by = 0; by < S; by += block)
      for (let bx = 0; bx < S; bx += block) {
        const l = luma(c.get(bx + (block >> 1), by + (block >> 1)));
        let best = 0;
        for (let k = 1; k < 4; k++) if (Math.abs(l - pl[k]) < Math.abs(l - pl[best])) best = k;
        c.rect(bx, by, block, block, pal[best]);
      }
  }

  blinking(sc) { return sc.t % 3.7 < 0.13; }

  artRealistic(sc) {
    const c = this.cv, C = sc.C, v = sc.inp.voice, sa = sc.sa;
    this.gradient(C.sky0, C.sky1);
    const panel = mix(C.sky1, C.ground, 120), lit = mix(C.ground, C.accent, 60);
    for (let k = 0; k < 3; k++) { const x = 18 + k * 70; c.rect(x, 30, 64, 78, panel); c.hspan(30, x, x + 63, lit); }
    const P = this.poseOf(sc, CX, 240, 1.12), s = P.s;
    this.seatShape(CX, P.base, s, mix(C.ground, C.frame, 60), C.frame);
    const suit = C.suit, suitHi = mix(C.suit, C.accent, 70), suitLo = mix(C.suit, C.frame, 120);
    this.body(P, 0, suitHi, suitLo, suit, suitLo);
    for (let k = 0; k < 2; k++) {
      const sxk = k ? P.rx : P.lx, syk = k ? P.ry : P.ly;
      c.line(sxk - 2 * s, syk - 1 * s, P.ex[k] - 2 * s, P.ey[k] - 1 * s, 2.5 * s, suitHi);
    }
    const strap = mix(C.frame, C.city, 120);
    c.line(P.lx - 6 * s, P.ly + 2 * s, P.hx - 8 * s, P.base, 4 * s, strap);
    c.line(P.rx + 6 * s, P.ry + 2 * s, P.hx + 8 * s, P.base, 4 * s, strap);
    c.rect(ifloor(P.sx - 6 * s), ifloor(P.sy + 24 * s), ifloor(12 * s), ifloor(9 * s), mix(C.accent, C.city, 100));
    c.ellipse(P.sx, P.sy - 2 * s, 16 * s, 6 * s, suitLo);
    for (let k = 0; k < 2; k++) c.shadeDisc(P.hxs[k], P.hy, 6.5 * s, C.frame, mix(C.frame, C.city, 150), mix(C.city, C.accent, 140));
    c.rect(ifloor(P.sx + sa * 4 * s - 6 * s), ifloor(P.hcy), ifloor(12 * s), ifloor(P.sy - P.hcy + 2), suitLo);
    c.shadeDisc(P.hcx, P.hcy, 20 * s, C.frame, mix(C.city, C.accent, 150), C.accent);
    const vx = P.hcx + sa * 8 * s, vy = P.hcy + 2 * s;
    c.ellipse(vx, vy, 15 * s, 9.5 * s, mix(C.frame, C.visor, 200));
    c.ellipse(vx, vy - 3 * s, 12 * s, 5 * s, mix(C.visor, C.glow, 60));
    c.line(vx - 9 * s, vy - 5 * s, vx - 2 * s, vy - 6.5 * s, 1.5 * s, mix(C.glow, C.accent, 150));
    c.line(P.hcx - 15 * s, P.hcy + 6 * s, vx - 6 * s, vy + 10 * s, 2 * s, C.frame);
    c.disc(vx - 6 * s, vy + 10 * s, 2 * s, v > 0.1 ? C.glow : mix(C.frame, C.city, 150));
    this.vignette(3);
  }

  // Arm k (0 = robot's left = viewer's right) from the joint angles (cockpit.c arm_fk): [shoulder, elbow, hand], depth
  armFk(sc, P, k) {
    const a = (sc.inp.arm || [0, 0, 0, 0, 0, 0]).slice(3 * k, 3 * k + 3), s = P.s;
    const sp = Math.sin(a[0]), cp = Math.cos(a[0]), len = [33 * s, 31 * s];
    const pt = [[k ? P.rx : P.lx, k ? P.ry : P.ly]];
    let depth = 0;
    for (let j = 0; j < 2; j++) {
      const r = a[1] + (j ? a[2] : 0), sr = Math.sin(r), cr = Math.cos(r);
      const x = -cr * sp, y = sr, z = -cr * cp;
      const xt = x * sc.ca - y * sc.sa, yt = x * sc.sa + y * sc.ca;
      pt.push([pt[j][0] + yt * len[j], pt[j][1] - z * len[j]]);
      if (j) depth = xt;
    }
    return { pt, depth };
  }

  animeArms(sc, P, ink, up, lo, glove) {
    const c = this.cv, s = P.s, arms = [this.armFk(sc, P, 0), this.armFk(sc, P, 1)];
    for (let pass = 0; pass < 2; pass++) {
      const g = pass ? 0 : 2;
      for (const { pt: q, depth } of arms) {
        const hr = 5.8 * s * (1 + 0.3 * depth);
        c.line(q[0][0], q[0][1], q[1][0], q[1][1], 11 * s + 2 * g, pass ? up : ink);
        c.line(q[1][0], q[1][1], q[2][0], q[2][1], 9 * s + 2 * g, pass ? lo : ink);
        c.disc(q[0][0], q[0][1], 7.5 * s + g, pass ? up : ink);
        c.disc(q[1][0], q[1][1], 4.8 * s + g, pass ? up : ink);
        c.disc(q[2][0], q[2][1], hr + g, pass ? glove : ink);
      }
    }
  }

  artAnime(sc) {
    const c = this.cv, C = sc.C, inp = sc.inp, ink = C.frame;
    this.gradient(C.sky0, C.sky1);
    const P = this.poseOf(sc, CX, 240, 1.12), s = P.s;
    this.seatShape(CX, P.base, s, mix(C.sky0, ink, 60), mix(C.sky0, ink, 110));
    const fx = P.hcx, fy = P.hcy - 8 * s, hr = 30 * s;
    this.torso(P, 2, ink, ink);
    c.disc(fx, fy, hr + 2, ink);
    const suit = C.suit, suitSh = mix(C.suit, C.sky0, 70);
    this.torso(P, 0, suit, suitSh);
    c.line(P.sx, P.sy + 4 * s, P.hx, P.base, 6 * s, C.glow);
    c.ellipse(P.sx, P.sy - 1 * s, 13 * s, 5 * s, mix(C.visor, ink, 60));
    c.disc(fx, fy, hr, C.city);
    c.ellipse(fx, fy + 4 * s, 24.5 * s, 26.5 * s, ink);
    c.ellipse(fx, fy + 4 * s, 23 * s, 25 * s, C.ground);
    c.ellipse(fx, fy - 16 * s, 25 * s, 12 * s, C.city);
    for (let k = 0; k < 5; k++) {
      const bx = fx - 20 * s + k * 10 * s;
      c.tri(bx - 7 * s, fy - 18 * s, bx + 7 * s, fy - 18 * s, bx + (1 + (k - 2) * 1.5) * s, fy + (-4 + (k % 2) * 3) * s, C.city);
    }
    c.tri(fx - 26 * s, fy - 6 * s, fx - 20 * s, fy - 14 * s, fx - 31 * s, fy + 6 * s, C.city);
    c.tri(fx + 26 * s, fy - 6 * s, fx + 20 * s, fy - 14 * s, fx + 31 * s, fy + 6 * s, C.city);
    c.arc(fx, fy, hr - 1, hr + 2.5 * s, 270, 450, C.hud);
    for (let k = 0; k < 2; k++) {
      const ux = fx + (k ? -25 : 25) * s;
      c.ellipse(ux, fy + 4 * s, 6.2 * s, 9.2 * s, ink);
      c.ellipse(ux, fy + 4 * s, 5 * s, 8 * s, C.visor);
    }
    const gx = sc.sa * 3.5 * s, det = inp.bob > 8;
    for (let k = 0; k < 2; k++) {
      const side = k ? -1 : 1, ex = fx + side * 10 * s + gx * 0.3, ey = fy + 3 * s;
      if (this.blinking(sc)) c.line(ex - 6 * s, ey + 1 * s, ex + 6 * s, ey + 1 * s, 2 * s, ink);
      else {
        c.ellipse(ex, ey, 6.2 * s, 7.6 * s, ink);
        c.ellipse(ex, ey, 5.2 * s, 6.6 * s, 0xffff);
        c.ellipse(ex + gx, ey + 0.8 * s, 4.2 * s, 5.8 * s, C.visor);
        c.ellipse(ex + gx, ey - 1.5 * s, 4 * s, 3 * s, mix(C.visor, ink, 110));
        c.ellipse(ex + gx, ey + 1 * s, 1.9 * s, 2.8 * s, ink);
        c.disc(ex + gx - 1.8 * s, ey - 2.2 * s, 1.6 * s, 0xffff);
        c.disc(ex + gx + 1.6 * s, ey + 2.4 * s, 0.8 * s, 0xffff);
        c.line(ex - 6.5 * s, ey - 6.5 * s, ex + 6.5 * s, ey - 6.5 * s - side * 1 * s, 2.2 * s, ink);
      }
      const inner = ex - side * 5 * s, outer = ex + side * 5 * s, by = ey - 11 * s;
      c.line(inner, by + (det ? 2.5 : 0) * s, outer, by - (det ? 1 : 0.5) * s, 1.8 * s, C.city);
      c.ellipse(fx + side * 15 * s, fy + 12 * s, 4.5 * s, 2.2 * s, mix(C.ground, C.glow, 150));
    }
    const mo = inp.voice;
    if (mo > 0.08) {
      c.ellipse(fx, fy + 18 * s, 3.2 * s, (1.2 + mo * 4.5) * s, ink);
      c.ellipse(fx, fy + 18 * s + mo * 1.5 * s, 2.2 * s, (0.6 + mo * 3) * s, C.warn);
    } else c.line(fx - 3 * s, fy + 18 * s, fx + 3 * s, fy + 17.5 * s, 1.4 * s, ink);
    this.animeArms(sc, P, ink, suit, suitSh, C.visor);   // last: a raised hand passes in front of the face
  }

  artComic(sc) {
    const c = this.cv, C = sc.C, ink = C.frame;
    for (let y = 0; y < S; y++) c.hspan(y, 0, S - 1, C.sky1);
    for (let y = 4; y < S; y += 8) {
      const r = 0.5 + 1.6 * y / 240;
      for (let x = ((y >> 3) & 1) ? 4 : 0; x < S; x += 8) c.disc(x, y, r, C.sky0);
    }
    const P = this.poseOf(sc, CX, 240, 1.12), s = P.s;
    c.disc(P.hcx, P.hcy + 10 * s, 62, C.accent);
    this.body(P, 3, ink, ink, ink, ink);
    c.disc(P.hcx, P.hcy, 19 * s + 3, ink);
    const suit = C.suit, shade = mix(C.suit, ink, 110);
    this.body(P, 0, suit, suit, suit, suit);
    c.poly([P.sx, P.rx, P.hx - 26 * s, P.hx], [P.sy + 2 * s, P.ry, P.base, P.base], shade);
    c.disc(P.sx, P.sy + 24 * s, 7.5 * s, ink);
    c.disc(P.sx, P.sy + 24 * s, 6 * s, C.glow);
    for (let k = 0; k < 2; k++) { c.disc(P.hxs[k], P.hy, 7.5 * s, ink); c.disc(P.hxs[k], P.hy, 6 * s, C.accent); }
    c.rect(ifloor(P.sx + sc.sa * 4 * s - 6 * s), ifloor(P.hcy), ifloor(12 * s), ifloor(P.sy - P.hcy + 2), ink);
    c.disc(P.hcx, P.hcy, 19 * s, C.accent);
    c.line(P.hcx, P.hcy - 19 * s, P.hcx, P.hcy - 6 * s, 5 * s, C.warn);
    const vx = P.hcx + sc.sa * 8 * s, vy = P.hcy + 1 * s;
    c.ellipse(vx, vy, 14.5 * s, 9 * s, ink);
    c.ellipse(vx, vy, 13 * s, 7.5 * s, C.visor);
    c.line(vx - 8 * s, vy - 3 * s, vx - 3 * s, vy - 4.5 * s, 2 * s, C.accent);
    c.ring(CX, CY, 104, 109, ink);
  }

  artPixel(sc) {
    const C = sc.C;
    this.wall(sc);
    this.seat(sc, CX, 240, 1.12);
    this.consoles(sc);
    this.pilot(sc, CX, 240, 1.12, 1);
    this.pilot(sc, CX, 240, 1.12, 0);
    this.pixelate(4, [C.sky0, C.sky1, C.ground, C.hud]);
  }

  artSketch(sc) {
    const c = this.cv, C = sc.C;
    for (let y = 0; y < S; y++)
      for (let x = 0; x < S; x++) {
        const h = hash(u32(y * 241 + x + 7)) & 63;
        c.put(x, y, h < 4 ? C.ground : h < 9 ? mix(C.sky1, C.ground, 90) : C.sky1);
      }
    for (let y = 30; y < S; y += 16) c.hspan(y, 0, S - 1, C.city);
    c.line(40, 0, 40, 240, 1, C.warn);
    const boil = u32(sc.t * 6), pen = C.frame, lite = C.suit;
    const jit = (seed) => (hf(u32(seed + Math.imul(boil, 7919))) - 0.5) * 2;
    const skLine = (x0, y0, x1, y1, seed) => {
      c.line(x0 + jit(seed), y0 + jit(seed + 1), x1 + jit(seed + 2), y1 + jit(seed + 3), 1, pen);
      c.line(x0 + jit(seed + 4) + 0.8, y0 + jit(seed + 5) + 0.6, x1 + jit(seed + 6) + 0.8, y1 + jit(seed + 7) + 0.6, 1, lite);
    };
    const skCircle = (cx, cy, r, seed) => {
      c.ring(cx + jit(seed), cy + jit(seed + 1), r - 0.5, r + 0.5, pen);
      c.ring(cx + 0.9 + jit(seed + 2), cy + 0.7 + jit(seed + 3), r - 0.4, r + 0.4, lite);
    };
    const skLimb = (x0, y0, x1, y1, w, seed) => {
      const dx = x1 - x0, dy = y1 - y0, len = Math.sqrt(dx * dx + dy * dy);
      if (len < 0.01) return;
      const nx = -dy / len * w * 0.5, ny = dx / len * w * 0.5;
      skLine(x0 + nx, y0 + ny, x1 + nx, y1 + ny, seed);
      skLine(x0 - nx, y0 - ny, x1 - nx, y1 - ny, seed + 20);
    };
    const P = this.poseOf(sc, CX, 240, 1.12), s = P.s, sa = sc.sa, b = P.base;
    skLine(CX - 40 * s, b - 108 * s, CX - 48 * s, b, 100);
    skLine(CX + 40 * s, b - 108 * s, CX + 48 * s, b, 110);
    skLine(CX - 40 * s, b - 108 * s, CX + 40 * s, b - 108 * s, 120);
    skCircle(CX - 16 * s, b - 117 * s, 11 * s, 130);
    skCircle(CX + 16 * s, b - 117 * s, 11 * s, 140);
    skLine(P.lx, P.ly, P.rx, P.ry, 200);
    skLine(P.lx, P.ly, P.hx + 26 * s, b, 210);
    skLine(P.rx, P.ry, P.hx - 26 * s, b, 220);
    for (let k = 0; k < 6; k++) {
      const x0 = P.rx + 4 * s + k * 4 * s, y0 = P.ry + 10 * s + k * 2 * s;
      c.line(x0, y0, x0 - 6 * s, y0 + 14 * s, 1, lite);
    }
    const sxs = [P.lx, P.rx], sys = [P.ly, P.ry];
    for (let k = 0; k < 2; k++) {
      skLimb(sxs[k], sys[k], P.ex[k], P.ey[k], 11 * s, 300 + k * 50);
      skLimb(P.ex[k], P.ey[k], P.hxs[k], P.hy, 9 * s, 400 + k * 50);
      skCircle(sxs[k], sys[k], 7 * s, 500 + k * 10);
      skCircle(P.hxs[k], P.hy, 6 * s, 520 + k * 10);
    }
    const nx = P.sx + sa * 4 * s;
    skLine(nx - 6 * s, P.hcy + 14 * s, nx - 6 * s, P.sy, 600);
    skLine(nx + 6 * s, P.hcy + 14 * s, nx + 6 * s, P.sy, 610);
    const vx = P.hcx + sa * 8 * s, vy = P.hcy + 1 * s;
    c.ellipse(vx + 1.5 * s, vy + 1 * s, 13 * s, 8 * s, C.accent);
    skCircle(P.hcx, P.hcy, 19 * s, 700);
    for (let k = 0; k < 8; k++) {
      const a0 = k * 0.7854, a1 = a0 + 0.7854;
      skLine(vx + Math.cos(a0) * 13 * s, vy + Math.sin(a0) * 8 * s, vx + Math.cos(a1) * 13 * s, vy + Math.sin(a1) * 8 * s, 800 + k * 9);
    }
  }

  artPortrait(sc) {
    const c = this.cv, C = sc.C, inp = sc.inp, sa = sc.sa, v = inp.voice;
    this.gradient(C.sky0, C.sky1);
    const P = this.poseOf(sc, CX, 275, 1.5), s = P.s;
    this.seatShape(CX, P.base, s, mix(C.sky1, C.frame, 120), mix(C.sky0, C.frame, 60));
    const suit = C.suit, suitLo = mix(C.suit, C.frame, 120);
    this.body(P, 0, mix(C.suit, C.accent, 40), suitLo, suit, mix(C.suit, C.frame, 90));
    const strap = mix(C.frame, C.hud, 90);
    c.line(P.lx - 6 * s, P.ly + 2 * s, P.hx - 8 * s, P.base, 4 * s, strap);
    c.line(P.rx + 6 * s, P.ry + 2 * s, P.hx + 8 * s, P.base, 4 * s, strap);
    const fx = P.hcx, fy = P.hcy - 6 * s, ox = sa * 6 * s;
    const skin = C.ground, skinD = mix(C.ground, C.frame, 110), skinL = mix(C.ground, C.accent, 120);
    c.polyG([fx - 9 * s, fx + 9 * s, P.sx + 10 * s, P.sx - 10 * s], [fy + 18 * s, fy + 18 * s, P.sy + 2 * s, P.sy + 2 * s],
      mix(C.ground, C.frame, 80), skin, fy + 18 * s, P.sy);
    c.ellipse(P.sx, P.sy - 1 * s, 15 * s, 5 * s, suitLo);
    const hair = C.city, hairD = mix(C.city, C.frame, 120), hairL = mix(C.city, C.accent, 60);
    c.shadeEll(fx, fy - 4 * s, 25 * s, 28 * s, hairD, hair, hairL);
    for (let k = 0; k < 2; k++) c.shadeEll(fx + (k ? -21.5 : 21.5) * s - ox * 0.3, fy + 2 * s, 3.5 * s, 6 * s, skinD, skin, skin);
    c.shadeEll(fx, fy, 20 * s, 25 * s, skinD, skin, skinL);
    c.shadeEll(fx - 4 * s + ox * 0.3, fy - 20 * s, 20 * s, 9 * s, hairD, hair, hairL);
    c.tri(fx + 4 * s, fy - 25 * s, fx + 21 * s, fy - 14 * s, fx + 13 * s, fy - 7 * s, hair);
    const ey = fy - 2 * s, det = inp.bob > 8;
    for (let k = 0; k < 2; k++) {
      const side = k ? -1 : 1, ex = fx + ox + side * 7.5 * s;
      const inner = ex - side * 3 * s, outer = ex + side * 4.5 * s;
      c.line(inner, ey - 6 * s + (det ? 1.2 : 0) * s, outer, ey - 7 * s, 2 * s, hairD);
      if (this.blinking(sc)) { c.line(ex - 4.2 * s, ey, ex + 4.2 * s, ey, 1.4 * s, skinD); continue; }
      c.ellipse(ex, ey, 4.2 * s, 2.4 * s, C.accent);
      c.disc(ex + sa * 1.6 * s, ey, 2.2 * s, C.visor);
      c.disc(ex + sa * 1.6 * s, ey, 1.1 * s, C.frame);
      c.disc(ex + sa * 1.6 * s - 0.8 * s, ey - 0.8 * s, 0.6 * s, C.accent);
      c.line(ex - 4.4 * s, ey - 2.2 * s, ex + 4.4 * s, ey - 2.4 * s, 1.4 * s, mix(C.frame, hair, 60));
    }
    c.line(fx + ox * 1.2, ey + 2 * s, fx + ox * 1.3 - 1.5 * s, ey + 10 * s, 1.4 * s, mix(skin, C.frame, 70));
    c.ellipse(fx + ox * 1.2, ey + 11 * s, 3 * s, 1.3 * s, mix(skin, C.frame, 90));
    for (let k = 0; k < 2; k++) c.ellipse(fx + ox + (k ? -11 : 11) * s, fy + 7 * s, 4 * s, 2 * s, mix(skin, C.glow, 90));
    const mx = fx + ox, my = fy + 14 * s;
    if (v > 0.08) {
      c.ellipse(mx, my, 5.5 * s, (1.6 + v * 4) * s, C.warn);
      c.ellipse(mx, my + 0.3 * s, 4.2 * s, (0.8 + v * 3.4) * s, mix(C.warn, C.frame, 170));
    } else {
      c.ellipse(mx, my, 5.5 * s, 1.5 * s, C.warn);
      c.line(mx - 5 * s, my, mx + 5 * s, my, 1, mix(C.warn, C.frame, 140));
    }
    c.arc(fx, fy - 4 * s, 25 * s, 27.5 * s, 270, 450, mix(C.frame, C.hud, 120));
    c.shadeEll(fx + 23 * s, fy + 2 * s, 4.5 * s, 7 * s, C.frame, mix(C.frame, C.hud, 120), C.hud);
    c.line(fx + 23 * s, fy + 8 * s, mx + 8 * s, my + 2 * s, 1.5 * s, C.frame);
    c.disc(mx + 8 * s, my + 2 * s, 1.8 * s, mix(C.frame, C.hud, 120));
    this.vignette(2);
  }

  artClay(sc) {
    const c = this.cv, C = sc.C, inp = sc.inp, sa = sc.sa, v = inp.voice;
    this.gradient(C.sky1, C.sky0);
    c.ellipse(CX + inp.sway * 1.3, 234, 70, 14, mix(C.sky0, C.frame, 50));
    const P = this.poseOf(sc, CX, 265, 1.3), s = P.s;
    const suit = C.suit, suitD = mix(C.suit, C.frame, 140), suitL = mix(C.suit, C.accent, 110);
    const skin = C.ground, skinD = mix(C.ground, C.frame, 100), skinL = mix(C.ground, C.accent, 130);
    for (let k = 0; k < 2; k++) {
      const sxk = k ? P.rx : P.lx, syk = k ? P.ry : P.ly;
      c.line(sxk, syk, P.ex[k], P.ey[k], 13 * s, suitD);
      c.line(P.ex[k], P.ey[k], P.hxs[k], P.hy, 11 * s, suitD);
      c.shadeDisc(P.hxs[k], P.hy, 7 * s, skinD, skin, skinL);
    }
    c.shadeEll(0.5 * (P.sx + P.hx), P.sy + 30 * s, 32 * s, 40 * s, suitD, suit, suitL);
    for (let k = 0; k < 2; k++) c.shadeDisc(k ? P.rx : P.lx, k ? P.ry : P.ly, 9 * s, suitD, suit, suitL);
    const hx = P.hcx, hy = P.hcy - 12 * s, hr = 30 * s, ox = sa * 7 * s;
    c.arc(hx, hy, hr + 1, hr + 5 * s, 270, 450, C.visor);
    for (let k = 0; k < 2; k++) c.shadeDisc(hx + (k ? -29 : 29) * s, hy + 2 * s, 7 * s, C.frame, C.visor, mix(C.visor, C.accent, 120));
    c.shadeDisc(hx, hy, hr, skinD, skin, skinL);
    const hair = C.city, hairD = mix(C.city, C.frame, 120), hairL = mix(C.city, C.accent, 70);
    c.shadeEll(hx - 2 * s + ox * 0.2, hy - 18 * s, 27 * s, 14 * s, hairD, hair, hairL);
    c.shadeDisc(hx + 6 * s, hy - 30 * s, 6 * s, hairD, hair, hairL);
    for (let k = 0; k < 2; k++) {
      const side = k ? -1 : 1, ex = hx + ox + side * 11 * s, ey = hy + 2 * s;
      if (this.blinking(sc)) { c.ellipse(ex, ey + 1.5 * s, 6 * s, 1.2 * s, C.frame); continue; }
      c.shadeDisc(ex, ey, 6.5 * s, mix(C.accent, C.frame, 40), C.accent, C.accent);
      c.shadeDisc(ex + sa * 2 * s, ey + 0.5 * s, 4 * s, C.frame, C.visor, mix(C.visor, C.accent, 90));
      c.disc(ex + sa * 2 * s - 1.5 * s, ey - 1.6 * s, 1.3 * s, C.accent);
      c.disc(ex + sa * 2 * s + 1.4 * s, ey + 1.4 * s, 0.6 * s, C.accent);
      c.ellipse(hx + ox + side * 17 * s, hy + 11 * s, 5 * s, 3 * s, mix(skin, C.glow, 170));
    }
    c.shadeDisc(hx + ox * 1.2, hy + 8 * s, 2.5 * s, skinD, skin, skinL);
    if (v > 0.08) c.shadeEll(hx + ox, hy + 16 * s, 4.5 * s, (1.5 + v * 4) * s, C.frame, mix(C.warn, C.frame, 120), C.warn);
    else c.arc(hx + ox, hy + 10 * s, 6 * s, 7.2 * s, 120, 240, C.frame);
  }

  textC(cx, y, s, col) { this.cv.text(this.font, cx - s.length * 4, y, s, col); }

  estop(sc) {   // the one overlay: safety
    if (sc.inp.flags & F_ESTOP && (Math.trunc(sc.t * 4) & 1)) { this.cv.rect(0, 104, S, 32, sc.C.warn); this.textC(CX, 116, "E-STOP", sc.C.frame); }
  }

  post(sc) {   // the chest window from outside: riveted bezel, black outside the round panel
    const c = this.cv, C = sc.C;
    c.ring(CX, CY, 111, 120, mix(C.frame, C.hud, 40));
    c.ring(CX, CY, 110, 111, mix(C.frame, C.accent, 110));
    for (let k = 0; k < 12; k++) {
      const a = k * 30 * D2R + 0.26;
      c.disc(CX + Math.sin(a) * 115.5, CY - Math.cos(a) * 115.5, 1.8, mix(C.frame, C.accent, 120));
    }
    for (let y = 0; y < S; y++) {
      const dy = y + 0.5 - CY, d2 = 120 * 120 - dy * dy, xin = d2 > 0 ? ifloor(Math.sqrt(d2)) : 0;
      c.hspan(y, 0, CX - xin - 1, 0);
      c.hspan(y, CX + xin, S - 1, 0);
    }
  }
}

// ---------------------------------------------------------------------------------------------------- channels
// Mirror of demo_q_to_channels (q in DEGREES here, as the studio results carry them).
export function channelsFromQ(cfg, jointNames, home, qDeg) {
  const idx = Object.fromEntries(jointNames.map((n, i) => [n, i]));
  const [jy, sy] = cfg.mapping.yaw[0], [js, ss] = cfg.mapping.sway[0];
  const yaw = (qDeg[idx[jy]] - home[idx[jy]] * 180 / Math.PI) / sy;
  const sway = (qDeg[idx[js]] - home[idx[js]] * 180 / Math.PI) / ss;
  const b0 = idx[cfg.mapping.bob[0]], b2 = idx[cfg.mapping.bob[2]];
  const d = 0.5 * ((qDeg[b0] - home[b0] * 180 / Math.PI) + (qDeg[b2] - home[b2] * 180 / Math.PI)) * Math.PI / 180;
  const rows = cfg.bob_table.rows, step = cfg.bob_table.step_mm;
  let mm = 0;
  if (d < 0) {
    let i = 0;
    while (i + 1 < rows.length && rows[i + 1][0] > d) i++;
    mm = i + 1 >= rows.length ? (rows.length - 1) * step : (i + (d - rows[i][0]) / (rows[i + 1][0] - rows[i][0])) * step;
  }
  return { yaw, sway, bob: mm };
}
