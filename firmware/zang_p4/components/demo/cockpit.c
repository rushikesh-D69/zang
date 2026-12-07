/*
 * cockpit.c - see cockpit.h. Everything is drawn with a handful of primitives (span, disc, ring, arc, convex polygon,
 * thick line, 8x8 text) in a fixed order, so the JS mirror (studio/web/cockpit.js) produces the same picture.
 * Conventions: panel 240 x 240, y down. The panel is the robot's chest window seen from OUTSIDE: the pilot faces the
 * viewer, so the robot's left is the viewer's right. Heading = -yaw (compass degrees, clockwise).
 */
#include "cockpit.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "font8x8_tr.h"

#define S   240
#define CX  120.0f
#define CY  120.0f
#define D2R 0.017453292f

// ---------------------------------------------------------------------------------------------------- primitives
uint32_t cockpit_hash(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

static float hf(uint32_t x) // 0..1
{
    return (float)(cockpit_hash(x) & 0xFFFFu) / 65535.0f;
}

static int ifloor(float x)
{
    return (int)floorf(x);
}

static int iceil(float x)
{
    return (int)ceilf(x);
}

static int tq(float t) // 0..1 -> 0..256
{
    int v = ifloor(t * 256.0f);
    return v < 0 ? 0 : v > 256 ? 256 : v;
}

static uint16_t mix(uint16_t a, uint16_t b, int t) // t 0..256: 0 = a, 256 = b
{
    int r = (a >> 11) & 31, g = (a >> 5) & 63, bl = a & 31;
    int r2 = (b >> 11) & 31, g2 = (b >> 5) & 63, b2 = b & 31;
    r += ((r2 - r) * t) >> 8;
    g += ((g2 - g) * t) >> 8;
    bl += ((b2 - bl) * t) >> 8;
    return (uint16_t)((r << 11) | (g << 5) | bl);
}

static void put(canvas_t *c, int x, int y, uint16_t col)
{
    if (x >= 0 && x < S && y >= 0 && y < S) c->px[y * c->w + x] = rgb565_swap(col);
}

static uint16_t get(const canvas_t *c, int x, int y)
{
    return rgb565_swap(c->px[y * c->w + x]);
}

static void hspan(canvas_t *c, int y, int x0, int x1, uint16_t col)
{
    if (y < 0 || y >= S) return;
    if (x0 < 0) x0 = 0;
    if (x1 > S - 1) x1 = S - 1;
    uint16_t v = rgb565_swap(col);
    uint16_t *row = c->px + y * c->w;
    for (int x = x0; x <= x1; x++)
        row[x] = v;
}

static void rect(canvas_t *c, int x, int y, int w, int h, uint16_t col)
{
    for (int j = y; j < y + h; j++)
        hspan(c, j, x, x + w - 1, col);
}

static void disc(canvas_t *c, float cx, float cy, float r, uint16_t col)
{
    for (int y = ifloor(cy - r); y <= ifloor(cy + r); y++)
    {
        float dy = (float)y + 0.5f - cy, d2 = r * r - dy * dy;
        if (d2 < 0.0f) continue;
        float dx = sqrtf(d2);
        hspan(c, y, iceil(cx - dx - 0.5f), ifloor(cx + dx - 0.5f), col);
    }
}

static void ring(canvas_t *c, float cx, float cy, float r0, float r1, uint16_t col)
{
    for (int y = ifloor(cy - r1); y <= ifloor(cy + r1); y++)
    {
        float dy = (float)y + 0.5f - cy, o2 = r1 * r1 - dy * dy;
        if (o2 < 0.0f) continue;
        float o = sqrtf(o2), i2 = r0 * r0 - dy * dy;
        if (i2 <= 0.0f)
        {
            hspan(c, y, iceil(cx - o - 0.5f), ifloor(cx + o - 0.5f), col);
            continue;
        }
        float in = sqrtf(i2);
        hspan(c, y, iceil(cx - o - 0.5f), ifloor(cx - in - 0.5f), col);
        hspan(c, y, iceil(cx + in - 0.5f), ifloor(cx + o - 0.5f), col);
    }
}

/* Annulus sector, angles in degrees from 12 o'clock, clockwise, a0 <= a1 (a1 may pass 360). */
static void arc(canvas_t *c, float cx, float cy, float r0, float r1, float a0, float a1, uint16_t col)
{
    float span = a1 - a0;
    for (int y = ifloor(cy - r1); y <= ifloor(cy + r1); y++)
    {
        float dy = (float)y + 0.5f - cy;
        for (int x = ifloor(cx - r1); x <= ifloor(cx + r1); x++)
        {
            float dx = (float)x + 0.5f - cx, d2 = dx * dx + dy * dy;
            if (d2 < r0 * r0 || d2 > r1 * r1) continue;
            float a = atan2f(dx, -dy) / D2R;
            float rel = fmodf(a - a0 + 720.0f, 360.0f);
            if (rel <= span) put(c, x, y, col);
        }
    }
}

/* Convex polygon, pixel-centre sampling. */
static void poly(canvas_t *c, const float *xs, const float *ys, int n, uint16_t col)
{
    float y0 = ys[0], y1 = ys[0];
    for (int i = 1; i < n; i++)
    {
        if (ys[i] < y0) y0 = ys[i];
        if (ys[i] > y1) y1 = ys[i];
    }
    for (int y = iceil(y0 - 0.5f); y <= ifloor(y1 - 0.5f); y++)
    {
        float yc = (float)y + 0.5f, xl = 1e9f, xr = -1e9f;
        for (int i = 0; i < n; i++)
        {
            int j = (i + 1) % n;
            float ya = ys[i], yb = ys[j];
            if ((ya <= yc && yb > yc) || (yb <= yc && ya > yc))
            {
                float x = xs[i] + (yc - ya) * (xs[j] - xs[i]) / (yb - ya);
                if (x < xl) xl = x;
                if (x > xr) xr = x;
            }
        }
        if (xl <= xr) hspan(c, y, iceil(xl - 0.5f), ifloor(xr - 0.5f), col);
    }
}

static void line(canvas_t *c, float x0, float y0, float x1, float y1, float w, uint16_t col)
{
    float dx = x1 - x0, dy = y1 - y0, len = sqrtf(dx * dx + dy * dy);
    if (w <= 1.0f || len < 0.01f)
    {
        int n = ifloor(fmaxf(fabsf(dx), fabsf(dy))) + 1;
        for (int i = 0; i <= n; i++)
        {
            float t = (float)i / (float)n;
            put(c, ifloor(x0 + dx * t), ifloor(y0 + dy * t), col);
        }
        return;
    }
    float nx = -dy / len * w * 0.5f, ny = dx / len * w * 0.5f;
    float xs[4] = {x0 + nx, x1 + nx, x1 - nx, x0 - nx};
    float ys[4] = {y0 + ny, y1 + ny, y1 - ny, y0 - ny};
    poly(c, xs, ys, 4, col);
}

static void text(canvas_t *c, int x, int y, const char *s, uint16_t col)
{
    for (; *s; s++, x += 8)
    {
        unsigned ch = (unsigned char)*s;
        if (ch > 127) ch = '?';
        for (int cx = 0; cx < 8; cx++)
        {
            uint8_t bits = font8x8_tr[ch][cx];
            for (int cy = 0; cy < 8; cy++)
                if ((bits >> cy) & 1) put(c, x + cx, y + cy, col);
        }
    }
}

static void text_c(canvas_t *c, int cx, int y, const char *s, uint16_t col)
{
    text(c, cx - (int)strlen(s) * 4, y, s, col);
}

// ---------------------------------------------------------------------------------------------------- scene
/* The viewer stands in front of the robot and looks through the chest window into the cockpit: the pilot faces out,
 * so the robot's left is the viewer's RIGHT. Order: back wall, (rear window), seat, consoles, pilot,
 * bezel. No overlays: the human is the subject. */
typedef struct
{
    const demo_style_t *st;
    const cockpit_in_t *in;
    float heading, sa, ca; // heading deg (= -yaw), sin/cos of the pilot's (exaggerated) torso turn
    float t;               // seconds
} scene_t;

#define COL(k) (sc->st->c[CC_##k])

static void wall(canvas_t *c, const scene_t *sc)
{
    for (int y = 0; y < S; y++)
        hspan(c, y, 0, S - 1, mix(COL(SKY0), COL(SKY1), tq((float)y / 240.0f)));
    uint16_t pl = mix(COL(SKY1), COL(FRAME), 140), edge = mix(COL(FRAME), COL(HUD), 70);
    for (int k = 0; k < 4; k++)
        line(c, 30.0f + (float)k * 60.0f, 0.0f, 30.0f + (float)k * 60.0f, 240.0f, 3.0f, pl);
    hspan(c, 52, 0, S - 1, pl);
    hspan(c, 53, 0, S - 1, edge);
    for (int k = 0; k < 2; k++) // two wall monitors with a heading strip
    {
        int x = k ? 176 : 34, y = 66;
        rect(c, x - 1, y - 1, 32, 22, edge);
        rect(c, x, y, 30, 20, COL(FRAME));
        int off = ifloor(fmodf(sc->heading * 1.5f, 6.0f) + 6.0f) % 6;
        for (int u = x + off; u < x + 30; u += 6)
            rect(c, u, y + 12, 1, 6, COL(HUD));
        hspan(c, y + 6, x + 2, x + 27, mix(COL(FRAME), COL(GLOW), 140));
    }
    for (int k = 0; k < 8; k++) // ceiling lights
    {
        bool on = (cockpit_hash((uint32_t)k * 17u + (uint32_t)(sc->t * 1.5f)) % 3u) != 0;
        disc(c, 36.0f + (float)k * 24.0f, 40.0f, 2.0f, on ? COL(GLOW) : edge);
    }
}

static void grid(canvas_t *c, const scene_t *sc)
{
    uint16_t g = mix(COL(SKY0), COL(CITY), 150);
    for (int x = 0; x < S; x += 24)
        for (int y = 0; y < S; y++)
            put(c, x, y, g);
    for (int y = 6; y < S; y += 24)
        hspan(c, y, 0, S - 1, g);
}

/* fx stars: the cockpit's rear window, showing the night behind the robot (it scrolls when the torso turns). */
static void rear_window(canvas_t *c, const scene_t *sc)
{
    rect(c, 64, 58, 112, 34, mix(COL(FRAME), COL(HUD), 60));
    rect(c, 66, 60, 108, 30, COL(SKY0));
    for (uint32_t i = 0; i < 26; i++)
    {
        float x = 66.0f + fmodf(hf(i + 40u) * 108.0f + sc->heading * 1.5f + 1080.0f, 108.0f);
        int tw = (int)(cockpit_hash(i * 7u + (uint32_t)(sc->t * 3.0f)) & 3u);
        put(c, ifloor(x), 61 + ifloor(hf(i + 70u) * 18.0f),
            tw ? mix(COL(SKY1), COL(ACCENT), 120 + tw * 40) : COL(ACCENT));
    }
    for (uint32_t i = 0; i < 12; i++) // far skyline at the bottom of the window
    {
        float x = 66.0f + fmodf(hf(i + 90u) * 108.0f + sc->heading * 1.5f + 1080.0f, 108.0f);
        int h = 3 + ifloor(hf(i + 110u) * 8.0f), w = 3 + ifloor(hf(i + 130u) * 6.0f);
        int x0 = ifloor(x), x1 = x0 + w > 173 ? 173 : x0 + w;
        for (int y = 90 - h; y < 90; y++)
            hspan(c, y, x0, x1, COL(CITY));
    }
}

static void seat(canvas_t *c, const scene_t *sc, float cx, float base, float s)
{
    uint16_t shell = mix(COL(FRAME), COL(SUIT), 90), edge = mix(COL(FRAME), COL(HUD), 80);
    float xs[4] = {cx - 40.0f * s, cx + 40.0f * s, cx + 48.0f * s, cx - 48.0f * s};
    float ys[4] = {base - 108.0f * s, base - 108.0f * s, base, base};
    poly(c, xs, ys, 4, shell);
    line(c, xs[0], ys[0], xs[3], ys[3], 1.0f, edge);
    line(c, xs[1], ys[1], xs[2], ys[2], 1.0f, edge);
    rect(c, ifloor(cx - 16.0f * s), ifloor(base - 128.0f * s), ifloor(32.0f * s), ifloor(22.0f * s), shell); // headrest
    disc(c, cx - 16.0f * s, base - 117.0f * s, 11.0f * s, shell);
    disc(c, cx + 16.0f * s, base - 117.0f * s, 11.0f * s, shell);
}

/* Control pods in front of the pilot (their backs face us), the pilot's hands rest on their sticks. */
static void consoles(canvas_t *c, const scene_t *sc)
{
    uint16_t pod = mix(COL(FRAME), COL(SUIT), 40), edge = mix(COL(FRAME), COL(HUD), 90);
    for (int k = 0; k < 2; k++)
    {
        float m = k ? -1.0f : 1.0f, o = k ? 240.0f : 0.0f; // mirror for the right pod
        float xs[4] = {o, o + m * 64.0f, o + m * 80.0f, o};
        float ys[4] = {204.0f, 212.0f, 240.0f, 240.0f};
        poly(c, xs, ys, 4, pod);
        line(c, xs[0], ys[0], xs[1], ys[1], 1.0f, edge);
        for (int j = 0; j < 3; j++)
        {
            bool on = (cockpit_hash((uint32_t)(j + k * 5) * 31u + (uint32_t)(sc->t * 2.0f)) & 1u) != 0;
            disc(c, o + m * (14.0f + (float)j * 14.0f), 220.0f + (float)j * 1.5f, 1.8f,
                 on ? (j == 2 ? COL(WARN) : COL(GLOW)) : edge);
        }
    }
}

/* One pilot facing the viewer. cx = screen centre of the hips, base = hip height, s = scale. outline = 1 draws the
 * silhouette grown by 2 px in the rim colour (called first, so the pilot stands out from the seat and the wall). */
static void pilot(canvas_t *c, const scene_t *sc, float cx, float base, float s, int outline)
{
    const float g = outline ? 2.0f : 0.0f;
    const uint16_t rim = mix(COL(FRAME), COL(GLOW), 110);
#define O(col) (outline ? rim : (col))
    const cockpit_in_t *in = sc->in;
    float sa = sc->sa, ca = sc->ca, v = in->voice;
    float drop = in->bob * 1.2f * s;
    float hx = cx + in->sway * 1.0f * s; // robot's left = viewer's right
    float sx = hx + in->sway * 1.6f * s; // shoulders lean further than the hips
    float sy = base - 82.0f * s + drop;
    float W = 36.0f * s, lift = -W * sa * 0.25f, tilt = in->sway * 0.5f * s;
    float lx = sx + W * ca, ly = sy + lift - tilt; // robot-left shoulder (viewer's right)
    float rx = sx - W * ca, ry = sy - lift + tilt;
    uint16_t suit = COL(SUIT), suit_hi = mix(COL(SUIT), COL(ACCENT), 50), suit_lo = mix(COL(SUIT), COL(FRAME), 110);
    float hy = sy + 46.0f * s; // hands on the sticks
    float hlx = cx + 66.0f * s + sa * 6.0f * s, hrx = cx - 66.0f * s + sa * 6.0f * s;
    if (!outline)
    {
        line(c, hlx, hy, hlx, hy + 40.0f * s, 5.0f * s, mix(COL(FRAME), COL(HUD), 50));
        line(c, hrx, hy, hrx, hy + 40.0f * s, 5.0f * s, mix(COL(FRAME), COL(HUD), 50));
    }
    float wx = 26.0f * s;
    float txs[4] = {lx + g, rx - g, hx - (wx + g), hx + (wx + g)};
    float tys[4] = {ly - g, ry - g, base, base};
    poly(c, txs, tys, 4, O(suit));
    if (!outline)
    {
        line(c, lx - 6.0f * s, ly + 2.0f * s, hx - 10.0f * s, base, 3.0f * s, suit_lo); // harness straps
        line(c, rx + 6.0f * s, ry + 2.0f * s, hx + 10.0f * s, base, 3.0f * s, suit_lo);
        float r = 6.0f * s + v * 4.0f * s; // chest light pulses with the voice
        disc(c, sx, sy + 26.0f * s, r + 2.0f * s, suit_lo);
        disc(c, sx, sy + 26.0f * s, r, mix(COL(GLOW), COL(ACCENT), tq(v)));
    }
    float ex[2] = {lx + 14.0f * s, rx - 14.0f * s};
    float ey[2] = {ly + 28.0f * s, ry + 28.0f * s};
    float hxs[2] = {hlx, hrx}, sxs[2] = {lx, rx}, sys[2] = {ly, ry};
    for (int k = 0; k < 2; k++)
    {
        line(c, sxs[k], sys[k], ex[k], ey[k], 11.0f * s + 2.0f * g, O(suit_hi));
        line(c, ex[k], ey[k], hxs[k], hy, 9.0f * s + 2.0f * g, O(suit));
        disc(c, sxs[k], sys[k], 7.0f * s + g, O(suit_hi));                // shoulder pads
        disc(c, ex[k], ey[k], 4.5f * s + g, O(suit_hi));                  // elbows
        if (!outline) ring(c, hxs[k], hy, 4.0f * s, 7.0f * s, COL(GLOW)); // control cuffs
    }
    float nx = sx + sa * 4.0f * s;
    float hcx = sx + sa * 7.0f * s, hcy = sy - 22.0f * s - v * 1.5f * s;
    rect(c, ifloor(nx - 6.0f * s - g), ifloor(hcy), ifloor(12.0f * s + 2.0f * g), ifloor(sy - hcy + 2.0f), O(suit_lo));
    disc(c, hcx, hcy, 19.0f * s + g, O(suit_hi));
#undef O
    if (outline) return;
    float vx = hcx + sa * 8.0f * s, vy = hcy - 1.0f * s; // the visor turns with the torso
    float xs[4] = {vx - 14.0f * s, vx + 14.0f * s, vx + 12.0f * s, vx - 12.0f * s};
    float ys[4] = {vy - 6.0f * s, vy - 6.0f * s, vy + 7.0f * s, vy + 7.0f * s};
    poly(c, xs, ys, 4, mix(COL(FRAME), COL(VISOR), 90));
    line(c, vx - 10.0f * s, vy - 4.0f * s, vx - 2.0f * s, vy - 4.0f * s, 1.0f, COL(ACCENT)); // reflection
    for (int k = 0; k < 5; k++) // speech waveform on the visor
    {
        float a = in->voice * (0.3f + 0.7f * hf((uint32_t)k * 13u + (uint32_t)(sc->t * 14.0f))) * 5.0f * s + 0.5f;
        line(c, vx - 6.0f * s + (float)k * 3.0f * s, vy + 1.5f * s - a, vx - 6.0f * s + (float)k * 3.0f * s,
             vy + 1.5f * s + a, 1.0f, COL(VISOR));
    }
    bool lamp = v > 0.15f || ((cockpit_hash((uint32_t)(sc->t * 1.2f) + 77u) & 3u) == 0);
    disc(c, hcx, hcy - 19.0f * s, 2.5f * s, lamp ? COL(GLOW) : suit_lo); // comms lamp
}

static void link_beam(canvas_t *c, const scene_t *sc, float x0, float x1, float y)
{
    float p = 0.5f + 0.5f * sinf(sc->t * 4.0f);
    line(c, x0, y, x1, y, 2.0f, mix(COL(GLOW), COL(ACCENT), tq(p)));
    for (int k = 0; k < 3; k++)
    {
        float f = fmodf(sc->t * 0.8f + (float)k / 3.0f, 1.0f);
        disc(c, x0 + (x1 - x0) * f, y, 2.0f, COL(ACCENT));
    }
}

/* The sci-fi cockpit look (art cockpit): wall, seat(s), consoles, pilot(s), per view / pilot count. */
static void art_cockpit(canvas_t *c, const scene_t *p)
{
    const demo_style_t *style = p->st;
    const cockpit_in_t *in = p->in;
    wall(c, p);
    if (style->fx == COCKPIT_FX_GRID) grid(c, p);
    if (style->fx == COCKPIT_FX_STARS) rear_window(c, p);
    // framing: window = waist-up, wide = whole seat and the consoles, close = helmet close-up
    float s = 1.12f, base = 240.0f;
    if (style->view == COCKPIT_VIEW_WIDE) s = 0.85f, base = 226.0f;
    if (style->view == COCKPIT_VIEW_CLOSE) s = 1.6f, base = 310.0f;
    if (style->pilots == 2)
    {
        s = style->view == COCKPIT_VIEW_CLOSE ? 0.95f : 0.72f;
        base = style->view == COCKPIT_VIEW_CLOSE ? 270.0f : 224.0f;
        seat(c, p, CX - 50.0f, base, s);
        seat(c, p, CX + 50.0f, base, s);
        if (style->view != COCKPIT_VIEW_CLOSE) consoles(c, p);
        float hy = base - 82.0f * s + in->bob * 1.2f * s - 22.0f * s;
        link_beam(c, p, CX - 50.0f, CX + 50.0f, hy);
        for (int o = 1; o >= 0; o--)
        {
            pilot(c, p, CX - 50.0f, base, s, o);
            pilot(c, p, CX + 50.0f, base, s, o);
        }
    }
    else
    {
        seat(c, p, CX, base, s);
        if (style->view != COCKPIT_VIEW_CLOSE) consoles(c, p);
        pilot(c, p, CX, base, s, 1);
        pilot(c, p, CX, base, s, 0);
    }
}

// ---------------------------------------------------------------------------------------------------- art styles
/* The same pilot drawn in other techniques (demo.json "art"). The human is the subject: no overlays. */
typedef struct
{
    float s, base, hx, sx, sy, lx, ly, rx, ry, ex[2], ey[2], hxs[2], hy, hcx, hcy;
} pose_t;

static void pose_of(const scene_t *sc, float cx, float base, float s, pose_t *P)
{
    const cockpit_in_t *in = sc->in;
    float sa = sc->sa, ca = sc->ca;
    P->s = s;
    P->base = base;
    P->hx = cx + in->sway * s;
    P->sx = P->hx + in->sway * 1.6f * s;
    P->sy = base - 82.0f * s + in->bob * 1.2f * s;
    float W = 36.0f * s, lift = -W * sa * 0.25f, tilt = in->sway * 0.5f * s;
    P->lx = P->sx + W * ca;
    P->ly = P->sy + lift - tilt;
    P->rx = P->sx - W * ca;
    P->ry = P->sy - lift + tilt;
    P->hy = P->sy + 46.0f * s;
    P->hxs[0] = cx + 66.0f * s + sa * 6.0f * s;
    P->hxs[1] = cx - 66.0f * s + sa * 6.0f * s;
    P->ex[0] = P->lx + 14.0f * s;
    P->ex[1] = P->rx - 14.0f * s;
    P->ey[0] = P->ly + 28.0f * s;
    P->ey[1] = P->ry + 28.0f * s;
    P->hcx = P->sx + sa * 7.0f * s;
    P->hcy = P->sy - 22.0f * s - in->voice * 1.5f * s;
}

/* Convex polygon with a vertical gradient top (at y = ya) -> bot (at y = yb). */
static void poly_g(canvas_t *c, const float *xs, const float *ys, int n, uint16_t top, uint16_t bot, float ya, float yb)
{
    float y0 = ys[0], y1 = ys[0];
    for (int i = 1; i < n; i++)
    {
        if (ys[i] < y0) y0 = ys[i];
        if (ys[i] > y1) y1 = ys[i];
    }
    for (int y = iceil(y0 - 0.5f); y <= ifloor(y1 - 0.5f); y++)
    {
        float yc = (float)y + 0.5f, xl = 1e9f, xr = -1e9f;
        for (int i = 0; i < n; i++)
        {
            int j = (i + 1) % n;
            float ya_ = ys[i], yb_ = ys[j];
            if ((ya_ <= yc && yb_ > yc) || (yb_ <= yc && ya_ > yc))
            {
                float x = xs[i] + (yc - ya_) * (xs[j] - xs[i]) / (yb_ - ya_);
                if (x < xl) xl = x;
                if (x > xr) xr = x;
            }
        }
        if (xl <= xr) hspan(c, y, iceil(xl - 0.5f), ifloor(xr - 0.5f), mix(top, bot, tq((yc - ya) / (yb - ya))));
    }
}

static void ellipse(canvas_t *c, float cx, float cy, float rx, float ry, uint16_t col)
{
    for (int y = ifloor(cy - ry); y <= ifloor(cy + ry); y++)
    {
        float dy = ((float)y + 0.5f - cy) / ry, k = 1.0f - dy * dy;
        if (k < 0.0f) continue;
        float dx = rx * sqrtf(k);
        hspan(c, y, iceil(cx - dx - 0.5f), ifloor(cx + dx - 0.5f), col);
    }
}

/* Lit ellipsoid (light from the upper left): dark -> base -> light. */
static void shade_ell(canvas_t *c, float cx, float cy, float rx, float ry, uint16_t dark, uint16_t base, uint16_t light)
{
    for (int y = ifloor(cy - ry); y <= ifloor(cy + ry); y++)
    {
        float ny = ((float)y + 0.5f - cy) / ry;
        for (int x = ifloor(cx - rx); x <= ifloor(cx + rx); x++)
        {
            float nx = ((float)x + 0.5f - cx) / rx, q = 1.0f - nx * nx - ny * ny;
            if (q < 0.0f) continue;
            float d = -0.48f * nx - 0.56f * ny + 0.675f * sqrtf(q);
            put(c, x, y, d < 0.35f ? mix(dark, base, tq(d / 0.35f)) : mix(base, light, tq((d - 0.35f) / 0.65f)));
        }
    }
}

static void shade_disc(canvas_t *c, float cx, float cy, float r, uint16_t dark, uint16_t base, uint16_t light)
{
    shade_ell(c, cx, cy, r, r, dark, base, light);
}

static void tri(canvas_t *c, float x0, float y0, float x1, float y1, float x2, float y2, uint16_t col)
{
    float xs[3] = {x0, x1, x2}, ys[3] = {y0, y1, y2};
    poly(c, xs, ys, 3, col);
}

/* Torso + arms + shoulder / elbow joints, grown by g (outline pass). */
static void torso(canvas_t *c, const pose_t *P, float g, uint16_t top, uint16_t bot)
{
    float s = P->s, wx = 26.0f * s;
    float xs[4] = {P->lx + g, P->rx - g, P->hx - (wx + g), P->hx + (wx + g)};
    float ys[4] = {P->ly - g, P->ry - g, P->base, P->base};
    poly_g(c, xs, ys, 4, top, bot, fminf(P->ly, P->ry), P->base);
}

static void body(canvas_t *c, const pose_t *P, float g, uint16_t top, uint16_t bot, uint16_t arm_up, uint16_t arm_lo)
{
    torso(c, P, g, top, bot);
    float s = P->s;
    float sxs[2] = {P->lx, P->rx}, sys[2] = {P->ly, P->ry};
    for (int k = 0; k < 2; k++)
    {
        line(c, sxs[k], sys[k], P->ex[k], P->ey[k], 11.0f * s + 2.0f * g, arm_up);
        line(c, P->ex[k], P->ey[k], P->hxs[k], P->hy, 9.0f * s + 2.0f * g, arm_lo);
        disc(c, sxs[k], sys[k], 7.0f * s + g, arm_up);
        disc(c, P->ex[k], P->ey[k], 4.5f * s + g, arm_up);
    }
}

static void seat_shape(canvas_t *c, float cx, float base, float s, uint16_t top, uint16_t bot)
{
    float xs[4] = {cx - 40.0f * s, cx + 40.0f * s, cx + 48.0f * s, cx - 48.0f * s};
    float ys[4] = {base - 108.0f * s, base - 108.0f * s, base, base};
    poly_g(c, xs, ys, 4, top, bot, base - 128.0f * s, base);
    rect(c, ifloor(cx - 16.0f * s), ifloor(base - 128.0f * s), ifloor(32.0f * s), ifloor(22.0f * s), top);
    disc(c, cx - 16.0f * s, base - 117.0f * s, 11.0f * s, top);
    disc(c, cx + 16.0f * s, base - 117.0f * s, 11.0f * s, top);
}

static void gradient(canvas_t *c, uint16_t top, uint16_t bot)
{
    for (int y = 0; y < S; y++)
        hspan(c, y, 0, S - 1, mix(top, bot, tq((float)y / 240.0f)));
}

static void vignette(canvas_t *c, float strength)
{
    for (int y = 0; y < S; y++)
    {
        float dy = ((float)y + 0.5f - CY) / 120.0f;
        for (int x = 0; x < S; x++)
        {
            float dx = ((float)x + 0.5f - CX) / 120.0f, r2 = dx * dx + dy * dy;
            if (r2 > 0.35f) put(c, x, y, mix(get(c, x, y), 0, tq((r2 - 0.35f) * strength)));
        }
    }
}

static int luma(uint16_t c)
{
    return ((((c >> 11) & 31) * 8) * 77 + (((c >> 5) & 63) * 4) * 150 + ((c & 31) * 8) * 29) >> 8;
}

/* 8-bit look: blocks of `block` px, each the nearest (by brightness) of 4 palette shades. */
static void pixelate(canvas_t *c, int block, const uint16_t pal[4])
{
    int pl[4];
    for (int k = 0; k < 4; k++)
        pl[k] = luma(pal[k]);
    for (int by = 0; by < S; by += block)
        for (int bx = 0; bx < S; bx += block)
        {
            int l = luma(get(c, bx + block / 2, by + block / 2)), best = 0;
            for (int k = 1; k < 4; k++)
                if (abs(l - pl[k]) < abs(l - pl[best])) best = k;
            rect(c, bx, by, block, block, pal[best]);
        }
}

static bool blinking(const scene_t *sc)
{
    return fmodf(sc->t, 3.7f) < 0.13f;
}

// ---- realistic: shaded suit and helmet, reflective visor, harness, mic boom, vignette
static void art_realistic(canvas_t *c, const scene_t *sc)
{
    const float v = sc->in->voice, sa = sc->sa;
    gradient(c, COL(SKY0), COL(SKY1));
    uint16_t panel = mix(COL(SKY1), COL(GROUND), 120), lit = mix(COL(GROUND), COL(ACCENT), 60);
    for (int k = 0; k < 3; k++)
    {
        int x = 18 + k * 70;
        rect(c, x, 30, 64, 78, panel);
        hspan(c, 30, x, x + 63, lit);
    }
    pose_t P;
    pose_of(sc, CX, 240.0f, 1.12f, &P);
    const float s = P.s;
    seat_shape(c, CX, P.base, s, mix(COL(GROUND), COL(FRAME), 60), COL(FRAME));
    uint16_t suit = COL(SUIT), suit_hi = mix(COL(SUIT), COL(ACCENT), 70), suit_lo = mix(COL(SUIT), COL(FRAME), 120);
    body(c, &P, 0.0f, suit_hi, suit_lo, suit, suit_lo);
    for (int k = 0; k < 2; k++) // cylinder highlight along the upper arms
    {
        float sxk = k ? P.rx : P.lx, syk = k ? P.ry : P.ly;
        line(c, sxk - 2.0f * s, syk - 1.0f * s, P.ex[k] - 2.0f * s, P.ey[k] - 1.0f * s, 2.5f * s, suit_hi);
    }
    uint16_t strap = mix(COL(FRAME), COL(CITY), 120);
    line(c, P.lx - 6.0f * s, P.ly + 2.0f * s, P.hx - 8.0f * s, P.base, 4.0f * s, strap);
    line(c, P.rx + 6.0f * s, P.ry + 2.0f * s, P.hx + 8.0f * s, P.base, 4.0f * s, strap);
    rect(c, ifloor(P.sx - 6.0f * s), ifloor(P.sy + 24.0f * s), ifloor(12.0f * s), ifloor(9.0f * s),
         mix(COL(ACCENT), COL(CITY), 100));                          // buckle
    ellipse(c, P.sx, P.sy - 2.0f * s, 16.0f * s, 6.0f * s, suit_lo); // collar
    for (int k = 0; k < 2; k++)
        shade_disc(c, P.hxs[k], P.hy, 6.5f * s, COL(FRAME), mix(COL(FRAME), COL(CITY), 150),
                   mix(COL(CITY), COL(ACCENT), 140));
    rect(c, ifloor(P.sx + sa * 4.0f * s - 6.0f * s), ifloor(P.hcy), ifloor(12.0f * s), ifloor(P.sy - P.hcy + 2.0f),
         suit_lo);
    shade_disc(c, P.hcx, P.hcy, 20.0f * s, COL(FRAME), mix(COL(CITY), COL(ACCENT), 150), COL(ACCENT));
    float vx = P.hcx + sa * 8.0f * s, vy = P.hcy + 2.0f * s;
    ellipse(c, vx, vy, 15.0f * s, 9.5f * s, mix(COL(FRAME), COL(VISOR), 200));
    ellipse(c, vx, vy - 3.0f * s, 12.0f * s, 5.0f * s, mix(COL(VISOR), COL(GLOW), 60));
    line(c, vx - 9.0f * s, vy - 5.0f * s, vx - 2.0f * s, vy - 6.5f * s, 1.5f * s, mix(COL(GLOW), COL(ACCENT), 150));
    line(c, P.hcx - 15.0f * s, P.hcy + 6.0f * s, vx - 6.0f * s, vy + 10.0f * s, 2.0f * s, COL(FRAME)); // mic boom
    disc(c, vx - 6.0f * s, vy + 10.0f * s, 2.0f * s, v > 0.1f ? COL(GLOW) : mix(COL(FRAME), COL(CITY), 150));
    vignette(c, 3.0f);
}

/* Arm k (0 = robot's left = viewer's right) from the joint angles: shoulder, elbow, hand on screen + hand depth.
 * Robot frame (x forward = toward the viewer, y left, z up); upper arm = Ry(pitch) Rx(roll) (0,0,-1), forearm adds
 * the elbow to the roll (same axis on this robot), then the torso turn; screen x = robot y, screen y = -robot z. */
static void arm_fk(const scene_t *sc, const pose_t *P, int k, float pt[3][2], float *depth)
{
    const float *a = sc->in->arm + 3 * k, s = P->s;
    const float sp = sinf(a[0]), cp = cosf(a[0]), len[2] = {33.0f * s, 31.0f * s};
    pt[0][0] = k ? P->rx : P->lx;
    pt[0][1] = k ? P->ry : P->ly;
    for (int j = 0; j < 2; j++)
    {
        const float r = a[1] + (j ? a[2] : 0.0f), sr = sinf(r), cr = cosf(r);
        const float x = -cr * sp, y = sr, z = -cr * cp;
        const float xt = x * sc->ca - y * sc->sa, yt = x * sc->sa + y * sc->ca;
        pt[j + 1][0] = pt[j][0] + yt * len[j];
        pt[j + 1][1] = pt[j][1] - z * len[j];
        if (j) *depth = xt;
    }
}

/* Both arms, ink outline first (g = 2) then colour: upper arm, forearm, shoulder pad, elbow, glove (bigger when it
 * reaches toward the viewer). */
static void anime_arms(canvas_t *c, const scene_t *sc, const pose_t *P, uint16_t ink, uint16_t up, uint16_t lo,
                       uint16_t glove)
{
    const float s = P->s;
    float pt[2][3][2], depth[2] = {0.0f, 0.0f};
    for (int k = 0; k < 2; k++)
        arm_fk(sc, P, k, pt[k], &depth[k]);
    for (int pass = 0; pass < 2; pass++)
    {
        const float g = pass ? 0.0f : 2.0f;
        for (int k = 0; k < 2; k++)
        {
            const float(*q)[2] = pt[k], hr = (5.8f * s) * (1.0f + 0.3f * depth[k]);
            line(c, q[0][0], q[0][1], q[1][0], q[1][1], 11.0f * s + 2.0f * g, pass ? up : ink);
            line(c, q[1][0], q[1][1], q[2][0], q[2][1], 9.0f * s + 2.0f * g, pass ? lo : ink);
            disc(c, q[0][0], q[0][1], 7.5f * s + g, pass ? up : ink);
            disc(c, q[1][0], q[1][1], 4.8f * s + g, pass ? up : ink);
            disc(c, q[2][0], q[2][1], hr + g, pass ? glove : ink);
        }
    }
}

// ---- anime: open helmet, big eyes that follow the torso and blink, talking mouth, cel colours; arms = robot arms
static void art_anime(canvas_t *c, const scene_t *sc)
{
    const cockpit_in_t *in = sc->in;
    gradient(c, COL(SKY0), COL(SKY1));
    uint16_t ink = COL(FRAME);
    pose_t P;
    pose_of(sc, CX, 240.0f, 1.12f, &P);
    const float s = P.s;
    seat_shape(c, CX, P.base, s, mix(COL(SKY0), ink, 60), mix(COL(SKY0), ink, 110));
    const float fx = P.hcx, fy = P.hcy - 8.0f * s, hr = 30.0f * s;
    torso(c, &P, 2.0f, ink, ink); // ink outline
    disc(c, fx, fy, hr + 2.0f, ink);
    uint16_t suit = COL(SUIT), suit_sh = mix(COL(SUIT), COL(SKY0), 70);
    torso(c, &P, 0.0f, suit, suit_sh);
    line(c, P.sx, P.sy + 4.0f * s, P.hx, P.base, 6.0f * s, COL(GLOW)); // suit stripe
    ellipse(c, P.sx, P.sy - 1.0f * s, 13.0f * s, 5.0f * s, mix(COL(VISOR), ink, 60));
    disc(c, fx, fy, hr, COL(CITY)); // hair, back
    ellipse(c, fx, fy + 4.0f * s, 24.5f * s, 26.5f * s, ink);
    ellipse(c, fx, fy + 4.0f * s, 23.0f * s, 25.0f * s, COL(GROUND)); // face
    ellipse(c, fx, fy - 16.0f * s, 25.0f * s, 12.0f * s, COL(CITY));  // hair, top
    for (int k = 0; k < 5; k++)                                       // bangs
    {
        float bx = fx - 20.0f * s + (float)k * 10.0f * s;
        tri(c, bx - 7.0f * s, fy - 18.0f * s, bx + 7.0f * s, fy - 18.0f * s, bx + (1.0f + (float)(k - 2) * 1.5f) * s,
            fy + (-4.0f + (float)(k % 2) * 3.0f) * s, COL(CITY));
    }
    tri(c, fx - 26.0f * s, fy - 6.0f * s, fx - 20.0f * s, fy - 14.0f * s, fx - 31.0f * s, fy + 6.0f * s, COL(CITY));
    tri(c, fx + 26.0f * s, fy - 6.0f * s, fx + 20.0f * s, fy - 14.0f * s, fx + 31.0f * s, fy + 6.0f * s, COL(CITY));
    arc(c, fx, fy, hr - 1.0f, hr + 2.5f * s, 270.0f, 450.0f, COL(HUD)); // headset band
    for (int k = 0; k < 2; k++)
    {
        float ux = fx + (k ? -25.0f : 25.0f) * s;
        ellipse(c, ux, fy + 4.0f * s, 6.2f * s, 9.2f * s, ink);
        ellipse(c, ux, fy + 4.0f * s, 5.0f * s, 8.0f * s, COL(VISOR));
    }
    const float gx = sc->sa * 3.5f * s; // the eyes look where the torso turns (robot's left = viewer's right)
    const bool det = in->bob > 8.0f;
    for (int k = 0; k < 2; k++)
    {
        float side = k ? -1.0f : 1.0f, ex = fx + side * 10.0f * s + gx * 0.3f, ey = fy + 3.0f * s;
        if (blinking(sc))
            line(c, ex - 6.0f * s, ey + 1.0f * s, ex + 6.0f * s, ey + 1.0f * s, 2.0f * s, ink);
        else
        {
            ellipse(c, ex, ey, 6.2f * s, 7.6f * s, ink);
            ellipse(c, ex, ey, 5.2f * s, 6.6f * s, 0xFFFF);
            ellipse(c, ex + gx, ey + 0.8f * s, 4.2f * s, 5.8f * s, COL(VISOR));
            ellipse(c, ex + gx, ey - 1.5f * s, 4.0f * s, 3.0f * s, mix(COL(VISOR), ink, 110));
            ellipse(c, ex + gx, ey + 1.0f * s, 1.9f * s, 2.8f * s, ink);
            disc(c, ex + gx - 1.8f * s, ey - 2.2f * s, 1.6f * s, 0xFFFF);
            disc(c, ex + gx + 1.6f * s, ey + 2.4f * s, 0.8f * s, 0xFFFF);
            line(c, ex - 6.5f * s, ey - 6.5f * s, ex + 6.5f * s, ey - 6.5f * s - side * 1.0f * s, 2.2f * s, ink);
        }
        float inner = ex - side * 5.0f * s, outer = ex + side * 5.0f * s, by = ey - 11.0f * s; // brows
        line(c, inner, by + (det ? 2.5f : 0.0f) * s, outer, by - (det ? 1.0f : 0.5f) * s, 1.8f * s, COL(CITY));
        ellipse(c, fx + side * 15.0f * s, fy + 12.0f * s, 4.5f * s, 2.2f * s,
                mix(COL(GROUND), COL(GLOW), 150)); // blush
    }
    const float mo = in->voice;
    if (mo > 0.08f)
    {
        ellipse(c, fx, fy + 18.0f * s, 3.2f * s, (1.2f + mo * 4.5f) * s, ink);
        ellipse(c, fx, fy + 18.0f * s + mo * 1.5f * s, 2.2f * s, (0.6f + mo * 3.0f) * s, COL(WARN));
    }
    else
    {
        line(c, fx - 3.0f * s, fy + 18.0f * s, fx + 3.0f * s, fy + 17.5f * s, 1.4f * s, ink);
    }
    anime_arms(c, sc, &P, ink, suit, suit_sh, COL(VISOR)); // last: a raised hand passes in front of the face
}

// ---- comic: halftone paper, ink outlines, flat colours, cel shadow
static void art_comic(canvas_t *c, const scene_t *sc)
{
    uint16_t ink = COL(FRAME);
    for (int y = 0; y < S; y++)
        hspan(c, y, 0, S - 1, COL(SKY1));
    for (int y = 4; y < S; y += 8)
    {
        float r = 0.5f + 1.6f * (float)y / 240.0f;
        for (int x = ((y / 8) & 1) ? 4 : 0; x < S; x += 8)
            disc(c, (float)x, (float)y, r, COL(SKY0));
    }
    pose_t P;
    pose_of(sc, CX, 240.0f, 1.12f, &P);
    const float s = P.s;
    disc(c, P.hcx, P.hcy + 10.0f * s, 62.0f, COL(ACCENT)); // plain light disc behind the pilot
    body(c, &P, 3.0f, ink, ink, ink, ink);
    disc(c, P.hcx, P.hcy, 19.0f * s + 3.0f, ink);
    uint16_t suit = COL(SUIT), shade = mix(COL(SUIT), ink, 110);
    body(c, &P, 0.0f, suit, suit, suit, suit);
    float sh_x[4] = {P.sx, P.rx, P.hx - 26.0f * s, P.hx};
    float sh_y[4] = {P.sy + 2.0f * s, P.ry, P.base, P.base};
    poly(c, sh_x, sh_y, 4, shade); // cel shadow on one half
    disc(c, P.sx, P.sy + 24.0f * s, 7.5f * s, ink);
    disc(c, P.sx, P.sy + 24.0f * s, 6.0f * s, COL(GLOW)); // emblem
    for (int k = 0; k < 2; k++)
    {
        disc(c, P.hxs[k], P.hy, 7.5f * s, ink);
        disc(c, P.hxs[k], P.hy, 6.0f * s, COL(ACCENT));
    }
    rect(c, ifloor(P.sx + sc->sa * 4.0f * s - 6.0f * s), ifloor(P.hcy), ifloor(12.0f * s), ifloor(P.sy - P.hcy + 2.0f),
         ink);
    disc(c, P.hcx, P.hcy, 19.0f * s, COL(ACCENT));
    line(c, P.hcx, P.hcy - 19.0f * s, P.hcx, P.hcy - 6.0f * s, 5.0f * s, COL(WARN)); // helmet stripe
    float vx = P.hcx + sc->sa * 8.0f * s, vy = P.hcy + 1.0f * s;
    ellipse(c, vx, vy, 14.5f * s, 9.0f * s, ink);
    ellipse(c, vx, vy, 13.0f * s, 7.5f * s, COL(VISOR));
    line(c, vx - 8.0f * s, vy - 3.0f * s, vx - 3.0f * s, vy - 4.5f * s, 2.0f * s, COL(ACCENT));
    ring(c, CX, CY, 104.0f, 109.0f, ink); // panel border
}

// ---- pixel: the cockpit scene in 4 shades and 4 px blocks
static void art_pixel(canvas_t *c, const scene_t *sc)
{
    wall(c, sc);
    seat(c, sc, CX, 240.0f, 1.12f);
    consoles(c, sc);
    pilot(c, sc, CX, 240.0f, 1.12f, 1);
    pilot(c, sc, CX, 240.0f, 1.12f, 0);
    const uint16_t pal[4] = {COL(SKY0), COL(SKY1), COL(GROUND), COL(HUD)};
    pixelate(c, 4, pal);
}

// ---- sketch: pencil on notebook paper, boiling double strokes, highlighter visor
typedef struct
{
    canvas_t *c;
    uint32_t boil;
    uint16_t pen, lite;
} pencil_t;

static float jit(const pencil_t *p, uint32_t seed)
{
    return (hf(seed + p->boil * 7919u) - 0.5f) * 2.0f;
}

static void sk_line(const pencil_t *p, float x0, float y0, float x1, float y1, uint32_t seed)
{
    line(p->c, x0 + jit(p, seed), y0 + jit(p, seed + 1u), x1 + jit(p, seed + 2u), y1 + jit(p, seed + 3u), 1.0f, p->pen);
    line(p->c, x0 + jit(p, seed + 4u) + 0.8f, y0 + jit(p, seed + 5u) + 0.6f, x1 + jit(p, seed + 6u) + 0.8f,
         y1 + jit(p, seed + 7u) + 0.6f, 1.0f, p->lite);
}

static void sk_circle(const pencil_t *p, float cx, float cy, float r, uint32_t seed)
{
    ring(p->c, cx + jit(p, seed), cy + jit(p, seed + 1u), r - 0.5f, r + 0.5f, p->pen);
    ring(p->c, cx + 0.9f + jit(p, seed + 2u), cy + 0.7f + jit(p, seed + 3u), r - 0.4f, r + 0.4f, p->lite);
}

static void sk_limb(const pencil_t *p, float x0, float y0, float x1, float y1, float w, uint32_t seed)
{
    float dx = x1 - x0, dy = y1 - y0, len = sqrtf(dx * dx + dy * dy);
    if (len < 0.01f) return;
    float nx = -dy / len * w * 0.5f, ny = dx / len * w * 0.5f;
    sk_line(p, x0 + nx, y0 + ny, x1 + nx, y1 + ny, seed);
    sk_line(p, x0 - nx, y0 - ny, x1 - nx, y1 - ny, seed + 20u);
}

static void art_sketch(canvas_t *c, const scene_t *sc)
{
    for (int y = 0; y < S; y++) // paper grain (fixed, so it does not flicker)
        for (int x = 0; x < S; x++)
        {
            uint32_t h = cockpit_hash((uint32_t)(y * 241 + x + 7)) & 63u;
            put(c, x, y, h < 4u ? COL(GROUND) : h < 9u ? mix(COL(SKY1), COL(GROUND), 90) : COL(SKY1));
        }
    for (int y = 30; y < S; y += 16)
        hspan(c, y, 0, S - 1, COL(CITY));                 // ruled lines
    line(c, 40.0f, 0.0f, 40.0f, 240.0f, 1.0f, COL(WARN)); // margin
    pencil_t pc = {c, (uint32_t)(sc->t * 6.0f), COL(FRAME), COL(SUIT)};
    const pencil_t *p = &pc;
    pose_t P;
    pose_of(sc, CX, 240.0f, 1.12f, &P);
    const float s = P.s, sa = sc->sa;
    const float b = P.base;
    sk_line(p, CX - 40.0f * s, b - 108.0f * s, CX - 48.0f * s, b, 100u); // seat
    sk_line(p, CX + 40.0f * s, b - 108.0f * s, CX + 48.0f * s, b, 110u);
    sk_line(p, CX - 40.0f * s, b - 108.0f * s, CX + 40.0f * s, b - 108.0f * s, 120u);
    sk_circle(p, CX - 16.0f * s, b - 117.0f * s, 11.0f * s, 130u);
    sk_circle(p, CX + 16.0f * s, b - 117.0f * s, 11.0f * s, 140u);
    sk_line(p, P.lx, P.ly, P.rx, P.ry, 200u); // torso
    sk_line(p, P.lx, P.ly, P.hx + 26.0f * s, b, 210u);
    sk_line(p, P.rx, P.ry, P.hx - 26.0f * s, b, 220u);
    for (int k = 0; k < 6; k++) // shadow hatching
    {
        float x0 = P.rx + 4.0f * s + (float)k * 4.0f * s, y0 = P.ry + 10.0f * s + (float)k * 2.0f * s;
        line(c, x0, y0, x0 - 6.0f * s, y0 + 14.0f * s, 1.0f, pc.lite);
    }
    float sxs[2] = {P.lx, P.rx}, sys[2] = {P.ly, P.ry};
    for (int k = 0; k < 2; k++)
    {
        sk_limb(p, sxs[k], sys[k], P.ex[k], P.ey[k], 11.0f * s, 300u + (uint32_t)k * 50u);
        sk_limb(p, P.ex[k], P.ey[k], P.hxs[k], P.hy, 9.0f * s, 400u + (uint32_t)k * 50u);
        sk_circle(p, sxs[k], sys[k], 7.0f * s, 500u + (uint32_t)k * 10u);
        sk_circle(p, P.hxs[k], P.hy, 6.0f * s, 520u + (uint32_t)k * 10u);
    }
    float nx = P.sx + sa * 4.0f * s;
    sk_line(p, nx - 6.0f * s, P.hcy + 14.0f * s, nx - 6.0f * s, P.sy, 600u);
    sk_line(p, nx + 6.0f * s, P.hcy + 14.0f * s, nx + 6.0f * s, P.sy, 610u);
    float vx = P.hcx + sa * 8.0f * s, vy = P.hcy + 1.0f * s;
    ellipse(c, vx + 1.5f * s, vy + 1.0f * s, 13.0f * s, 8.0f * s, COL(ACCENT)); // highlighter, a bit off the lines
    sk_circle(p, P.hcx, P.hcy, 19.0f * s, 700u);
    for (int k = 0; k < 8; k++) // visor outline, 8 strokes
    {
        float a0 = (float)k * 0.7854f, a1 = a0 + 0.7854f;
        sk_line(p, vx + cosf(a0) * 13.0f * s, vy + sinf(a0) * 8.0f * s, vx + cosf(a1) * 13.0f * s,
                vy + sinf(a1) * 8.0f * s, 800u + (uint32_t)k * 9u);
    }
}

// ---- portrait: realistic face close-up, no helmet: eyes look where the torso turns and blink, the mouth talks
static void art_portrait(canvas_t *c, const scene_t *sc)
{
    const cockpit_in_t *in = sc->in;
    const float sa = sc->sa, v = in->voice;
    gradient(c, COL(SKY0), COL(SKY1));
    pose_t P;
    pose_of(sc, CX, 275.0f, 1.5f, &P);
    const float s = P.s;
    seat_shape(c, CX, P.base, s, mix(COL(SKY1), COL(FRAME), 120), mix(COL(SKY0), COL(FRAME), 60));
    uint16_t suit = COL(SUIT), suit_lo = mix(COL(SUIT), COL(FRAME), 120);
    body(c, &P, 0.0f, mix(COL(SUIT), COL(ACCENT), 40), suit_lo, suit, mix(COL(SUIT), COL(FRAME), 90));
    uint16_t strap = mix(COL(FRAME), COL(HUD), 90);
    line(c, P.lx - 6.0f * s, P.ly + 2.0f * s, P.hx - 8.0f * s, P.base, 4.0f * s, strap);
    line(c, P.rx + 6.0f * s, P.ry + 2.0f * s, P.hx + 8.0f * s, P.base, 4.0f * s, strap);
    const float fx = P.hcx, fy = P.hcy - 6.0f * s, ox = sa * 6.0f * s;
    const uint16_t skin = COL(GROUND), skin_d = mix(COL(GROUND), COL(FRAME), 110),
                   skin_l = mix(COL(GROUND), COL(ACCENT), 120);
    float nxs[4] = {fx - 9.0f * s, fx + 9.0f * s, P.sx + 10.0f * s, P.sx - 10.0f * s}; // neck
    float nys[4] = {fy + 18.0f * s, fy + 18.0f * s, P.sy + 2.0f * s, P.sy + 2.0f * s};
    poly_g(c, nxs, nys, 4, mix(COL(GROUND), COL(FRAME), 80), skin, fy + 18.0f * s, P.sy);
    ellipse(c, P.sx, P.sy - 1.0f * s, 15.0f * s, 5.0f * s, suit_lo); // collar
    const uint16_t hair = COL(CITY), hair_d = mix(COL(CITY), COL(FRAME), 120), hair_l = mix(COL(CITY), COL(ACCENT), 60);
    shade_ell(c, fx, fy - 4.0f * s, 25.0f * s, 28.0f * s, hair_d, hair, hair_l); // hair, back
    for (int k = 0; k < 2; k++)                                                  // ears
        shade_ell(c, fx + (k ? -21.5f : 21.5f) * s - ox * 0.3f, fy + 2.0f * s, 3.5f * s, 6.0f * s, skin_d, skin, skin);
    shade_ell(c, fx, fy, 20.0f * s, 25.0f * s, skin_d, skin, skin_l);                                   // face
    shade_ell(c, fx - 4.0f * s + ox * 0.3f, fy - 20.0f * s, 20.0f * s, 9.0f * s, hair_d, hair, hair_l); // fringe
    tri(c, fx + 4.0f * s, fy - 25.0f * s, fx + 21.0f * s, fy - 14.0f * s, fx + 13.0f * s, fy - 7.0f * s, hair);
    const float ey = fy - 2.0f * s;
    const bool det = in->bob > 8.0f;
    for (int k = 0; k < 2; k++)
    {
        float side = k ? -1.0f : 1.0f, ex = fx + ox + side * 7.5f * s;
        float inner = ex - side * 3.0f * s, outer = ex + side * 4.5f * s; // brows
        line(c, inner, ey - 6.0f * s + (det ? 1.2f : 0.0f) * s, outer, ey - 7.0f * s, 2.0f * s, hair_d);
        if (blinking(sc))
        {
            line(c, ex - 4.2f * s, ey, ex + 4.2f * s, ey, 1.4f * s, skin_d);
            continue;
        }
        ellipse(c, ex, ey, 4.2f * s, 2.4f * s, COL(ACCENT));
        disc(c, ex + sa * 1.6f * s, ey, 2.2f * s, COL(VISOR));
        disc(c, ex + sa * 1.6f * s, ey, 1.1f * s, COL(FRAME));
        disc(c, ex + sa * 1.6f * s - 0.8f * s, ey - 0.8f * s, 0.6f * s, COL(ACCENT));
        line(c, ex - 4.4f * s, ey - 2.2f * s, ex + 4.4f * s, ey - 2.4f * s, 1.4f * s, mix(COL(FRAME), hair, 60)); // lid
    }
    line(c, fx + ox * 1.2f, ey + 2.0f * s, fx + ox * 1.3f - 1.5f * s, ey + 10.0f * s, 1.4f * s,
         mix(skin, COL(FRAME), 70));
    ellipse(c, fx + ox * 1.2f, ey + 11.0f * s, 3.0f * s, 1.3f * s, mix(skin, COL(FRAME), 90)); // nose
    for (int k = 0; k < 2; k++)
        ellipse(c, fx + ox + (k ? -11.0f : 11.0f) * s, fy + 7.0f * s, 4.0f * s, 2.0f * s, mix(skin, COL(GLOW), 90));
    const float mx = fx + ox, my = fy + 14.0f * s;
    if (v > 0.08f)
    {
        ellipse(c, mx, my, 5.5f * s, (1.6f + v * 4.0f) * s, COL(WARN));
        ellipse(c, mx, my + 0.3f * s, 4.2f * s, (0.8f + v * 3.4f) * s, mix(COL(WARN), COL(FRAME), 170));
    }
    else
    {
        ellipse(c, mx, my, 5.5f * s, 1.5f * s, COL(WARN));
        line(c, mx - 5.0f * s, my, mx + 5.0f * s, my, 1.0f, mix(COL(WARN), COL(FRAME), 140));
    }
    arc(c, fx, fy - 4.0f * s, 25.0f * s, 27.5f * s, 270.0f, 450.0f, mix(COL(FRAME), COL(HUD), 120)); // headset band
    shade_ell(c, fx + 23.0f * s, fy + 2.0f * s, 4.5f * s, 7.0f * s, COL(FRAME), mix(COL(FRAME), COL(HUD), 120),
              COL(HUD));
    line(c, fx + 23.0f * s, fy + 8.0f * s, mx + 8.0f * s, my + 2.0f * s, 1.5f * s, COL(FRAME)); // mic
    disc(c, mx + 8.0f * s, my + 2.0f * s, 1.8f * s, mix(COL(FRAME), COL(HUD), 120));
    vignette(c, 2.0f);
}

// ---- clay: soft 3D toon, big glossy eyes, round shapes
static void art_clay(canvas_t *c, const scene_t *sc)
{
    const cockpit_in_t *in = sc->in;
    const float sa = sc->sa, v = in->voice;
    gradient(c, COL(SKY1), COL(SKY0));
    ellipse(c, CX + in->sway * 1.3f, 234.0f, 70.0f, 14.0f, mix(COL(SKY0), COL(FRAME), 50)); // soft floor shadow
    pose_t P;
    pose_of(sc, CX, 265.0f, 1.3f, &P);
    const float s = P.s;
    const uint16_t suit = COL(SUIT), suit_d = mix(COL(SUIT), COL(FRAME), 140),
                   suit_l = mix(COL(SUIT), COL(ACCENT), 110);
    const uint16_t skin = COL(GROUND), skin_d = mix(COL(GROUND), COL(FRAME), 100),
                   skin_l = mix(COL(GROUND), COL(ACCENT), 130);
    for (int k = 0; k < 2; k++) // arms
    {
        float sxk = k ? P.rx : P.lx, syk = k ? P.ry : P.ly;
        line(c, sxk, syk, P.ex[k], P.ey[k], 13.0f * s, suit_d);
        line(c, P.ex[k], P.ey[k], P.hxs[k], P.hy, 11.0f * s, suit_d);
        shade_disc(c, P.hxs[k], P.hy, 7.0f * s, skin_d, skin, skin_l);
    }
    shade_ell(c, 0.5f * (P.sx + P.hx), P.sy + 30.0f * s, 32.0f * s, 40.0f * s, suit_d, suit, suit_l); // body
    for (int k = 0; k < 2; k++)
        shade_disc(c, k ? P.rx : P.lx, k ? P.ry : P.ly, 9.0f * s, suit_d, suit, suit_l);
    const float hx = P.hcx, hy = P.hcy - 12.0f * s, hr = 30.0f * s, ox = sa * 7.0f * s;
    arc(c, hx, hy, hr + 1.0f, hr + 5.0f * s, 270.0f, 450.0f, COL(VISOR)); // headphone band
    for (int k = 0; k < 2; k++)
        shade_disc(c, hx + (k ? -29.0f : 29.0f) * s, hy + 2.0f * s, 7.0f * s, COL(FRAME), COL(VISOR),
                   mix(COL(VISOR), COL(ACCENT), 120));
    shade_disc(c, hx, hy, hr, skin_d, skin, skin_l); // head
    const uint16_t hair = COL(CITY), hair_d = mix(COL(CITY), COL(FRAME), 120), hair_l = mix(COL(CITY), COL(ACCENT), 70);
    shade_ell(c, hx - 2.0f * s + ox * 0.2f, hy - 18.0f * s, 27.0f * s, 14.0f * s, hair_d, hair, hair_l);
    shade_disc(c, hx + 6.0f * s, hy - 30.0f * s, 6.0f * s, hair_d, hair, hair_l); // tuft
    for (int k = 0; k < 2; k++)
    {
        float side = k ? -1.0f : 1.0f, ex = hx + ox + side * 11.0f * s, ey = hy + 2.0f * s;
        if (blinking(sc))
        {
            ellipse(c, ex, ey + 1.5f * s, 6.0f * s, 1.2f * s, COL(FRAME));
            continue;
        }
        shade_disc(c, ex, ey, 6.5f * s, mix(COL(ACCENT), COL(FRAME), 40), COL(ACCENT), COL(ACCENT));
        shade_disc(c, ex + sa * 2.0f * s, ey + 0.5f * s, 4.0f * s, COL(FRAME), COL(VISOR),
                   mix(COL(VISOR), COL(ACCENT), 90));
        disc(c, ex + sa * 2.0f * s - 1.5f * s, ey - 1.6f * s, 1.3f * s, COL(ACCENT));
        disc(c, ex + sa * 2.0f * s + 1.4f * s, ey + 1.4f * s, 0.6f * s, COL(ACCENT));
        ellipse(c, hx + ox + side * 17.0f * s, hy + 11.0f * s, 5.0f * s, 3.0f * s, mix(skin, COL(GLOW), 170)); // cheeks
    }
    shade_disc(c, hx + ox * 1.2f, hy + 8.0f * s, 2.5f * s, skin_d, skin, skin_l); // nose
    if (v > 0.08f)
        shade_ell(c, hx + ox, hy + 16.0f * s, 4.5f * s, (1.5f + v * 4.0f) * s, COL(FRAME),
                  mix(COL(WARN), COL(FRAME), 120), COL(WARN));
    else
        arc(c, hx + ox, hy + 10.0f * s, 6.0f * s, 7.2f * s, 120.0f, 240.0f, COL(FRAME)); // smile
}

/* The one overlay: E-STOP (safety). */
static void estop(canvas_t *c, const scene_t *sc)
{
    if ((sc->in->flags & COCKPIT_F_ESTOP) && ((int)(sc->t * 4.0f) & 1))
    {
        rect(c, 0, 104, S, 32, COL(WARN));
        text_c(c, (int)CX, 116, "E-STOP", COL(FRAME));
    }
}

/* The chest window seen from outside: a riveted metal bezel, black outside the round panel. */
static void post(canvas_t *c, const scene_t *sc)
{
    uint16_t bez = mix(COL(FRAME), COL(HUD), 40);
    ring(c, CX, CY, 111.0f, 120.0f, bez);
    ring(c, CX, CY, 110.0f, 111.0f, mix(COL(FRAME), COL(ACCENT), 110));
    for (int k = 0; k < 12; k++)
    {
        float a = (float)k * 30.0f * D2R + 0.26f;
        disc(c, CX + sinf(a) * 115.5f, CY - cosf(a) * 115.5f, 1.8f, mix(COL(FRAME), COL(ACCENT), 120));
    }
    for (int y = 0; y < S; y++)
    {
        float dy = (float)y + 0.5f - CY, d2 = 120.0f * 120.0f - dy * dy;
        int xin = d2 > 0.0f ? ifloor(sqrtf(d2)) : 0;
        hspan(c, y, 0, (int)CX - xin - 1, 0);
        hspan(c, y, (int)CX + xin, S - 1, 0);
    }
}

void cockpit_render(canvas_t *c, const demo_style_t *style, const cockpit_in_t *in)
{
    scene_t sc;
    sc.st = style;
    sc.in = in;
    sc.heading = -in->yaw;
    float yr = in->yaw * D2R * 1.3f;
    sc.sa = sinf(yr);
    sc.ca = cosf(yr);
    sc.t = (float)(in->t_ms % 3600000u) / 1000.0f;
    const scene_t *p = &sc;
    switch (style->art)
    {
    case COCKPIT_ART_REALISTIC:
        art_realistic(c, p);
        break;
    case COCKPIT_ART_ANIME:
        art_anime(c, p);
        break;
    case COCKPIT_ART_COMIC:
        art_comic(c, p);
        break;
    case COCKPIT_ART_PIXEL:
        art_pixel(c, p);
        break;
    case COCKPIT_ART_SKETCH:
        art_sketch(c, p);
        break;
    case COCKPIT_ART_PORTRAIT:
        art_portrait(c, p);
        break;
    case COCKPIT_ART_CLAY:
        art_clay(c, p);
        break;
    default:
        art_cockpit(c, p);
        break;
    }
    estop(c, p);
    post(c, p);
    canvas_dirty(c, 0, 0, S - 1, S - 1);
}
