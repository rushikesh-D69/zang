/* ppa_plan.c - see ppa_plan.h. Pure C. */
#include "ppa_plan.h"

#define SCALE16_MIN 1
#define SCALE16_MAX (255 * 16)

int ppa_out_len(int in, int scale16)
{
    return (int)(((long long)in * scale16) / 16);
}

static int clamp_scale(int s16)
{
    return s16 < SCALE16_MIN ? SCALE16_MIN : (s16 > SCALE16_MAX ? SCALE16_MAX : s16);
}

/* Smallest source length n (1..max) whose output at scale16 is exactly `want`, or 0 if none. */
static int src_len_for(int want, int scale16, int max)
{
    long long n = ((long long)want * 16 + scale16 - 1) / scale16; /* ceil(want * 16 / scale16) */
    if (n < 1) n = 1;
    for (; n <= max && n <= (long long)want * 16 + 16; n++)
    {
        if (ppa_out_len((int)n, scale16) == want) return (int)n;
    }
    return 0;
}

bool ppa_fit_plan(int sw, int sh, int dw, int dh, img_fit_t mode, ppa_fit_t *out)
{
    if (sw < 1 || sh < 1 || dw < 1 || dh < 1 || !out) return false;
    if (mode == IMG_STRETCH) return false;
    if (mode == IMG_FIT)
    {
        /* needed factor = min(dw / sw, dh / sh), in 1/16 units, rounded DOWN so the result never overflows */
        long long a = (long long)dw * 16 / sw, b = (long long)dh * 16 / sh;
        int s = clamp_scale((int)(a < b ? a : b));
        int ow = ppa_out_len(sw, s), oh = ppa_out_len(sh, s);
        if (ow < 1 || oh < 1 || ow > dw || oh > dh) return false;
        out->src_x = out->src_y = 0;
        out->src_w = sw, out->src_h = sh;
        out->dst_w = ow, out->dst_h = oh;
        out->dst_x = (dw - ow) / 2, out->dst_y = (dh - oh) / 2;
        out->scale16_x = out->scale16_y = s;
        /* ideal = the exact fit: one of the sides equals the destination */
        long long ideal_w, ideal_h;
        if ((long long)sw * dh > (long long)sh * dw)
        {
            ideal_w = dw, ideal_h = ((long long)sh * dw + sw / 2) / sw;
        }
        else
        {
            ideal_h = dh, ideal_w = ((long long)sw * dh + sh / 2) / sh;
        }
        long long pw = ideal_w ? ow * 1000LL / ideal_w : 0, ph = ideal_h ? oh * 1000LL / ideal_h : 0;
        long long p = pw < ph ? pw : ph;
        out->fill_permille = (int)(p > 1000 ? 1000 : p);
        return true;
    }
    /* IMG_COVER: smallest factor >= max(dw / sw, dh / sh), rounded UP */
    long long a = ((long long)dw * 16 + sw - 1) / sw, b = ((long long)dh * 16 + sh - 1) / sh;
    int s = clamp_scale((int)(a > b ? a : b));
    int cw = src_len_for(dw, s, sw), ch = src_len_for(dh, s, sh);
    if (!cw || !ch) return false;
    out->src_w = cw, out->src_h = ch;
    out->src_x = (sw - cw) / 2, out->src_y = (sh - ch) / 2;
    out->dst_x = out->dst_y = 0;
    out->dst_w = dw, out->dst_h = dh;
    out->scale16_x = out->scale16_y = s;
    out->fill_permille = 1000;
    return true;
}
