/* ppa_plan_test.c - PPA scale planning and the ARGB text overlay (the PPA blend path versus the CPU text path). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "canvas.h"
#include "ppa_plan.h"

static int fails;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(c))                                                                                                      \
        {                                                                                                              \
            printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                                                      \
            fails++;                                                                                                   \
        }                                                                                                              \
    } while (0)

static void test_out_len(void)
{
    CHECK(ppa_out_len(320, 12) == 240); /* 0.75 */
    CHECK(ppa_out_len(640, 6) == 240);  /* 0.375 */
    CHECK(ppa_out_len(1280, 3) == 240); /* 0.1875 */
    CHECK(ppa_out_len(100, 17) == 106); /* 1.0625: floor(106.25) */
    CHECK(ppa_out_len(7, 16) == 7);
}

static void test_cover(void)
{
    ppa_fit_t p;
    /* the camera: QVGA fills 240x240 at exactly 1.0, cropping the sides */
    CHECK(ppa_fit_plan(320, 240, 240, 240, IMG_COVER, &p));
    CHECK(p.scale16_x == 16 && p.src_w == 240 && p.src_h == 240 && p.src_x == 40 && p.src_y == 0);
    CHECK(p.dst_w == 240 && p.dst_h == 240 && p.fill_permille == 1000);
    CHECK(ppa_fit_plan(640, 480, 240, 240, IMG_COVER, &p));
    CHECK(p.scale16_x == 8 && p.src_w == 480 && p.src_h == 480 && p.src_x == 80);
    /* odd sizes: still an exact destination block, never a bigger crop than the image */
    int sizes[][2] = {{100, 80}, {333, 250}, {1000, 700}, {240, 240}, {64, 480}, {1280, 720}, {17, 17}};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
    {
        int sw = sizes[i][0], sh = sizes[i][1];
        if (!ppa_fit_plan(sw, sh, 240, 240, IMG_COVER, &p))
        {
            printf("  cover %dx%d: no plan\n", sw, sh);
            fails++;
            continue;
        }
        CHECK(p.src_w >= 1 && p.src_w <= sw && p.src_h >= 1 && p.src_h <= sh);
        CHECK(p.src_x >= 0 && p.src_x + p.src_w <= sw && p.src_y >= 0 && p.src_y + p.src_h <= sh);
        CHECK(ppa_out_len(p.src_w, p.scale16_x) == 240 && ppa_out_len(p.src_h, p.scale16_y) == 240);
    }
}

static void test_fit(void)
{
    ppa_fit_t p;
    CHECK(ppa_fit_plan(1280, 720, 240, 240, IMG_FIT, &p));
    CHECK(p.scale16_x == 3 && p.dst_w == 240 && p.dst_h == 135 && p.dst_x == 0 && p.dst_y == 52);
    CHECK(p.fill_permille >= 990);
    CHECK(ppa_fit_plan(320, 240, 240, 240, IMG_FIT, &p));
    CHECK(p.scale16_x == 12 && p.dst_w == 240 && p.dst_h == 180 && p.dst_y == 30 && p.fill_permille == 1000);
    /* 800x600 needs 0.3 but the PPA only has 1/16 steps: 0.25 -> 200x150, the caller should use the CPU scaler */
    CHECK(ppa_fit_plan(800, 600, 240, 240, IMG_FIT, &p));
    CHECK(p.scale16_x == 4 && p.dst_w == 200 && p.dst_h == 150 && p.fill_permille < 900);
    CHECK(!ppa_fit_plan(10, 10, 240, 240, IMG_STRETCH, &p));
    CHECK(!ppa_fit_plan(0, 10, 240, 240, IMG_FIT, &p));
}

/* The overlay's opaque pixels are exactly the pixels canvas_text_block draws in the foreground colour. */
static void test_overlay_matches_canvas(void)
{
    enum
    {
        W = 240,
        H = 240
    };
    static uint16_t px[W * H];
    canvas_t c = {.px = px, .w = W, .h = H};
    const char *txt = "HOLD 192.168.1.23\nsecond line, wrapped words here";
    for (int scale = 1; scale <= 3; scale++)
    {
        canvas_text_block(&c, txt, (int)strlen(txt), scale, 0xFFFF, 0x0000);
        text_layout_t l;
        canvas_text_layout(W, H, txt, (int)strlen(txt), scale, &l);
        int x0, y0, x1, y1;
        text_layout_bounds(&l, &x0, &y0, &x1, &y1);
        CHECK(x1 > x0 && y1 > y0);
        int ow = x1 - x0, oh = y1 - y0;
        uint32_t *ov = malloc((size_t)ow * oh * 4);
        overlay_text_argb(ov, ow, oh, x0, y0, txt, &l, 0xFFFFFFFFu);
        int mismatches = 0;
        for (int y = 0; y < H; y++)
        {
            for (int x = 0; x < W; x++)
            {
                int inside = x >= x0 && x < x1 && y >= y0 && y < y1;
                int lit = inside && (ov[(y - y0) * ow + (x - x0)] >> 24) != 0;
                int want = px[y * W + x] == 0xFFFF; /* white on black: byte order is symmetric */
                if (lit != want) mismatches++;
            }
        }
        CHECK(mismatches == 0);
        free(ov);
    }
}

int main(void)
{
    test_out_len();
    test_cover();
    test_fit();
    test_overlay_matches_canvas();
    printf(fails ? "ppa_plan: %d FAILED\n" : "ppa_plan: all passed\n", fails);
    return fails ? 1 : 0;
}
