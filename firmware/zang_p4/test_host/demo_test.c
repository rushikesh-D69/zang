/*
 * demo_test.c - the demo build's pure C cores on the host:
 *   1. demo_engine.c against goldens from ai_stack/zang_ai/demo.py (routines, blend, stop, cues, mapping)
 *   2. cockpit.c: every style renders at several poses under ASan/UBSan, the round mask holds, frames differ when the
 *      pose changes, and the render time per frame is printed. PPM previews go to DEMO_PPM_DIR (one per style).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "cockpit.h"
#include "demo_engine.h"
#include "demo_goldens.h"

static int failures = 0;
#define CHECK(cond, ...)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            failures++;                                                                                                \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
        }                                                                                                              \
    } while (0)

static void test_engine(void)
{
    int checked = 0;
    for (int ci = 0; ci < G_N_CASES; ci++)
    {
        const g_case_t *gc = &g_cases[ci];
        demo_engine_t e;
        demo_engine_init(&e);
        int si = 0, bad = 0;
        for (int k = 0; k < gc->n_ticks && bad < 3; k++)
        {
            const g_tick_t *g = &gc->ticks[k];
            for (; si < gc->n_script && gc->script[si].t == g->t; si++)
            {
                const g_cmd_t *c = &gc->script[si];
                if (c->op == 0) demo_engine_play(&e, (int)c->arg, g->t);
                if (c->op == 1) demo_engine_stop(&e, g->t);
                if (c->op == 2) demo_engine_set_gain(&e, c->arg);
            }
            uint8_t cues[DEMO_MAX_CUES_PER_TICK];
            int n = 0;
            unsigned ev = demo_engine_tick(&e, g->t, cues, DEMO_MAX_CUES_PER_TICK, &n);
            if (ev & DEMO_EV_DONE) demo_engine_stop(&e, g->t);
            int ok = ev == g->ev && n == g->n_cues;
            for (int i = 0; ok && i < n; i++)
                ok = cues[i] == g->cues[i];
            for (int c = 0; c < DEMO_N_CH; c++)
                ok = ok && fabsf(e.cur[c] - g->ch[c]) < 2e-3f;
            if (!ok)
            {
                bad++;
                CHECK(0, "%s t=%u: ev %u/%u cues %d/%d ch %.4f %.4f %.4f vs %.4f %.4f %.4f", gc->name, g->t, ev, g->ev,
                      n, g->n_cues, e.cur[0], e.cur[1], e.cur[2], g->ch[0], g->ch[1], g->ch[2]);
            }
            checked++;
        }
    }
    for (int i = 0; i < G_N_MAP; i++)
    {
        float q[15], back[3];
        demo_channels_to_q(g_map[i].ch, g_home, q, 15);
        for (int j = 0; j < 15; j++)
            CHECK(fabsf(q[j] - g_map[i].q[j]) < 1e-5f, "map %d joint %d %f vs %f", i, j, q[j], g_map[i].q[j]);
        demo_q_to_channels(q, g_home, back);
        for (int c = 0; c < 3; c++)
            CHECK(fabsf(back[c] - g_map[i].ch[c]) < 1e-2f, "map %d inverse ch %d %f vs %f", i, c, back[c],
                  g_map[i].ch[c]);
    }
    printf("engine: %d ticks over %d cases, %d mapping checks\n", checked, G_N_CASES, G_N_MAP);
}

static void write_ppm(const char *path, const uint16_t *px)
{
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n240 240\n255\n");
    for (int i = 0; i < 240 * 240; i++)
    {
        uint16_t c = rgb565_swap(px[i]);
        unsigned char rgb[3] = {(unsigned char)(((c >> 11) & 31) * 255 / 31),
                                (unsigned char)(((c >> 5) & 63) * 255 / 63), (unsigned char)((c & 31) * 255 / 31)};
        fwrite(rgb, 1, 3, f);
    }
    fclose(f);
}

static void test_cockpit(void)
{
    static uint16_t px[240 * 240], prev[240 * 240];
    canvas_t c = {px, 240, 240, false, 0, 0, 0, 0};
    const float poses[][4] = {{0, 0, 0, 0}, {35, 6, 12, 0.8f}, {-40, -8, 18, 0.3f}, {12, 2, 4, 1.0f}};
    double total_ms = 0;
    int frames = 0;
    for (int s = 0; s < DEMO_N_STYLES; s++)
    {
        for (unsigned p = 0; p < sizeof(poses) / sizeof(poses[0]); p++)
        {
            cockpit_in_t in = {poses[p][0],
                               poses[p][1],
                               poses[p][2],
                               poses[p][3],
                               12345u + p * 777u,
                               (uint8_t)(p ? COCKPIT_F_TORQUE | COCKPIT_F_LINK | COCKPIT_F_PLAYING : 0),
                               p ? demo_routines[p].title : NULL,
                               {0}};
            memset(px, 0x55, sizeof(px));
            c.has_dirty = false;
            clock_t t0 = clock();
            cockpit_render(&c, &demo_styles[s], &in);
            total_ms += 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC;
            frames++;
            CHECK(c.has_dirty && c.dx0 == 0 && c.dy1 == 239, "style %d: whole panel dirty", s);
            CHECK(px[0] == 0 && px[239] == 0 && px[239 * 240] == 0 && px[240 * 240 - 1] == 0, "style %d: corners black",
                  s);
            int painted = 0;
            for (int i = 0; i < 240 * 240; i++)
                painted += px[i] != 0x5555;
            CHECK(painted == 240 * 240, "style %d pose %u: %d pixels left unpainted", s, p, 240 * 240 - painted);
            if (p > 0)
            {
                int diff = 0;
                for (int i = 0; i < 240 * 240; i++)
                    diff += px[i] != prev[i];
                CHECK(diff > 2000, "style %d pose %u: only %d pixels changed with the pose", s, p, diff);
            }
            memcpy(prev, px, sizeof(px));
#ifdef DEMO_PPM_DIR
            if (p == 1)
            {
                char path[256];
                snprintf(path, sizeof(path), "%s/cockpit_%d_%s.ppm", DEMO_PPM_DIR, s, demo_styles[s].name);
                write_ppm(path, px);
            }
#endif
        }
    }
    printf("cockpit: %d styles x %d poses, %.2f ms per frame on the host (sanitizers on)\n", DEMO_N_STYLES,
           (int)(sizeof(poses) / sizeof(poses[0])), total_ms / frames);
}

int main(void)
{
    test_engine();
    test_cockpit();
    if (failures)
        printf("%d FAILURES\n", failures);
    else
        printf("demo: all passed\n");
    return failures ? 1 : 0;
}
