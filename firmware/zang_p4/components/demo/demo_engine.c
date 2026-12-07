/* demo_engine.c - see demo_engine.h. Mirror: ai_stack/zang_ai/demo.py (keep both in step; goldens check it). */
#include "demo_engine.h"

#include <math.h>
#include <stddef.h>

#define DEG2RAD 0.017453292519943295f
#define TWO_PI  6.283185307179586f

static const float CH_MIN[DEMO_N_CH] = {DEMO_YAW_MIN, DEMO_SWAY_MIN, DEMO_BOB_MIN};
static const float CH_MAX[DEMO_N_CH] = {DEMO_YAW_MAX, DEMO_SWAY_MAX, DEMO_BOB_MAX};

float demo_smoothstep(float u)
{
    if (u <= 0.0f) return 0.0f;
    if (u >= 1.0f) return 1.0f;
    return u * u * (3.0f - 2.0f * u);
}

void demo_eval(const demo_routine_t *r, uint32_t t_ms, float out[DEMO_N_CH])
{
    const demo_key_t *k = r->keys;
    int n = r->n_keys;
    if (t_ms <= k[0].t_ms || n == 1)
    {
        for (int c = 0; c < DEMO_N_CH; c++)
            out[c] = k[0].v[c];
    }
    else if (t_ms >= k[n - 1].t_ms)
    {
        for (int c = 0; c < DEMO_N_CH; c++)
            out[c] = k[n - 1].v[c];
    }
    else
    {
        int i = 0;
        while (i + 1 < n && k[i + 1].t_ms <= t_ms)
            i++;
        float u = (float)(t_ms - k[i].t_ms) / (float)(k[i + 1].t_ms - k[i].t_ms);
        float s = demo_smoothstep(u);
        for (int c = 0; c < DEMO_N_CH; c++)
            out[c] = k[i].v[c] + (k[i + 1].v[c] - k[i].v[c]) * s;
    }
    for (int i = 0; i < r->n_osc; i++)
    {
        const demo_osc_t *o = &r->osc[i];
        float ph = (float)(t_ms % o->period_ms) / (float)o->period_ms + o->phase;
        out[o->ch] += o->amp * sinf(TWO_PI * ph);
    }
}

void demo_apply(float gain, const float raw[DEMO_N_CH], float out[DEMO_N_CH])
{
    for (int c = 0; c < DEMO_N_CH; c++)
    {
        float v = raw[c] * gain;
        out[c] = v < CH_MIN[c] ? CH_MIN[c] : v > CH_MAX[c] ? CH_MAX[c] : v;
    }
}

void demo_engine_init(demo_engine_t *e)
{
    e->mode = DEMO_IDLE;
    e->routine = -1;
    e->t0 = 0;
    e->gain = 1.0f;
    e->last_local = -1;
    for (int c = 0; c < DEMO_N_CH; c++)
        e->from[c] = e->cur[c] = 0.0f;
}

bool demo_engine_play(demo_engine_t *e, int r, uint32_t now)
{
    if (r < 0 || r >= DEMO_N_ROUTINES) return false;
    for (int c = 0; c < DEMO_N_CH; c++)
        e->from[c] = e->cur[c];
    e->routine = r;
    e->mode = DEMO_PLAY;
    e->t0 = now;
    e->last_local = -1;
    return true;
}

void demo_engine_stop(demo_engine_t *e, uint32_t now)
{
    if (e->mode == DEMO_IDLE || e->mode == DEMO_STOPPING) return;
    for (int c = 0; c < DEMO_N_CH; c++)
        e->from[c] = e->cur[c];
    e->mode = DEMO_STOPPING;
    e->t0 = now;
}

void demo_engine_set_gain(demo_engine_t *e, float gain)
{
    e->gain = gain < 0.0f ? 0.0f : gain > 1.0f ? 1.0f : gain;
}

static void fire(const demo_routine_t *r, int32_t lo, int32_t hi, uint8_t *cues, int max, int *n)
{
    for (int i = 0; i < r->n_cues; i++)
    {
        int32_t t = (int32_t)r->cues[i].t_ms;
        if (t > lo && t <= hi && *n < max) cues[(*n)++] = r->cues[i].line;
    }
}

unsigned demo_engine_tick(demo_engine_t *e, uint32_t now, uint8_t *cues, int max, int *n_cues)
{
    unsigned ev = 0;
    *n_cues = 0;
    int32_t t = (int32_t)(now - e->t0);
    if (t < 0) t = 0;
    if (e->mode == DEMO_STOPPING)
    {
        float k = 1.0f - demo_smoothstep((float)t / (float)DEMO_STOP_MS);
        for (int c = 0; c < DEMO_N_CH; c++)
            e->cur[c] = e->from[c] * k;
        if (t >= DEMO_STOP_MS)
        {
            e->mode = DEMO_IDLE;
            e->routine = -1;
            ev |= DEMO_EV_STOPPED;
        }
        return ev;
    }
    if (e->mode != DEMO_PLAY) return 0;
    const demo_routine_t *r = &demo_routines[e->routine];
    int32_t dur = (int32_t)r->duration_ms;
    int32_t local = r->loop ? t % dur : (t < dur ? t : dur);
    if (r->loop && local < e->last_local)
    {
        fire(r, e->last_local, dur, cues, max, n_cues); // wrapped: the end of the previous pass, then the start
        fire(r, -1, local, cues, max, n_cues);
    }
    else
    {
        fire(r, e->last_local, local, cues, max, n_cues);
    }
    e->last_local = local;
    float raw[DEMO_N_CH], tgt[DEMO_N_CH];
    demo_eval(r, (uint32_t)local, raw);
    demo_apply(e->gain, raw, tgt);
    float w = demo_smoothstep((float)t / (float)DEMO_BLEND_IN_MS);
    for (int c = 0; c < DEMO_N_CH; c++)
        e->cur[c] = e->from[c] + (tgt[c] - e->from[c]) * w;
    if (!r->loop && t >= dur)
    {
        e->mode = DEMO_HOLD;
        ev |= DEMO_EV_DONE;
    }
    return ev;
}

static void bob_lookup(float mm, float *hip, float *knee)
{
    float x = mm / DEMO_BOB_STEP_MM;
    if (x <= 0.0f)
    {
        *hip = *knee = 0.0f;
        return;
    }
    int i = (int)x;
    if (i >= DEMO_BOB_ROWS - 1)
    {
        *hip = demo_bob_table[DEMO_BOB_ROWS - 1][0];
        *knee = demo_bob_table[DEMO_BOB_ROWS - 1][1];
        return;
    }
    float f = x - (float)i;
    *hip = demo_bob_table[i][0] + (demo_bob_table[i + 1][0] - demo_bob_table[i][0]) * f;
    *knee = demo_bob_table[i][1] + (demo_bob_table[i + 1][1] - demo_bob_table[i][1]) * f;
}

void demo_channels_to_q(const float ch[DEMO_N_CH], const float *home, float *q, int n)
{
    for (int i = 0; i < n; i++)
        q[i] = home[i];
    for (int i = 0; i < DEMO_N_YAW_MAP; i++)
        q[demo_yaw_map[i].joint] += demo_yaw_map[i].sign * ch[DEMO_CH_YAW] * DEG2RAD;
    for (int i = 0; i < DEMO_N_SWAY_MAP; i++)
        q[demo_sway_map[i].joint] += demo_sway_map[i].sign * ch[DEMO_CH_SWAY] * DEG2RAD;
    float hip, knee;
    bob_lookup(ch[DEMO_CH_BOB], &hip, &knee);
    q[demo_bob_joints[0]] += hip;
    q[demo_bob_joints[1]] += knee;
    q[demo_bob_joints[2]] += hip;
    q[demo_bob_joints[3]] += knee;
}

void demo_q_to_channels(const float *q, const float *home, float ch[DEMO_N_CH])
{
    const demo_map_t *y = &demo_yaw_map[0], *s = &demo_sway_map[0];
    ch[DEMO_CH_YAW] = (q[y->joint] - home[y->joint]) / (y->sign * DEG2RAD);
    ch[DEMO_CH_SWAY] = (q[s->joint] - home[s->joint]) / (s->sign * DEG2RAD);
    // bob: invert the hip column (monotonic decreasing), averaged over both legs
    float d = 0.5f *
              ((q[demo_bob_joints[0]] - home[demo_bob_joints[0]]) + (q[demo_bob_joints[2]] - home[demo_bob_joints[2]]));
    float mm = 0.0f;
    if (d < 0.0f)
    {
        int i = 0;
        while (i + 1 < DEMO_BOB_ROWS && demo_bob_table[i + 1][0] > d)
            i++;
        if (i + 1 >= DEMO_BOB_ROWS)
            mm = (float)(DEMO_BOB_ROWS - 1) * DEMO_BOB_STEP_MM;
        else
        {
            float a = demo_bob_table[i][0], b = demo_bob_table[i + 1][0];
            mm = ((float)i + (d - a) / (b - a)) * DEMO_BOB_STEP_MM;
        }
    }
    ch[DEMO_CH_BOB] = mm;
}
