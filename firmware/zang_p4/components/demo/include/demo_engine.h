/*
 * demo_engine.h - demo motion engine: routines of torso + pelvis channels (yaw, sway, bob) from demo.json, the
 * cross-fade into a routine, the ease back home, voice cues, and the channel <-> joint mapping. Pure C (no IDF),
 * host-tested against goldens from ai_stack/zang_ai/demo.py (the same algorithm, line for line).
 *
 * Time is a free-running u32 millisecond clock (differences are taken as int32, so it may wrap).
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "demo_lib.h"

#ifdef __cplusplus
extern "C"
{
#endif

    typedef enum
    {
        DEMO_IDLE = 0, // nothing playing, channels held (0 after boot or a finished stop)
        DEMO_PLAY,     // routine running (looping routines stay here)
        DEMO_HOLD,     // a one-shot routine reached its end: last values held
        DEMO_STOPPING, // easing back to home
    } demo_mode_t;

    typedef struct
    {
        demo_mode_t mode;
        int routine; // -1 = none
        uint32_t t0; // routine start (PLAY/HOLD) or stop start (STOPPING)
        float from[DEMO_N_CH];
        float cur[DEMO_N_CH];
        float gain;         // 0..1, scales every routine value
        int32_t last_local; // routine-local time of the previous tick (-1 = before the first tick)
    } demo_engine_t;

#define DEMO_MAX_CUES_PER_TICK 4
#define DEMO_EV_DONE           (1u << 0) // a one-shot routine reached its end this tick
#define DEMO_EV_STOPPED        (1u << 1) // the ease back home finished this tick

    void demo_engine_init(demo_engine_t *e);
    /* Starts routine r (cross-fades from the current channels). Returns false for a bad id. */
    bool demo_engine_play(demo_engine_t *e, int r, uint32_t now);
    void demo_engine_stop(demo_engine_t *e, uint32_t now);
    void demo_engine_set_gain(demo_engine_t *e, float gain);
    /* Advance to `now`: updates e->cur, writes up to max cue line ids to cues[] (*n_cues), returns DEMO_EV_* bits. */
    unsigned demo_engine_tick(demo_engine_t *e, uint32_t now, uint8_t *cues, int max, int *n_cues);

    /* Raw routine value at routine-local time t (keys smoothstep + osc), before gain and clamp. */
    void demo_eval(const demo_routine_t *r, uint32_t t_ms, float out[DEMO_N_CH]);
    /* gain, then clamp to the channel limits */
    void demo_apply(float gain, const float raw[DEMO_N_CH], float out[DEMO_N_CH]);
    float demo_smoothstep(float u);

    /* Channels -> model joint angles: q = home + offsets for the demo joints; other joints = home. n = joint count. */
    void demo_channels_to_q(const float ch[DEMO_N_CH], const float *home, float *q, int n);
    /* Model joint angles -> channels (for the cockpit: it animates whatever the robot is commanded to do). */
    void demo_q_to_channels(const float *q, const float *home, float ch[DEMO_N_CH]);

#ifdef __cplusplus
}
#endif
