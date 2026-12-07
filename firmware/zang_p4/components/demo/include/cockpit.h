/*
 * cockpit.h - the demo's chest-TFT scene: the chest is a window and people in front of the robot look INTO its
 * cockpit, where the pilot(s) sit facing them and move with the robot. Torso yaw turns the pilot's shoulders and
 * visor (robot's left = viewer's right), pelvis sway leans the pilot, pelvis bob drops the pilot in the seat, the
 * speaker envelope drives the visor waveform, chest light and comms bars. The anime pilot's arms follow the robot's
 * arm joints (cockpit_in_t.arm). Ten styles (demo.json "styles": palette,
 * window / wide / close framing, one or two pilots, weather on the glass, HUD layout).
 *
 * Pure C (no IDF), host-tested. Mirror: ai_stack/zang_ai/studio/web/cockpit.js draws the same scene for the studio
 * (same primitives, same integer hash, same order). Change both together.
 */
#pragma once

#include <stdint.h>
#include "canvas.h"
#include "demo_lib.h"

#ifdef __cplusplus
extern "C"
{
#endif

#define COCKPIT_F_TORQUE  (1u << 0) // servos powered: the pilot is "linked"
#define COCKPIT_F_ESTOP   (1u << 1) // big warning
#define COCKPIT_F_LINK    (1u << 2) // a host (studio) is connected
#define COCKPIT_F_PLAYING (1u << 3) // a routine is running

    typedef struct
    {
        float yaw, sway, bob; // demo channels: deg, deg, mm (demo_q_to_channels of the commanded pose)
        float voice;          // speaker envelope 0..1
        uint32_t t_ms;        // animation clock
        uint8_t flags;        // COCKPIT_F_*
        const char *label;    // routine title shown at the bottom (NULL = none)
        /* Arms, rad relative to home, robot convention (MJCF): left shoulder pitch, roll, elbow, then the same for
         * the right. Pitch < 0 raises the arm forward; left roll > 0 / right roll < 0 lift it out to the side; left
         * elbow > 0 / right elbow < 0 bend the forearm outward-up. All zero = arms hanging (home). The anime pilot
         * moves its arms exactly like this, so the robot lifting its left hand = the pilot lifting their left hand. */
        float arm[6];
    } cockpit_in_t;

    /* Draw the whole 240 x 240 scene into c (top-left of the panel; c->w >= 240, c->h >= 240) and mark it dirty. */
    void cockpit_render(canvas_t *c, const demo_style_t *style, const cockpit_in_t *in);

    /* The integer hash both ports use for particles and skyline (exposed for the parity test). */
    uint32_t cockpit_hash(uint32_t x);

#ifdef __cplusplus
}
#endif
