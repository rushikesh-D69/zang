/*
 * action.h - plays the show's actions: the 16 .zact clips from zang_p4, built into flash (action_clips.h, generated).
 *
 * An "action" task plays the clip on its timeline and drives the DS-R003G serial bus servos on the JP1 header (arms on
 * GPIO51 / UART1, waist + legs on GPIO1 / UART3) with the zang_p4 demo calibration (servo_map.h, generated). Poses are
 * 15 joint angles in centidegrees, joint order of ai_stack/config/robot.json.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACTION_JOINTS 15

/** Called from the action task every control period with the commanded pose (clip = -1 while holding). */
typedef void (*action_pose_cb_t)(int clip, uint32_t t_ms, const int16_t q_cdeg[ACTION_JOINTS], void *ctx);

/** Bring up the servos (reads where they are, torque on; about 1 s) and start the action task. cb may be NULL. */
esp_err_t action_init(action_pose_cb_t cb, void *ctx);

/** Number of clips built in, and clip i's name (e.g. "01_hello") / duration in ms. */
int action_count(void);
const char *action_name(int clip);
uint32_t action_duration_ms(int clip);
/** Index of the clip with this name, -1 if none. */
int action_find(const char *name);

/** Play clip i from its first frame (replaces the playing one). */
esp_err_t action_play(int clip);
void action_stop(void);
bool action_is_playing(void);
/** True once the servo bus is up and torque is on. */
bool action_servos_ok(void);

/** Latest commanded pose. False before the task has run. */
bool action_pose(int16_t q_cdeg[ACTION_JOINTS]);

#ifdef __cplusplus
}
#endif
