/*
 * action.c - action clip player + servo output. See action.h.
 *
 * The "action" task runs every CONFIG_AYUSH_ACTION_PERIOD_MS:
 *   target  = the playing clip sampled at its time (linear between frames), else the last target (hold)
 *   command = target, each joint moving at most vmax * period (robot.json group limits) and kept in its window
 *   servos  = command -> ticks (demo calibration, servo_map.h) -> goal packets on both buses
 * At start-up the servos are read, so the first command is where they already are: the robot eases into the first
 * clip instead of jumping. A servo that does not answer is assumed at home (as zang_p4's demo build does).
 */
#include "action.h"

#include <math.h>
#include <stdatomic.h>
#include <string.h>
#include "action_clips.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "servo_bus.h"
#include "servo_map.h"

static const char *TAG = "action";

_Static_assert(ACTION_CLIP_JOINTS == ACTION_JOINTS, "action_clips.h joint count");

#define PERIOD_MS CONFIG_AYUSH_ACTION_PERIOD_MS
#define CDEG_TO_RAD (3.14159265f / 18000.0f)
#define RAD_TO_CDEG (18000.0f / 3.14159265f)

static TaskHandle_t s_task;
static action_pose_cb_t s_cb;
static void *s_ctx;
static atomic_int s_request = -1; /* clip to start, -1 = none, -2 = stop */
static atomic_bool s_playing;
static atomic_bool s_servos_ok;
static portMUX_TYPE s_pose_mux = portMUX_INITIALIZER_UNLOCKED;
static int16_t s_pose[ACTION_JOINTS];
static bool s_have_pose;
static float s_start[ACTION_JOINTS]; /* where the servos were at start-up (rad) */

/* Pose of the clip at t_ms (rad), linear between frames, clamped to the first / last frame. */
static void clip_sample(const action_clip_t *c, uint32_t t_ms, float q[ACTION_JOINTS])
{
    uint32_t hi = 0;
    while (hi < c->n_frames && c->t_ms[hi] < t_ms)
        hi++;
    if (hi == 0 || hi >= c->n_frames)
    {
        const int16_t *src = c->q[hi == 0 ? 0 : c->n_frames - 1];
        for (int j = 0; j < ACTION_JOINTS; j++)
            q[j] = src[j] * CDEG_TO_RAD;
        return;
    }
    const uint32_t t0 = c->t_ms[hi - 1], t1 = c->t_ms[hi];
    const float f = t1 > t0 ? (float)(t_ms - t0) / (float)(t1 - t0) : 1.0f;
    for (int j = 0; j < ACTION_JOINTS; j++)
        q[j] = (c->q[hi - 1][j] + (c->q[hi][j] - c->q[hi - 1][j]) * f) * CDEG_TO_RAD;
}

static uint16_t to_ticks(int j, float rad)
{
    const servo_joint_t *s = &SERVO_MAP[j];
    float t = (float)s->zero_ticks + (float)s->sign * rad * ((float)SERVO_TICKS_PER_REV / (2.0f * 3.14159265f));
    if (t < 1.0f) t = 1.0f;
    if (t > (float)SERVO_TICK_MAX) t = (float)SERVO_TICK_MAX;
    return (uint16_t)lroundf(t);
}

static float to_rad(int j, uint16_t ticks)
{
    const servo_joint_t *s = &SERVO_MAP[j];
    return (float)s->sign * ((float)ticks - (float)s->zero_ticks) * (2.0f * 3.14159265f / (float)SERVO_TICKS_PER_REV);
}

/* Bring the servos up and return where they are (rad). Unread servos: home. */
static void servos_start(float q[ACTION_JOINTS])
{
    for (int j = 0; j < ACTION_JOINTS; j++)
        q[j] = SERVO_MAP[j].home_rad;
#if CONFIG_AYUSH_SERVOS
    if (servo_bus_init() != ESP_OK)
    {
        ESP_LOGE(TAG, "no servo bus: actions run without moving the robot");
        return;
    }
    vTaskDelay(pdMS_TO_TICKS(CONFIG_AYUSH_SERVO_BOOT_MS)); /* let the servos boot */
    int answered = 0;
    for (int j = 0; j < ACTION_JOINTS; j++)
    {
        uint16_t t;
        esp_err_t err = servo_bus_read_position(SERVO_MAP[j].id, &t);
        if (err == ESP_OK)
        {
            q[j] = to_rad(j, t);
            answered++;
        }
        else
        {
            ESP_LOGW(TAG, "%s (id %u) did not answer (%s): assumed at home", SERVO_MAP[j].name, SERVO_MAP[j].id,
                     esp_err_to_name(err));
        }
    }
    servo_bus_torque_all(true);
    atomic_store(&s_servos_ok, true);
    ESP_LOGI(TAG, "servos: %d/%d answered, torque on", answered, ACTION_JOINTS);
#else
    ESP_LOGW(TAG, "CONFIG_AYUSH_SERVOS off: actions are not sent to the servos");
#endif
}

static void publish(int clip, uint32_t t_ms, const float q[ACTION_JOINTS])
{
    int16_t cdeg[ACTION_JOINTS];
    for (int j = 0; j < ACTION_JOINTS; j++)
        cdeg[j] = (int16_t)lroundf(q[j] * RAD_TO_CDEG);
    portENTER_CRITICAL(&s_pose_mux);
    memcpy(s_pose, cdeg, sizeof(s_pose));
    s_have_pose = true;
    portEXIT_CRITICAL(&s_pose_mux);
    if (s_cb) s_cb(clip, t_ms, cdeg, s_ctx);
}

static void action_task(void *arg)
{
    float cmd[ACTION_JOINTS], target[ACTION_JOINTS];
    memcpy(cmd, s_start, sizeof(cmd));
    for (int j = 0; j < ACTION_JOINTS; j++) /* until the first clip: ease to home */
        target[j] = SERVO_MAP[j].home_rad;
    int clip = -1;
    int64_t t0_us = 0;
    uint8_t ids[ACTION_JOINTS];
    uint16_t ticks[ACTION_JOINTS];
    for (int j = 0; j < ACTION_JOINTS; j++)
        ids[j] = SERVO_MAP[j].id;
    const float dt = PERIOD_MS / 1000.0f;
    TickType_t wake = xTaskGetTickCount();
    for (;;)
    {
        const int req = atomic_exchange(&s_request, -1);
        if (req == -2)
        {
            clip = -1;
            atomic_store(&s_playing, false);
        }
        else if (req >= 0)
        {
            clip = req;
            t0_us = esp_timer_get_time();
            ESP_LOGI(TAG, "playing %s (%lu frames, %lu ms)", ACTION_CLIPS[clip].name,
                     (unsigned long)ACTION_CLIPS[clip].n_frames, (unsigned long)action_duration_ms(clip));
        }
        uint32_t t_ms = 0;
        if (clip >= 0)
        {
            const action_clip_t *c = &ACTION_CLIPS[clip];
            t_ms = (uint32_t)((esp_timer_get_time() - t0_us) / 1000);
            clip_sample(c, t_ms, target);
            if (c->n_frames == 0 || t_ms >= c->t_ms[c->n_frames - 1])
            {
                clip = -1; /* holds the last frame */
                atomic_store(&s_playing, false);
            }
        }
        for (int j = 0; j < ACTION_JOINTS; j++)
        {
            const servo_joint_t *s = &SERVO_MAP[j];
            float goal = target[j];
            if (goal < s->lower_rad) goal = s->lower_rad;
            if (goal > s->upper_rad) goal = s->upper_rad;
            const float step = s->vmax_rad_s * dt;
            float d = goal - cmd[j];
            if (d > step) d = step;
            if (d < -step) d = -step;
            cmd[j] += d;
            ticks[j] = to_ticks(j, cmd[j]);
        }
        publish(clip, t_ms, cmd);
        if (atomic_load(&s_servos_ok)) servo_bus_set_goals(ids, ticks, PERIOD_MS, ACTION_JOINTS);
        xTaskDelayUntil(&wake, pdMS_TO_TICKS(PERIOD_MS));
    }
}

esp_err_t action_init(action_pose_cb_t cb, void *ctx)
{
    s_cb = cb;
    s_ctx = ctx;
    servos_start(s_start); /* blocks ~1 s: the first clip then starts on time */
    BaseType_t ok = xTaskCreatePinnedToCore(action_task, "action", 4096, NULL, 15, &s_task, 1);
    ESP_RETURN_ON_FALSE(ok == pdPASS, ESP_ERR_NO_MEM, TAG, "task");
    ESP_LOGI(TAG, "%d clips built in, servo output %s", ACTION_N_CLIPS, CONFIG_AYUSH_SERVOS ? "on" : "off");
    return ESP_OK;
}

int action_count(void)
{
    return ACTION_N_CLIPS;
}

const char *action_name(int clip)
{
    return clip >= 0 && clip < ACTION_N_CLIPS ? ACTION_CLIPS[clip].name : NULL;
}

uint32_t action_duration_ms(int clip)
{
    if (clip < 0 || clip >= ACTION_N_CLIPS || ACTION_CLIPS[clip].n_frames == 0) return 0;
    return ACTION_CLIPS[clip].t_ms[ACTION_CLIPS[clip].n_frames - 1];
}

int action_find(const char *name)
{
    for (int i = 0; name && i < ACTION_N_CLIPS; i++)
        if (strcmp(ACTION_CLIPS[i].name, name) == 0) return i;
    return -1;
}

esp_err_t action_play(int clip)
{
    ESP_RETURN_ON_FALSE(s_task, ESP_ERR_INVALID_STATE, TAG, "not ready");
    ESP_RETURN_ON_FALSE(clip >= 0 && clip < ACTION_N_CLIPS, ESP_ERR_INVALID_ARG, TAG, "no clip %d", clip);
    atomic_store(&s_playing, true);
    atomic_store(&s_request, clip);
    return ESP_OK;
}

void action_stop(void)
{
    atomic_store(&s_request, -2);
}

bool action_is_playing(void)
{
    return atomic_load(&s_playing);
}

bool action_servos_ok(void)
{
    return atomic_load(&s_servos_ok);
}

bool action_pose(int16_t q_cdeg[ACTION_JOINTS])
{
    portENTER_CRITICAL(&s_pose_mux);
    bool ok = s_have_pose;
    if (ok) memcpy(q_cdeg, s_pose, sizeof(s_pose));
    portEXIT_CRITICAL(&s_pose_mux);
    return ok;
}
