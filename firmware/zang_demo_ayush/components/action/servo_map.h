/* Servo map (joint order of ai_stack/config/robot.json): IDs and the zang_p4 demo calibration (ai_stack/config/demo.json). */

/* Servo map, joint order of robot.json (= the action clips' joint order). Model angle q (rad) -> servo ticks:
 *     ticks = zero_ticks + sign * q * SERVO_TICKS_PER_REV / (2 pi)       (home-relative demo calibration)
 * Commands stay inside [lower_rad, upper_rad] and move at most vmax_rad_s. Included only by action.c. */
#pragma once
#include <stdint.h>

#define SERVO_TICKS_PER_REV 4096
#define SERVO_TICK_MAX 4095

typedef struct
{
    const char *name;
    uint8_t id;
    int16_t zero_ticks;
    int8_t sign;
    float lower_rad, upper_rad, home_rad, vmax_rad_s;
} servo_joint_t;

static const servo_joint_t SERVO_MAP[15] = {
    {"waist_yaw", 1, 2061, 1, -3.160791f, 3.122394f, 0.000000f, 2.000f},
    {"left_hip_roll", 2, 884, -1, -4.927064f, 1.356121f, 0.000000f, 1.500f},
    {"left_hip_pitch", 3, 1308, -1, -4.276057f, 2.007129f, -0.500000f, 1.500f},
    {"left_knee_pitch", 4, 903, 1, -1.385791f, 4.897394f, -0.500000f, 1.500f},
    {"left_ankle_roll", 5, 980, 1, -1.502728f, 4.780457f, 0.000000f, 1.500f},
    {"right_hip_roll", 6, 942, -1, -4.838053f, 1.445133f, 0.000000f, 1.500f},
    {"right_hip_pitch", 7, 848, 1, -1.300270f, 4.982915f, -0.500000f, 1.500f},
    {"right_knee_pitch", 8, 1270, -1, -4.335398f, 1.947787f, -0.500000f, 1.500f},
    {"right_ankle_roll", 9, 1047, 1, -1.605703f, 4.677482f, 0.000000f, 1.500f},
    {"left_shoulder_pitch", 10, 1004, 1, -1.539380f, 4.743805f, 0.000000f, 4.000f},
    {"left_shoulder_roll", 11, 674, -1, -5.249950f, 1.033235f, 0.000000f, 4.000f},
    {"left_elbow", 12, 1033, -1, -4.698426f, 1.584759f, 0.000000f, 4.000f},
    {"right_shoulder_pitch", 13, 1015, -1, -4.726352f, 1.556834f, 0.000000f, 4.000f},
    {"right_shoulder_roll", 14, 4088, -1, -0.012217f, 6.270968f, 0.000000f, 4.000f},
    {"right_elbow", 15, 1019, -1, -4.719370f, 1.563815f, 0.000000f, 4.000f},
};
