/* The show: one row per item (action, title, audio, GIF). Edit freely: change a GIF or audio path here. */

/* THE show: per item the action, its voice line and its chest GIF, in play order. Every path is on the SD card. */
#pragma once

typedef struct
{
    const char *action; /* action clip name (components/action), played with action_play(action_find(...)) */
    const char *title;  /* short title, for the log */
    const char *audio;  /* 16 kHz mono PCM16 WAV */
    const char *gif;    /* raw 240x240 GIF */
} show_item_t;

#define SHOW_N_ITEMS 16

static const show_item_t SHOW_TABLE[SHOW_N_ITEMS] = {
    {"01_hello", "HELLO", "/sdcard/zang/show/01_hello.wav", "/sdcard/zang/GIF/Capsule_Reveal.gif"},
    {"02_wave_right", "WAVE", "/sdcard/zang/show/02_wave_right.wav", "/sdcard/zang/GIF/Waking_Up.gif"},
    {"03_arms_up", "ARMS UP", "/sdcard/zang/show/03_arms_up.wav", "/sdcard/zang/GIF/Ready_to_Move.gif"},
    {"04_look_around", "SCAN", "/sdcard/zang/show/04_look_around.wav", "/sdcard/zang/GIF/Observing.gif"},
    {"05_salute", "SALUTE", "/sdcard/zang/show/05_salute.wav", "/sdcard/zang/GIF/Wink.gif"},
    {"06_flex", "POWER", "/sdcard/zang/show/06_flex.wav", "/sdcard/zang/GIF/Movement_Complete.gif"},
    {"07_point_left", "TARGET LEFT", "/sdcard/zang/show/07_point_left.wav", "/sdcard/zang/GIF/Turning_Left.gif"},
    {"08_point_right", "TARGET RIGHT", "/sdcard/zang/show/08_point_right.wav", "/sdcard/zang/GIF/Turning_Right.gif"},
    {"09_clap", "APPLAUSE", "/sdcard/zang/show/09_clap.wav", "/sdcard/zang/GIF/Waving.gif"},
    {"10_squat", "STANCE", "/sdcard/zang/show/10_squat.wav", "/sdcard/zang/GIF/Idle_Face.gif"},
    {"11_sway", "RHYTHM", "/sdcard/zang/show/11_sway.wav", "/sdcard/zang/GIF/Curious_Listening.gif"},
    {"12_boxing", "COMBAT", "/sdcard/zang/show/12_boxing.wav", "/sdcard/zang/GIF/Detecting_Obstacle.gif"},
    {"13_stretch", "STRETCH", "/sdcard/zang/show/13_stretch.wav", "/sdcard/zang/GIF/Laughing.gif"},
    {"14_robot_dance", "ROBOT DANCE", "/sdcard/zang/show/14_robot_dance.wav", "/sdcard/zang/GIF/Ready_to_Move.gif"},
    {"15_victory", "VICTORY", "/sdcard/zang/show/15_victory.wav", "/sdcard/zang/GIF/Stop_Movement.gif"},
    {"16_finale", "FINALE", "/sdcard/zang/show/16_finale.wav", "/sdcard/zang/GIF/Waving.gif"},
};
