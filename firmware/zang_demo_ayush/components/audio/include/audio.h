/*
 * audio.h - speaker: plays 16-bit PCM WAV files (mono or stereo, up to 48 kHz) from the SD card through I2S to the
 * NS4168 class-D amp. An "audio" task streams the file; calls return at once.
 */
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Set up I2S and start the audio task. */
esp_err_t audio_init(void);

/** Play a WAV file (stops what is playing). Returns once the task has the request; a bad file is logged. */
esp_err_t audio_play_wav(const char *path);

/** Stop playback. */
void audio_stop(void);

/** True from audio_play_wav() until the file has been played (or failed to open). */
bool audio_is_playing(void);

/** Volume 0..100 %. */
void audio_set_volume(uint8_t percent);

#ifdef __cplusplus
}
#endif
