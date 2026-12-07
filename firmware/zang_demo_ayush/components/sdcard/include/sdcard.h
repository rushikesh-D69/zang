/*
 * sdcard.h - the SD card (SDMMC slot 1, 4-bit) mounted as FAT at /sdcard. GIFs and WAVs are read from it with fopen().
 */
#pragma once

#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SDCARD_ROOT "/sdcard"

/** Mount the card at SDCARD_ROOT (no-op if mounted). */
esp_err_t sdcard_mount(void);

/** Mount, retrying every retry_ms until a card is there. */
void sdcard_mount_wait(int retry_ms);

bool sdcard_is_mounted(void);
void sdcard_unmount(void);

#ifdef __cplusplus
}
#endif
