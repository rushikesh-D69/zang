/*
 * display.h - GC9A01 round 240x240 chest display (SPI) that plays GIF files from the SD card.
 *
 * A "display" task owns the panel. display_gif_play() hands it a path; the task loads the GIF into PSRAM, decodes it
 * frame by frame and loops it with the GIF's own frame delays until another GIF or display_clear() replaces it.
 */
#pragma once

#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Set up SPI, the panel and the backlight, and start the display task. The screen starts black. */
esp_err_t display_init(void);

/** Loop the GIF at path (e.g. "/sdcard/zang/GIF/Waving.gif"). Returns once the GIF is loaded and its first frame is
 *  about to be drawn (about 1 s for a 2 MB file), so audio / action started right after are in sync. A missing or
 *  broken file is logged and leaves the screen black. */
esp_err_t display_gif_play(const char *path);

/** Stop the animation and fill the screen with an RGB565 colour (0 = black). */
esp_err_t display_clear(uint16_t rgb565);

/** Backlight 0..100 %. */
esp_err_t display_backlight(uint8_t percent);

#ifdef __cplusplus
}
#endif
