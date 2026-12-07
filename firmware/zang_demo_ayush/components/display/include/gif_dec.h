/*
 * gif_dec.h - small self-contained GIF89a/GIF87a decoder (pure C, no IDF).
 *
 * Works on a GIF file that is fully in memory. Frames are composed (disposal methods 0-3, transparency, local and
 * global palettes, interlace) into a caller-owned canvas of width x height RGB565 pixels in native byte order, so the
 * canvas can be handed to the display as it is. Typical use:
 *
 *     gif_t g;                                         // ~14 KB: heap, not stack
 *     if (gif_open(&g, data, len) == GIF_OK) {
 *         canvas = malloc(gif_canvas_bytes(&g));       // PSRAM is fine
 *         backup = malloc(gif_canvas_bytes(&g));       // only needed if a frame uses disposal 3; may be NULL
 *         gif_attach(&g, canvas, backup);
 *         while (gif_next_frame(&g, &delay_ms) == GIF_FRAME) show(canvas);   // GIF_END at the trailer
 *         gif_rewind(&g);                              // loop
 *     }
 */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

enum
{
    GIF_FRAME = 1, // a frame was composed into the canvas
    GIF_END = 0,   // trailer reached (or no more frames)
    GIF_OK = 0,    // gif_open
    GIF_ERR_FORMAT = -1,
    GIF_ERR_DATA = -2, // truncated or corrupt
    GIF_ERR_STATE = -3 // canvas not attached
};

typedef struct
{
    const uint8_t *data;
    size_t len;
    size_t pos;       // read position
    size_t first_pos; // first block after the global palette
    int width, height;
    int bg_index;
    int gct_n; // entries of the global palette (0 = none)
    uint16_t gct565[256];
    uint16_t *canvas, *backup;
    // previous frame, for its disposal method
    int prev_disposal, prev_x, prev_y, prev_w, prev_h;
    uint16_t prev_bg;
    int frames; // frames composed since open / rewind
    // LZW tables
    uint16_t prefix[4096];
    uint8_t suffix[4096];
    uint8_t stack[4097];
} gif_t;

/** Parse the header and the global palette. The file must outlive g. */
int gif_open(gif_t *g, const uint8_t *data, size_t len);
static inline size_t gif_canvas_bytes(const gif_t *g)
{
    return (size_t)g->width * (size_t)g->height * 2u;
}
/** Canvas (required) and backup (optional, same size; without it disposal 3 acts like 1). */
void gif_attach(gif_t *g, uint16_t *canvas, uint16_t *backup);
/** Decode the next frame into the canvas; its display time in ms (browser convention: < 20 ms becomes 100 ms) goes to
 * *delay_ms. Returns GIF_FRAME, GIF_END or a negative error (the canvas then holds a partial frame). */
int gif_next_frame(gif_t *g, int *delay_ms);
/** Back to the first frame with a cleared (black) canvas. */
void gif_rewind(gif_t *g);

#ifdef __cplusplus
}
#endif
