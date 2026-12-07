/*
 * ppa_plan.h - geometry for the PPA scale-rotate-mirror engine (pure C, host-tested).
 *
 * The PPA scales by a factor with 1/16 resolution (scale = int + frag/16) and the output block is
 * floor(in * scale_x16 / 16) pixels. These helpers pick a factor, the source crop and the destination block so that
 * an image fits (whole image, bars) or covers (centre crop) a destination exactly, or report how much a "fit" has to
 * shrink because of the coarse factor, so the caller can fall back to the CPU scaler.
 */
#pragma once

#include <stdbool.h>
#include "canvas.h"

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct
    {
        int src_x, src_y, src_w, src_h; /* source block (the crop), in source pixels */
        int dst_x, dst_y, dst_w, dst_h; /* where the scaled block lands inside the dw x dh destination */
        int scale16_x, scale16_y;       /* scale factor in 1/16 units (PPA: scale_x = scale16_x / 16.0f) */
        int fill_permille;              /* FIT: size of the result versus the ideal fit, 1000 = exact; COVER: 1000 */
    } ppa_fit_t;

    /* Output length the PPA produces for `in` pixels at scale16/16 (as ppa_do_scale_rotate_mirror computes it). */
    int ppa_out_len(int in, int scale16);

    /*
     * IMG_FIT: the largest 1/16-multiple factor that keeps the whole image inside dw x dh; bars around it.
     * IMG_COVER: the smallest factor that fills dw x dh, with a centred source crop so the block is exactly dw x dh.
     * IMG_STRETCH is not supported (returns false), nor are non-positive sizes or a factor outside 1/16 .. 255.
     */
    bool ppa_fit_plan(int sw, int sh, int dw, int dh, img_fit_t mode, ppa_fit_t *out);

#ifdef __cplusplus
}
#endif
