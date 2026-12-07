/*
 * Ppa.hpp - the ESP32-P4 pixel-processing accelerator (PPA) for the display: scale / crop / byte-swap (SRM), solid
 * fills (FILL) and alpha blending (BLEND), all running on the 2D-DMA with the CPU free.
 *
 * Every call is synchronous for its caller but the transfer itself is non-blocking: it is submitted with
 * PPA_TRANS_MODE_NON_BLOCKING and a completion callback (ISR) that notifies the calling task, which sleeps until
 * then. One owner task at a time (the display task). Pixels are RGB565; the framebuffer is in panel byte order
 * (big-endian), so most operations swap bytes on the way.
 *
 * init() registers one client per operation type and then checks each block against a known pattern (fill word,
 * copy, byte swap, blend). A block that fails to register or to check out is switched off: its method returns
 * ESP_ERR_NOT_SUPPORTED and the display uses the CPU path instead.
 * Buffers: cache-line aligned (DmaBuffer); the PPA driver writes back / invalidates the windows it touches, and the
 * destination rows are written back here first so that stale CPU lines can never overwrite PPA output.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include "driver/ppa.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "ppa_plan.h"

class Ppa
{
public:
    enum Op : uint8_t
    {
        OP_FILL = 0,
        OP_SRM,
        OP_BLEND,
        OP_COUNT
    };

    Ppa() = default;
    ~Ppa();
    Ppa(const Ppa &) = delete;
    Ppa &operator=(const Ppa &) = delete;

    /** Registers the clients and verifies each block. Returns ESP_OK even if some blocks are off (see *_ok()). */
    esp_err_t init();
    bool fill_ok() const { return fill_ != nullptr; }
    bool srm_ok() const { return srm_ != nullptr; }
    bool blend_ok() const { return blend_ != nullptr; }

    /** Fill the w x h block at (x, y) of a pic_w x pic_h RGB565 picture with the raw 16-bit pixel `word`. */
    esp_err_t fill(void *dst, size_t dst_bytes, int pic_w, int pic_h, int x, int y, int w, int h, uint16_t word);
    /**
     * Copy the w x h block at (x, y) of src (src_w x src_h) into dst: 2D-DMA copy, optionally swapping the bytes of
     * every pixel. dst is a w x h picture, or (dst_pic_w x dst_pic_h) with the block landing at (dst_x, dst_y).
     */
    esp_err_t copy(const void *src, int src_w, int src_h, int x, int y, int w, int h, void *dst, size_t dst_bytes,
                   bool byte_swap = false, int dst_pic_w = 0, int dst_pic_h = 0, int dst_x = 0, int dst_y = 0);
    /** Scale the plan's source block of src (src_w x src_h pixels in memory) into the plan's block of dst. */
    esp_err_t scale(const void *src, int src_w, int src_h, const ppa_fit_t &plan, void *dst, size_t dst_bytes,
                    int dst_w, int dst_h, bool byte_swap);
    /** out = fg (ARGB8888, w x h) over the w x h block at (x, y) of bg (RGB565, bg_w x bg_h). out is a w x h picture.
     */
    esp_err_t blend(const void *bg, int bg_w, int bg_h, int x, int y, const void *fg_argb, int w, int h, void *out,
                    size_t out_bytes, bool bg_byte_swap);

    /** Duration of the last completed operation of that kind (microseconds), for the self-test log. */
    uint32_t last_us(Op op) const { return last_us_[op]; }

private:
    static bool on_done(ppa_client_handle_t client, ppa_event_data_t *event, void *user);
    esp_err_t wait_done(Op op, int64_t t0);
    esp_err_t register_client(ppa_operation_t type, ppa_client_handle_t *out);
    void self_check();
    void sync_rows(void *buf, int pic_w, int y, int h, int bytes_per_px);

    ppa_client_handle_t fill_ = nullptr, srm_ = nullptr, blend_ = nullptr;
    TaskHandle_t owner_ = nullptr;
    uint32_t last_us_[OP_COUNT] = {};
};
