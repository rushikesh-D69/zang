/* Ppa.cpp - PPA SRM / FILL / BLEND with completion callbacks. See Ppa.hpp. */
#include "Ppa.hpp"

#include <cstring>
#include "DmaBuffer.hpp"
#include "esp_attr.h"
#include "esp_cache.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_timer.h"

static const char *TAG = "ppa";

Ppa::~Ppa()
{
    if (fill_) ppa_unregister_client(fill_);
    if (srm_) ppa_unregister_client(srm_);
    if (blend_) ppa_unregister_client(blend_);
}

/** Runs in the PPA interrupt: only wake the task that submitted the operation. */
bool IRAM_ATTR Ppa::on_done(ppa_client_handle_t client, ppa_event_data_t *event, void *user)
{
    BaseType_t woken = pdFALSE;
    Ppa *self = static_cast<Ppa *>(user);
    if (self->owner_) vTaskNotifyGiveFromISR(self->owner_, &woken);
    return woken == pdTRUE;
}

esp_err_t Ppa::register_client(ppa_operation_t type, ppa_client_handle_t *out)
{
    ppa_client_config_t cc = {};
    cc.oper_type = type;
    cc.max_pending_trans_num = 1;
    cc.data_burst_length = PPA_DATA_BURST_LENGTH_128;
    ESP_RETURN_ON_ERROR(ppa_register_client(&cc, out), TAG, "register client");
    ppa_event_callbacks_t cbs = {};
    cbs.on_trans_done = on_done;
    esp_err_t err = ppa_client_register_event_callbacks(*out, &cbs);
    if (err != ESP_OK)
    {
        ppa_unregister_client(*out);
        *out = nullptr;
    }
    return err;
}

esp_err_t Ppa::wait_done(Op op, int64_t t0)
{
    if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(200)) == 0) return ESP_ERR_TIMEOUT;
    last_us_[op] = (uint32_t)(esp_timer_get_time() - t0);
    return ESP_OK;
}

/** Write the CPU's pending data of the destination rows back to memory: the PPA driver invalidates those lines. */
void Ppa::sync_rows(void *buf, int pic_w, int y, int h, int bytes_per_px)
{
    uint8_t *p = static_cast<uint8_t *>(buf) + (size_t)y * pic_w * bytes_per_px;
    esp_cache_msync(p, (size_t)h * pic_w * bytes_per_px, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
}

esp_err_t Ppa::fill(void *dst, size_t dst_bytes, int pic_w, int pic_h, int x, int y, int w, int h, uint16_t word)
{
    if (!fill_) return ESP_ERR_NOT_SUPPORTED;
    ppa_fill_oper_config_t c = {};
    c.out.buffer = dst;
    c.out.buffer_size = (uint32_t)dst_bytes;
    c.out.pic_w = pic_w;
    c.out.pic_h = pic_h;
    c.out.block_offset_x = x;
    c.out.block_offset_y = y;
    c.out.fill_cm = PPA_FILL_COLOR_MODE_RGB565;
    c.fill_block_w = w;
    c.fill_block_h = h;
    c.fill_color_val = word; // raw pixel word: the engine writes it as is in RGB565 (verified by self_check)
    c.mode = PPA_TRANS_MODE_NON_BLOCKING;
    c.user_data = this;
    owner_ = xTaskGetCurrentTaskHandle();
    ulTaskNotifyTake(pdTRUE, 0);
    const int64_t t0 = esp_timer_get_time();
    ESP_RETURN_ON_ERROR(ppa_do_fill(fill_, &c), TAG, "fill");
    return wait_done(OP_FILL, t0);
}

esp_err_t Ppa::copy(const void *src, int src_w, int src_h, int x, int y, int w, int h, void *dst, size_t dst_bytes,
                    bool byte_swap, int dst_pic_w, int dst_pic_h, int dst_x, int dst_y)
{
    if (!srm_) return ESP_ERR_NOT_SUPPORTED;
    if (!dst_pic_w) dst_pic_w = w;
    if (!dst_pic_h) dst_pic_h = h;
    ppa_srm_oper_config_t c = {};
    c.in.buffer = src;
    c.in.pic_w = src_w;
    c.in.pic_h = src_h;
    c.in.block_w = w;
    c.in.block_h = h;
    c.in.block_offset_x = x;
    c.in.block_offset_y = y;
    c.in.srm_cm = PPA_SRM_COLOR_MODE_RGB565;
    c.out.buffer = dst;
    c.out.buffer_size = (uint32_t)dst_bytes;
    c.out.pic_w = dst_pic_w;
    c.out.pic_h = dst_pic_h;
    c.out.block_offset_x = dst_x;
    c.out.block_offset_y = dst_y;
    c.out.srm_cm = PPA_SRM_COLOR_MODE_RGB565;
    c.rotation_angle = PPA_SRM_ROTATION_ANGLE_0;
    c.scale_x = 1.0f;
    c.scale_y = 1.0f;
    c.byte_swap = byte_swap;
    c.mode = PPA_TRANS_MODE_NON_BLOCKING;
    c.user_data = this;
    sync_rows(dst, dst_pic_w, dst_y, h, 2);
    owner_ = xTaskGetCurrentTaskHandle();
    ulTaskNotifyTake(pdTRUE, 0);
    const int64_t t0 = esp_timer_get_time();
    ESP_RETURN_ON_ERROR(ppa_do_scale_rotate_mirror(srm_, &c), TAG, "copy");
    return wait_done(OP_SRM, t0);
}

esp_err_t Ppa::scale(const void *src, int src_w, int src_h, const ppa_fit_t &plan, void *dst, size_t dst_bytes,
                     int dst_w, int dst_h, bool byte_swap)
{
    if (!srm_) return ESP_ERR_NOT_SUPPORTED;
    ppa_srm_oper_config_t c = {};
    c.in.buffer = src;
    c.in.pic_w = src_w;
    c.in.pic_h = src_h;
    c.in.block_w = plan.src_w;
    c.in.block_h = plan.src_h;
    c.in.block_offset_x = plan.src_x;
    c.in.block_offset_y = plan.src_y;
    c.in.srm_cm = PPA_SRM_COLOR_MODE_RGB565;
    c.out.buffer = dst;
    c.out.buffer_size = (uint32_t)dst_bytes;
    c.out.pic_w = dst_w;
    c.out.pic_h = dst_h;
    c.out.block_offset_x = plan.dst_x;
    c.out.block_offset_y = plan.dst_y;
    c.out.srm_cm = PPA_SRM_COLOR_MODE_RGB565;
    c.rotation_angle = PPA_SRM_ROTATION_ANGLE_0;
    c.scale_x = plan.scale16_x / 16.0f;
    c.scale_y = plan.scale16_y / 16.0f;
    c.byte_swap = byte_swap;
    c.mode = PPA_TRANS_MODE_NON_BLOCKING;
    c.user_data = this;
    sync_rows(dst, dst_w, plan.dst_y, plan.dst_h, 2);
    owner_ = xTaskGetCurrentTaskHandle();
    ulTaskNotifyTake(pdTRUE, 0);
    const int64_t t0 = esp_timer_get_time();
    ESP_RETURN_ON_ERROR(ppa_do_scale_rotate_mirror(srm_, &c), TAG, "scale");
    return wait_done(OP_SRM, t0);
}

esp_err_t Ppa::blend(const void *bg, int bg_w, int bg_h, int x, int y, const void *fg_argb, int w, int h, void *out,
                     size_t out_bytes, bool bg_byte_swap)
{
    if (!blend_) return ESP_ERR_NOT_SUPPORTED;
    ppa_blend_oper_config_t c = {};
    c.in_bg.buffer = bg;
    c.in_bg.pic_w = bg_w;
    c.in_bg.pic_h = bg_h;
    c.in_bg.block_w = w;
    c.in_bg.block_h = h;
    c.in_bg.block_offset_x = x;
    c.in_bg.block_offset_y = y;
    c.in_bg.blend_cm = PPA_BLEND_COLOR_MODE_RGB565;
    c.in_fg.buffer = fg_argb;
    c.in_fg.pic_w = w;
    c.in_fg.pic_h = h;
    c.in_fg.block_w = w;
    c.in_fg.block_h = h;
    c.in_fg.blend_cm = PPA_BLEND_COLOR_MODE_ARGB8888;
    c.out.buffer = out;
    c.out.buffer_size = (uint32_t)out_bytes;
    c.out.pic_w = w;
    c.out.pic_h = h;
    c.out.blend_cm = PPA_BLEND_COLOR_MODE_RGB565;
    c.bg_byte_swap = bg_byte_swap;
    c.bg_alpha_update_mode = PPA_ALPHA_NO_CHANGE;
    c.fg_alpha_update_mode = PPA_ALPHA_NO_CHANGE;
    c.mode = PPA_TRANS_MODE_NON_BLOCKING;
    c.user_data = this;
    sync_rows(out, w, 0, h, 2);
    owner_ = xTaskGetCurrentTaskHandle();
    ulTaskNotifyTake(pdTRUE, 0);
    const int64_t t0 = esp_timer_get_time();
    ESP_RETURN_ON_ERROR(ppa_do_blend(blend_, &c), TAG, "blend");
    return wait_done(OP_BLEND, t0);
}

// ------------------------------------------------------------------ bring-up and verification

esp_err_t Ppa::init()
{
    if (register_client(PPA_OPERATION_FILL, &fill_) != ESP_OK) ESP_LOGW(TAG, "PPA fill unavailable: CPU fill");
    if (register_client(PPA_OPERATION_SRM, &srm_) != ESP_OK) ESP_LOGW(TAG, "PPA SRM unavailable: CPU scale and copy");
    if (register_client(PPA_OPERATION_BLEND, &blend_) != ESP_OK) ESP_LOGW(TAG, "PPA blend unavailable: CPU text");
    self_check();
    ESP_LOGI(TAG, "PPA fill %s, SRM %s, blend %s", fill_ ? "ok" : "off", srm_ ? "ok" : "off", blend_ ? "ok" : "off");
    return ESP_OK;
}

/** The register semantics were read from the driver, not run on hardware: prove them on a 32 x 32 picture. */
void Ppa::self_check()
{
    constexpr int N = 32;
    DmaBuffer a, b, fg;
    if (a.alloc(N * N * 2, MALLOC_CAP_SPIRAM) != ESP_OK || b.alloc(N * N * 2, MALLOC_CAP_SPIRAM) != ESP_OK ||
        fg.alloc(N * N * 4, MALLOC_CAP_SPIRAM) != ESP_OK)
    {
        ESP_LOGW(TAG, "self-check buffers unavailable: PPA off");
        ppa_client_handle_t *const clients[3] = {&fill_, &srm_, &blend_};
        for (ppa_client_handle_t *c : clients)
        {
            if (*c) ppa_unregister_client(*c);
            *c = nullptr;
        }
        return;
    }
    auto disable = [](ppa_client_handle_t &c, const char *what, uint32_t got, uint32_t want)
    {
        ESP_LOGW(TAG, "PPA %s check failed (got 0x%04x, want 0x%04x): using the CPU path", what, (unsigned)got,
                 (unsigned)want);
        ppa_unregister_client(c);
        c = nullptr;
    };

    if (fill_)
    {
        const uint16_t word = 0xBEEF;
        esp_err_t err = fill(a.data(), a.capacity(), N, N, 0, 0, N, N, word);
        a.dma_wrote();
        if (err != ESP_OK)
            disable(fill_, "fill", 0xFFFF0000u | (uint32_t)err, word);
        else if (a.px()[0] != word || a.px()[N * N - 1] != word)
            disable(fill_, "fill", a.px()[0], word);
    }
    if (srm_)
    {
        for (int i = 0; i < N * N; i++)
            a.px()[i] = (uint16_t)(0x1234 + i * 7);
        a.cpu_wrote();
        const int x = 4, y = 3, w = 16, h = 10;
        esp_err_t err = copy(a.data(), N, N, x, y, w, h, b.data(), b.capacity(), false);
        b.dma_wrote();
        bool ok = err == ESP_OK;
        for (int r = 0; ok && r < h; r++)
        {
            for (int c = 0; c < w; c++)
                ok = ok && b.px()[r * w + c] == a.px()[(y + r) * N + x + c];
        }
        if (!ok) disable(srm_, "SRM copy", b.px()[0], a.px()[y * N + x]);
    }
    if (srm_)
    {
        a.px()[0] = 0x1234;
        a.cpu_wrote();
        esp_err_t err = copy(a.data(), N, N, 0, 0, 16, 8, b.data(), b.capacity(), true);
        b.dma_wrote();
        if (err != ESP_OK || b.px()[0] != 0x3412) disable(srm_, "SRM byte swap", b.px()[0], 0x3412);
    }
    if (blend_)
    {
        // opaque white over black must give white, fully transparent must leave black
        uint32_t *f = static_cast<uint32_t *>(fg.data());
        for (int i = 0; i < N * N; i++)
            f[i] = i < N * N / 2 ? 0xFFFFFFFFu : 0x00000000u;
        fg.cpu_wrote();
        memset(a.data(), 0, a.capacity());
        a.cpu_wrote();
        esp_err_t err = blend(a.data(), N, N, 0, 0, fg.data(), N, N, b.data(), b.capacity(), true);
        b.dma_wrote();
        const uint16_t first = b.px()[0], last = b.px()[N * N - 1];
        if (err != ESP_OK || first != 0xFFFF || last != 0x0000) disable(blend_, "blend", first, 0xFFFF);
    }
}
