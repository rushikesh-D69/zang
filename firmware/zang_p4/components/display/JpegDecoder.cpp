/* JpegDecoder.cpp - hardware JPEG decode to RGB565. See JpegDecoder.hpp. */
#include "JpegDecoder.hpp"

#include "driver/jpeg_decode.h"
#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"

static const char *TAG = "jpeg";

namespace
{
constexpr uint32_t MAX_W = 1280;
constexpr uint32_t MAX_H = 720;
} // namespace

JpegDecoder::~JpegDecoder()
{
    if (dec_) jpeg_del_decoder_engine(static_cast<jpeg_decoder_handle_t>(dec_));
    heap_caps_free(out_);
}

void *JpegDecoder::alloc_input(size_t n)
{
    jpeg_decode_memory_alloc_cfg_t cfg = {.buffer_direction = JPEG_DEC_ALLOC_INPUT_BUFFER};
    size_t got = 0;
    return jpeg_alloc_decoder_mem(n, &cfg, &got);
}

void JpegDecoder::free_input(void *p)
{
    heap_caps_free(p);
}

esp_err_t JpegDecoder::init()
{
    lock_ = xSemaphoreCreateMutexStatic(&lock_buf_);
    ESP_RETURN_ON_FALSE(lock_, ESP_ERR_NO_MEM, TAG, "lock");
    const jpeg_decode_engine_cfg_t cfg = {.intr_priority = 0, .timeout_ms = 200};
    jpeg_decoder_handle_t dec = nullptr;
    esp_err_t err = jpeg_new_decoder_engine(&cfg, &dec);
    if (err == ESP_OK)
        dec_ = dec;
    else
        ESP_LOGW(TAG, "hardware JPEG decoder unavailable: %s (images and camera preview off)", esp_err_to_name(err));
    return err;
}

esp_err_t JpegDecoder::decode(const uint8_t *jpg, size_t len, DecodedImage *out)
{
    ESP_RETURN_ON_FALSE(jpg && len > 4 && out, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    ESP_RETURN_ON_FALSE(dec_, ESP_ERR_NOT_SUPPORTED, TAG, "no decoder");
    jpeg_decode_picture_info_t info;
    ESP_RETURN_ON_ERROR(jpeg_decoder_get_info(jpg, (uint32_t)len, &info), TAG, "bad JPEG header");
    ESP_RETURN_ON_FALSE(info.width >= 8 && info.height >= 8 && info.width <= MAX_W && info.height <= MAX_H,
                        ESP_ERR_INVALID_ARG, TAG, "unsupported size %lux%lu", (unsigned long)info.width,
                        (unsigned long)info.height);
    // the hardware writes whole 16x16 blocks
    const size_t stride = (info.width + 15u) & ~15u, rows = (info.height + 15u) & ~15u;
    const size_t need = stride * rows * 2;
    if (out_cap_ < need)
    {
        heap_caps_free(out_);
        out_ = nullptr;
        out_cap_ = 0;
        jpeg_decode_memory_alloc_cfg_t mc = {.buffer_direction = JPEG_DEC_ALLOC_OUTPUT_BUFFER};
        size_t got = 0;
        out_ = static_cast<uint16_t *>(jpeg_alloc_decoder_mem(need, &mc, &got));
        ESP_RETURN_ON_FALSE(out_, ESP_ERR_NO_MEM, TAG, "output buffer");
        out_cap_ = got;
    }
    jpeg_decode_cfg_t dc = {};
    dc.output_format = JPEG_DECODE_OUT_FORMAT_RGB565;
    dc.rgb_order = JPEG_DEC_RGB_ELEMENT_ORDER_BGR; // "BGR" = little-endian RGB565 (native uint16); "RGB" came out byte-swapped (neon camera preview)
    dc.conv_std = JPEG_YUV_RGB_CONV_STD_BT601;
    uint32_t out_len = 0;
    esp_err_t err = jpeg_decoder_process(static_cast<jpeg_decoder_handle_t>(dec_), &dc, jpg, (uint32_t)len,
                                         reinterpret_cast<uint8_t *>(out_), (uint32_t)out_cap_, &out_len);
    if (err != ESP_OK)
    {
        ESP_LOGW(TAG, "decode failed: %s (%lux%lu, %u bytes)", esp_err_to_name(err), (unsigned long)info.width,
                 (unsigned long)info.height, (unsigned)len);
        return err;
    }
    *out = {out_, (int)info.width, (int)info.height, (int)stride, (int)rows};
    return ESP_OK;
}
