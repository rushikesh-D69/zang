/*
 * JpegDecoder.hpp - JPEG -> RGB565 on the ESP32-P4 hardware JPEG codec (decoder), for DISPLAY_IMAGE and the camera
 * preview. Baseline JPEG only (the hardware does not decode progressive files). The driver call is blocking (this
 * IDF version has no completion callback for the codec); it sleeps on the codec's own semaphore, not in a poll loop.
 *
 * decode() returns a view of the decoder's single output buffer (RGB565, native byte order, stride a multiple of 16).
 * The view stays valid until the next decode(); hold lock()/unlock() around decode + use so two tasks cannot overlap.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

struct DecodedImage
{
    const uint16_t *px; // RGB565, native byte order
    int width, height;  // visible pixels
    int stride, rows;   // allocated pixels per line / lines (16-aligned): the picture the DMA wrote
};

class JpegDecoder
{
public:
    JpegDecoder() = default;
    ~JpegDecoder();
    JpegDecoder(const JpegDecoder &) = delete;
    JpegDecoder &operator=(const JpegDecoder &) = delete;

    esp_err_t init();
    bool ready() const { return dec_ != nullptr; }
    void lock() { xSemaphoreTake(lock_, portMAX_DELAY); }
    void unlock() { xSemaphoreGive(lock_); }

    /** Caller holds lock(). ESP_ERR_INVALID_ARG for a stream the decoder cannot parse or larger than 1280x720. */
    esp_err_t decode(const uint8_t *jpg, size_t len, DecodedImage *out);

    /** Allocator for DISPLAY_IMAGE reassembly buffers (cache-line aligned, DMA-capable PSRAM) and its release. */
    static void *alloc_input(size_t n);
    static void free_input(void *p);

private:
    void *dec_ = nullptr; // jpeg_decoder_handle_t
    uint16_t *out_ = nullptr;
    size_t out_cap_ = 0;
    SemaphoreHandle_t lock_ = nullptr;
    StaticSemaphore_t lock_buf_;
};
