/*
 * DmaBuffer.hpp - cache-line aligned buffer for CPU <-> DMA hand-off (PPA, JPEG, SPI, 2D-DMA).
 * Alignment comes from esp_cache_get_alignment() for the memory type (PSRAM needs the L2 line, internal RAM the L1
 * line), size is rounded up to it, the memory is zeroed and written back so no dirty line can later overwrite what
 * a DMA engine wrote.
 *
 *   CPU writes, DMA reads:   cpu_wrote()  (cache -> memory) before starting the DMA
 *   DMA writes, CPU reads:   dma_wrote()  (invalidate)      before the CPU reads
 * PPA, JPEG and the SPI master driver already do this for the buffers passed to them; these two calls are for our
 * own CPU accesses between operations.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include "esp_cache.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_private/esp_cache_private.h"

class DmaBuffer
{
public:
    DmaBuffer() = default;
    DmaBuffer(const DmaBuffer &) = delete;
    DmaBuffer &operator=(const DmaBuffer &) = delete;
    ~DmaBuffer() { release(); }

    /** @param caps MALLOC_CAP_SPIRAM for frames, MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA for line buffers. */
    esp_err_t alloc(size_t bytes, uint32_t caps)
    {
        release();
        size_t align = 0;
        esp_err_t err = esp_cache_get_alignment(caps, &align);
        if (err != ESP_OK) return err;
        if (align < 4) align = 4;
        const size_t cap = (bytes + align - 1) / align * align;
        void *p = heap_caps_aligned_calloc(align, 1, cap, caps);
        if (!p) return ESP_ERR_NO_MEM;
        ptr_ = p;
        capacity_ = cap;
        align_ = align;
        esp_cache_msync(ptr_, capacity_, ESP_CACHE_MSYNC_FLAG_DIR_C2M);
        return ESP_OK;
    }

    void release()
    {
        heap_caps_free(ptr_);
        ptr_ = nullptr;
        capacity_ = 0;
    }

    void *data() { return ptr_; }
    const void *data() const { return ptr_; }
    uint16_t *px() { return static_cast<uint16_t *>(ptr_); }
    size_t capacity() const { return capacity_; }
    size_t alignment() const { return align_; }
    explicit operator bool() const { return ptr_ != nullptr; }

    /** CPU wrote [offset, offset + len): write the lines back before a DMA engine reads them. */
    esp_err_t cpu_wrote(size_t offset = 0, size_t len = SIZE_MAX)
    {
        return sync(offset, len, ESP_CACHE_MSYNC_FLAG_DIR_C2M | ESP_CACHE_MSYNC_FLAG_UNALIGNED);
    }
    /** A DMA engine wrote [offset, offset + len): drop stale cache lines before the CPU reads. */
    esp_err_t dma_wrote(size_t offset = 0, size_t len = SIZE_MAX)
    {
        return sync(offset, len, ESP_CACHE_MSYNC_FLAG_DIR_M2C);
    }

private:
    esp_err_t sync(size_t offset, size_t len, int flags)
    {
        if (!ptr_ || offset >= capacity_) return ESP_ERR_INVALID_ARG;
        if (len > capacity_ - offset) len = capacity_ - offset;
        if (!(flags & ESP_CACHE_MSYNC_FLAG_UNALIGNED))
        { // M2C needs the exact lines: widen the range to the cache line grid
            const size_t a = offset / align_ * align_;
            const size_t b = (offset + len + align_ - 1) / align_ * align_;
            offset = a;
            len = (b > capacity_ ? capacity_ : b) - a;
        }
        return esp_cache_msync(static_cast<uint8_t *>(ptr_) + offset, len, flags);
    }

    void *ptr_ = nullptr;
    size_t capacity_ = 0;
    size_t align_ = 4;
};
