/*
 * StaticQueue.hpp - a FreeRTOS queue of N items of POD type T whose control block and storage are members
 * (xQueueCreateStatic), so the heap is never touched. Items are copied by value; keep T small.
 */
#pragma once

#include <cstdint>
#include <type_traits>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

template <typename T, uint32_t N> class StaticQueue
{
    static_assert(std::is_trivially_copyable<T>::value, "queue items are copied with memcpy");

public:
    StaticQueue() = default;
    StaticQueue(const StaticQueue &) = delete;
    StaticQueue &operator=(const StaticQueue &) = delete;

    esp_err_t init()
    {
        if (handle_) return ESP_ERR_INVALID_STATE;
        handle_ = xQueueCreateStatic(N, sizeof(T), storage_, &control_);
        return handle_ ? ESP_OK : ESP_ERR_NO_MEM;
    }

    QueueHandle_t handle() const { return handle_; }

    /** Append; never blocks when `ticks` is 0. False if the queue is full. */
    bool send(const T &item, TickType_t ticks = 0) { return xQueueSend(handle_, &item, ticks) == pdTRUE; }
    /** Insert at the head (urgent commands). */
    bool send_front(const T &item, TickType_t ticks = 0) { return xQueueSendToFront(handle_, &item, ticks) == pdTRUE; }
    bool receive(T &item, TickType_t ticks = 0) { return xQueueReceive(handle_, &item, ticks) == pdTRUE; }
    /** For ISRs: always_inline so the code lands in the (IRAM) caller, not in a flash copy of the template. */
    __attribute__((always_inline)) bool send_from_isr(const T &item, BaseType_t *woken)
    {
        return xQueueSendFromISR(handle_, &item, woken) == pdTRUE;
    }
    void reset() { xQueueReset(handle_); }
    UBaseType_t waiting() const { return uxQueueMessagesWaiting(handle_); }
    UBaseType_t spaces() const { return uxQueueSpacesAvailable(handle_); }

private:
    QueueHandle_t handle_ = nullptr;
    StaticQueue_t control_;
    uint8_t storage_[N * sizeof(T)];
};
