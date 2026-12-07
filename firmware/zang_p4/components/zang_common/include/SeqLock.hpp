/*
 * SeqLock.hpp - one writer, many readers, no blocking on either side for the writer.
 * The real-time task publishes a snapshot with write(); any other task copies a consistent one with read().
 * The writer section is a short critical section (a memcpy of sizeof(T) bytes, about a microsecond), so a reader
 * of higher priority on the same core cannot preempt it half way and spin forever.
 * T must be trivially copyable.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "freertos/FreeRTOS.h"
#include "freertos/portmacro.h"

template <typename T> class SeqLock
{
    static_assert(std::is_trivially_copyable<T>::value, "SeqLock copies with memcpy");

public:
    SeqLock() { portMUX_INITIALIZE(&mux_); }
    SeqLock(const SeqLock &) = delete;
    SeqLock &operator=(const SeqLock &) = delete;

    /** Single writer only. */
    void write(const T &value)
    {
        portENTER_CRITICAL(&mux_);
        const uint32_t s = seq_.load(std::memory_order_relaxed);
        seq_.store(s + 1, std::memory_order_relaxed); // odd = write in progress
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(&data_, &value, sizeof(T));
        std::atomic_thread_fence(std::memory_order_release);
        seq_.store(s + 2, std::memory_order_release);
        portEXIT_CRITICAL(&mux_);
    }

    /** Any task. Retries while a write is in progress. */
    void read(T &out) const
    {
        uint32_t s0, s1;
        do
        {
            s0 = seq_.load(std::memory_order_acquire);
            std::memcpy(&out, &data_, sizeof(T));
            std::atomic_thread_fence(std::memory_order_acquire);
            s1 = seq_.load(std::memory_order_relaxed);
        } while ((s0 & 1u) || s0 != s1);
    }

private:
    mutable portMUX_TYPE mux_;
    std::atomic<uint32_t> seq_{0};
    T data_{};
};
