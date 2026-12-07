/*
 * RpcQueue.hpp - command queue from many caller tasks to ONE worker task, with an optional synchronous reply.
 *
 *   caller:  post(cmd)          fire and forget (never blocks when the queue has room)
 *            call(cmd, ticks)   enqueue and wait until the worker has executed it; returns the worker's esp_err_t
 *   worker:  poll(item, ticks)  take the next command; after executing it call reply(item, result) if item.seq != 0
 *
 * The worker never blocks on a caller: reply() only gives a semaphore. Callers are serialised among themselves by a
 * mutex that the worker never takes, so a slow caller cannot stall the worker. A reply that arrives after its caller
 * timed out carries an old sequence number and is ignored by the next call.
 * Cmd must be trivially copyable and small.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include "StaticQueue.hpp"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

template <typename Cmd, uint32_t N> class RpcQueue
{
public:
    struct Item
    {
        Cmd cmd;
        uint32_t seq; // 0 = no reply wanted
    };

    RpcQueue() = default;
    RpcQueue(const RpcQueue &) = delete;
    RpcQueue &operator=(const RpcQueue &) = delete;

    esp_err_t init()
    {
        esp_err_t err = queue_.init();
        if (err != ESP_OK) return err;
        caller_lock_ = xSemaphoreCreateMutexStatic(&caller_lock_buf_);
        done_ = xSemaphoreCreateBinaryStatic(&done_buf_);
        return (caller_lock_ && done_) ? ESP_OK : ESP_ERR_NO_MEM;
    }

    QueueHandle_t handle() const { return queue_.handle(); }

    /** Optional: called (from the caller's task) after every successful enqueue, to wake a worker that sleeps. */
    using Doorbell = void (*)(void *ctx);
    void set_doorbell(Doorbell bell, void *ctx)
    {
        bell_ctx_ = ctx;
        bell_ = bell;
    }

    // ---- caller side

    /** ESP_ERR_NO_MEM if the queue is full. */
    esp_err_t post(const Cmd &cmd, bool urgent = false)
    {
        Item it{cmd, 0};
        if (!(urgent ? queue_.send_front(it) : queue_.send(it))) return ESP_ERR_NO_MEM;
        ring();
        return ESP_OK;
    }

    esp_err_t call(const Cmd &cmd, TickType_t timeout = pdMS_TO_TICKS(500))
    {
        if (xSemaphoreTake(caller_lock_, timeout) != pdTRUE) return ESP_ERR_TIMEOUT;
        const uint32_t seq = ++seq_;
        Item it{cmd, seq ? seq : (seq_ = 1)};
        esp_err_t result = ESP_ERR_NO_MEM;
        if (queue_.send(it, 0))
        {
            ring();
            result = ESP_ERR_TIMEOUT;
            const TickType_t t0 = xTaskGetTickCount();
            for (;;)
            {
                const TickType_t used = xTaskGetTickCount() - t0;
                if (used >= timeout || xSemaphoreTake(done_, timeout - used) != pdTRUE) break;
                if (reply_seq_.load() == it.seq)
                {
                    result = reply_result_.load();
                    break;
                }
            }
        }
        xSemaphoreGive(caller_lock_);
        return result;
    }

    // ---- worker side

    bool poll(Item &item, TickType_t ticks = 0) { return queue_.receive(item, ticks); }

    void reply(const Item &item, esp_err_t result)
    {
        if (!item.seq) return;
        reply_result_.store(result);
        reply_seq_.store(item.seq);
        xSemaphoreGive(done_);
    }

    void reset() { queue_.reset(); }

private:
    void ring()
    {
        if (bell_) bell_(bell_ctx_);
    }

    Doorbell bell_ = nullptr;
    void *bell_ctx_ = nullptr;
    StaticQueue<Item, N> queue_;
    StaticSemaphore_t caller_lock_buf_, done_buf_;
    SemaphoreHandle_t caller_lock_ = nullptr, done_ = nullptr;
    uint32_t seq_ = 0; // protected by caller_lock_
    std::atomic<uint32_t> reply_seq_{0};
    std::atomic<esp_err_t> reply_result_{ESP_OK};
};
