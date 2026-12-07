/*
 * zang_tasks.h - the ONE place that sets FreeRTOS task names, stacks, priorities and cores.
 * Rule: no xTaskCreate* call in the firmware may use literal numbers; every task is declared here and created with
 * StaticTask<ZANG_TASK_x> (static allocation: TCB and stack are members of the owning module).
 *
 * Core 1 is reserved for the hard-real-time motion loop. Core 0 runs networking, audio, camera, display and the app.
 * Priorities: higher = more urgent. ESP-Hosted / lwIP tasks run at about 18-23 on core 0.
 * Modules that own a StaticTask must live in static storage (internal RAM), never in PSRAM.
 */
#pragma once

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#ifndef __cplusplus
#error "zang_tasks.h is C++ only: tasks belong to the C++ module classes"
#endif

#include <cstdint>
#include "esp_check.h"
#include "esp_err.h"

struct TaskDef
{
    const char *name;
    uint32_t stack_bytes;
    UBaseType_t priority;
    BaseType_t core; // 0, 1, or tskNO_AFFINITY
};

// clang-format off
//                                           name           stack  prio  core
inline constexpr TaskDef ZANG_TASK_MOTION      {"motion",      6144, 22, 1};
inline constexpr TaskDef ZANG_TASK_IMU         {"imu",         4096, 21, 0};
inline constexpr TaskDef ZANG_TASK_AUDIO_OUT   {"audio_out",   6144, 19, 0};
inline constexpr TaskDef ZANG_TASK_AUDIO_IN    {"audio_in",    4096, 18, 0};
inline constexpr TaskDef ZANG_TASK_LINK_UDP    {"zlink_udp",   6144, 16, 0};
inline constexpr TaskDef ZANG_TASK_LINK_USB   {"zlink_usb",   6144, 15, 0};
inline constexpr TaskDef ZANG_TASK_STATE_TX    {"state_tx",    4096, 14, 0};
inline constexpr TaskDef ZANG_TASK_DEMO        {"demo",        4096, 13, 0}; // demo build only
inline constexpr TaskDef ZANG_TASK_LINK_TCP    {"zlink_tcp",   6144, 12, 0};
inline constexpr TaskDef ZANG_TASK_APP_EVENTS  {"app_evt",     4096, 10, 0};
inline constexpr TaskDef ZANG_TASK_CAMERA      {"camera",      6144,  8, 0};
inline constexpr TaskDef ZANG_TASK_DISPLAY     {"display",     6144,  6, 0};
inline constexpr TaskDef ZANG_TASK_MOTION_FILE {"motion_file", 4096,  5, 0};
// clang-format on

/**
 * A task whose TCB and stack live inside this object (xTaskCreateStaticPinnedToCore). Not copyable.
 * Usage: `StaticTask<ZANG_TASK_MOTION> task_;` ... `task_.start(&Motion::task_entry, this)`.
 */
template <const TaskDef &DEF> class StaticTask
{
public:
    StaticTask() = default;
    StaticTask(const StaticTask &) = delete;
    StaticTask &operator=(const StaticTask &) = delete;

    esp_err_t start(TaskFunction_t fn, void *arg)
    {
        if (handle_) return ESP_ERR_INVALID_STATE;
        handle_ = xTaskCreateStaticPinnedToCore(fn, DEF.name, STACK_WORDS, arg, DEF.priority, stack_, &tcb_, DEF.core);
        return handle_ ? ESP_OK : ESP_ERR_NO_MEM;
    }

    TaskHandle_t handle() const { return handle_; }

    /** Smallest amount of stack (bytes) that was ever free; 0 if the task was never started. */
    uint32_t stack_free_min() const
    {
        return handle_ ? uxTaskGetStackHighWaterMark(handle_) * (uint32_t)sizeof(StackType_t) : 0;
    }

    static constexpr uint32_t stack_size() { return DEF.stack_bytes; }
    static constexpr const char *name() { return DEF.name; }

private:
    static constexpr uint32_t STACK_WORDS = DEF.stack_bytes / sizeof(StackType_t);
    StaticTask_t tcb_;
    alignas(16) StackType_t stack_[STACK_WORDS];
    TaskHandle_t handle_ = nullptr;
};
