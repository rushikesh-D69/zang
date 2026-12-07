/*
 * Imu.hpp - optional QMI8658 6-axis IMU with a complementary attitude filter (roll/pitch; yaw = gyro integral).
 * Hardware: I2C master (the shared board bus). Compiled to a stub unless CONFIG_ZANG_IMU_ENABLE (board v0.0.1 has
 * none). Task: "imu" at CONFIG_ZANG_IMU_RATE_HZ publishes a snapshot through a SeqLock; get() is safe from any task.
 */
#pragma once

#include "Board.hpp"
#include "SeqLock.hpp"
#include "driver/i2c_master.h"
#include "esp_err.h"
#include "zang_tasks.h"

struct ImuState
{
    float rpy_rad[3]; // roll, pitch, yaw (yaw drifts: no magnetometer)
    float gyro_dps[3];
    float acc_g[3];
    bool valid;
};

class Imu
{
public:
    explicit Imu(Board &board) : board_(board) {}
    ~Imu() = default;
    Imu(const Imu &) = delete;
    Imu &operator=(const Imu &) = delete;

    /** ESP_ERR_NOT_SUPPORTED when disabled in Kconfig or I2C is unassigned; ESP_ERR_NOT_FOUND if no sensor answers. */
    esp_err_t init();
    /** Latest filtered state. Safe from any task. */
    esp_err_t get(ImuState *out) const;
    void log_stack_marks() const;

private:
    static void task_entry(void *arg);
    void run();
    esp_err_t write_reg(uint8_t reg, uint8_t value);
    esp_err_t read_reg(uint8_t reg, uint8_t *buf, size_t n);

    Board &board_;
    i2c_master_dev_handle_t dev_ = nullptr;
    SeqLock<ImuState> state_;
    bool running_ = false;
    StaticTask<ZANG_TASK_IMU> task_;
};
