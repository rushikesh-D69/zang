/* Imu.cpp - QMI8658 driver + complementary filter. init() is a stub unless CONFIG_ZANG_IMU_ENABLE. */
#include "Imu.hpp"

#include <cmath>
#include "board.h"
#include "esp_check.h"
#include "esp_log.h"
#include "sdkconfig.h"

static const char *TAG = "imu";

esp_err_t Imu::get(ImuState *out) const
{
    ESP_RETURN_ON_FALSE(out, ESP_ERR_INVALID_ARG, TAG, "null");
    state_.read(*out);
    return running_ ? ESP_OK : ESP_ERR_NOT_SUPPORTED;
}

void Imu::log_stack_marks() const
{
    if (running_)
        ESP_LOGI(TAG, "stack free min: %s %u B of %u", task_.name(), (unsigned)task_.stack_free_min(),
                 (unsigned)task_.stack_size());
}

#if !CONFIG_ZANG_IMU_ENABLE

esp_err_t Imu::init()
{
    ESP_LOGI(TAG, "no IMU configured (board v0.0.1): STATE reports rpy = n/a");
    return ESP_ERR_NOT_SUPPORTED;
}
void Imu::task_entry(void *arg) {}
void Imu::run() {}
esp_err_t Imu::write_reg(uint8_t reg, uint8_t value)
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Imu::read_reg(uint8_t reg, uint8_t *buf, size_t n)
{
    return ESP_ERR_NOT_SUPPORTED;
}

#else

#include "esp_check.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace
{
constexpr uint8_t REG_WHO_AM_I = 0x00;
constexpr uint8_t REG_CTRL1 = 0x02;
constexpr uint8_t REG_CTRL2 = 0x03;
constexpr uint8_t REG_CTRL3 = 0x04;
constexpr uint8_t REG_CTRL7 = 0x08;
constexpr uint8_t REG_AX_L = 0x35;
constexpr uint8_t WHO_AM_I_VAL = 0x05;
constexpr float ACC_LSB_G = 4096.0f; // +-8 g
constexpr float GYR_LSB_DPS = 64.0f; // +-512 dps
constexpr float ALPHA = 0.98f;       // complementary filter: gyro weight
constexpr float DEG2RAD = 0.0174532925f;
} // namespace

esp_err_t Imu::write_reg(uint8_t reg, uint8_t value)
{
    uint8_t b[2] = {reg, value};
    return i2c_master_transmit(dev_, b, 2, 20);
}

esp_err_t Imu::read_reg(uint8_t reg, uint8_t *buf, size_t n)
{
    return i2c_master_transmit_receive(dev_, &reg, 1, buf, n, 20);
}

void Imu::task_entry(void *arg)
{
    static_cast<Imu *>(arg)->run();
}

void Imu::run()
{
    const float dt = 1.0f / CONFIG_ZANG_IMU_RATE_HZ;
    TickType_t wake = xTaskGetTickCount();
    ImuState s = {};
    for (;;)
    {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(1000 / CONFIG_ZANG_IMU_RATE_HZ));
        uint8_t b[12];
        if (read_reg(REG_AX_L, b, sizeof(b)) != ESP_OK) continue;
        for (int i = 0; i < 3; i++)
        {
            s.acc_g[i] = (int16_t)(b[2 * i] | (b[2 * i + 1] << 8)) / ACC_LSB_G;
            s.gyro_dps[i] = (int16_t)(b[6 + 2 * i] | (b[7 + 2 * i] << 8)) / GYR_LSB_DPS;
        }
        float acc_roll = atan2f(s.acc_g[1], s.acc_g[2]);
        float acc_pitch = atan2f(-s.acc_g[0], sqrtf(s.acc_g[1] * s.acc_g[1] + s.acc_g[2] * s.acc_g[2]));
        if (!s.valid)
        {
            s.rpy_rad[0] = acc_roll;
            s.rpy_rad[1] = acc_pitch;
            s.valid = true;
        }
        else
        {
            s.rpy_rad[0] = ALPHA * (s.rpy_rad[0] + s.gyro_dps[0] * DEG2RAD * dt) + (1 - ALPHA) * acc_roll;
            s.rpy_rad[1] = ALPHA * (s.rpy_rad[1] + s.gyro_dps[1] * DEG2RAD * dt) + (1 - ALPHA) * acc_pitch;
        }
        s.rpy_rad[2] += s.gyro_dps[2] * DEG2RAD * dt;
        state_.write(s);
    }
}

esp_err_t Imu::init()
{
    i2c_master_bus_handle_t bus;
    ESP_RETURN_ON_ERROR(board_.i2c_bus(&bus), TAG, "i2c");
    i2c_device_config_t dc = {};
    dc.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    dc.device_address = CONFIG_ZANG_IMU_I2C_ADDR;
    dc.scl_speed_hz = CONFIG_ZANG_I2C_FREQ_HZ;
    ESP_RETURN_ON_ERROR(i2c_master_bus_add_device(bus, &dc, &dev_), TAG, "add device");
    uint8_t who = 0;
    if (read_reg(REG_WHO_AM_I, &who, 1) != ESP_OK || who != WHO_AM_I_VAL)
    {
        ESP_LOGW(TAG, "QMI8658 not found at 0x%02x (who=0x%02x)", CONFIG_ZANG_IMU_I2C_ADDR, who);
        i2c_master_bus_rm_device(dev_);
        dev_ = nullptr;
        return ESP_ERR_NOT_FOUND;
    }
    ESP_RETURN_ON_ERROR(write_reg(REG_CTRL1, 0x40), TAG, "ctrl1"); // address auto-increment, little endian
    ESP_RETURN_ON_ERROR(write_reg(REG_CTRL2, 0x23), TAG, "ctrl2"); // acc +-8 g, ODR 1 kHz
    ESP_RETURN_ON_ERROR(write_reg(REG_CTRL3, 0x53), TAG, "ctrl3"); // gyro +-512 dps, ODR 1 kHz
    ESP_RETURN_ON_ERROR(write_reg(REG_CTRL7, 0x03), TAG, "ctrl7"); // enable acc + gyro
    ESP_RETURN_ON_ERROR(task_.start(task_entry, this), TAG, "task");
    running_ = true;
    ESP_LOGI(TAG, "QMI8658 at 0x%02x, %d Hz", CONFIG_ZANG_IMU_I2C_ADDR, CONFIG_ZANG_IMU_RATE_HZ);
    return ESP_OK;
}

#endif
