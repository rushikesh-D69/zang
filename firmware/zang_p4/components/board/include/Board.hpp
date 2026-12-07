/*
 * Board.hpp - the board's shared hardware resources: pin validation and report, the shared I2C bus (camera SCCB,
 * IMU), the servo supply switch, the ESTOP input and the battery ADC. The pin table itself is generated C
 * (board_pin_table.c, board.h); this class owns the handles that used to be file-level statics.
 * Hardware: GPIO, I2C master, ADC oneshot + calibration. Built once in app_main and injected into the modules.
 */
#pragma once

#include <cstdint>
#include "board.h"
#include "driver/i2c_master.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

class Board
{
public:
    Board() = default;
    ~Board() = default;
    Board(const Board &) = delete;
    Board &operator=(const Board &) = delete;

    /** Validate the table (duplicates, range, risky pins), log it, set up servo power (off) and the ESTOP input.
     *  ESP_ERR_INVALID_STATE on a hard pin conflict. */
    esp_err_t init();
    /** Print the pin table (assigned + unassigned) to the log. */
    static void log_pins();

    /** Shared I2C master bus (SCCB, IMU). Created on first call. ESP_ERR_NOT_SUPPORTED if SDA/SCL are unassigned. */
    esp_err_t i2c_bus(i2c_master_bus_handle_t *out);
    /** Servo supply switch. No-op returning ESP_OK if SERVO_PWR_EN is unassigned. Safe from any task. */
    esp_err_t servo_power(bool on);
    /** ESTOP input (true = pressed). Always false if BTN_ESTOP is unassigned. Safe from any task. */
    bool estop_pressed() const;
    /** Battery voltage in mV from VBAT_ADC and the divider ratio; 0 if unassigned or the ADC fails. */
    uint16_t vbat_mv();

private:
    bool vbat_adc_init();

    i2c_master_bus_handle_t i2c_bus_ = nullptr;
    SemaphoreHandle_t i2c_lock_ = nullptr;
    StaticSemaphore_t i2c_lock_buf_;
    bool servo_pwr_ready_ = false;
    adc_oneshot_unit_handle_t adc_ = nullptr;
    adc_cali_handle_t adc_cali_ = nullptr;
    adc_channel_t adc_chan_ = ADC_CHANNEL_0;
    bool adc_tried_ = false;
};
