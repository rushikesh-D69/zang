/*
 * servo_bus.h - DS-R003G serial bus servos on the Quad front board's JP1 header (private to the action component).
 * Two single-wire half-duplex UARTs, as in zang_p4/components/servo_bus:
 *   arms           IDs 10..15   PWM_3 = GPIO51, UART1
 *   waist + legs   IDs  1..9    PWM_7 = GPIO1,  UART3
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

esp_err_t servo_bus_init(void);
esp_err_t servo_bus_torque_all(bool on);
esp_err_t servo_bus_read_position(uint8_t id, uint16_t *ticks);
/** Goal position (ticks) for n servos, reached in time_ms. */
esp_err_t servo_bus_set_goals(const uint8_t *ids, const uint16_t *ticks, uint16_t time_ms, size_t n);
