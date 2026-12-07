/*
 * board.h - the pin table (pure C data + helpers; the shared hardware resources live in class Board, Board.hpp).
 *
 * The pinout is not final: every pin is a Kconfig int, -1 = unassigned. Drivers ask BOARD_PINS_ASSIGNED()
 * before init and skip themselves (returning ESP_ERR_NOT_SUPPORTED) when a required pin is missing.
 */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include "board_pins.h"

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct
    {
        const char *group; /* "servo", "display", ... */
        const char *name;  /* Kconfig suffix: CONFIG_ZANG_PIN_<name> */
        int gpio;          /* -1 = unassigned */
    } board_pin_t;

    extern const board_pin_t board_pin_table[BOARD_PIN_COUNT];

/* GPIO bit mask that compiles cleanly even when the pin macro is -1 (callers still check pin >= 0). */
#define BOARD_BIT(pin) (1ULL << ((pin) < 0 ? 0 : (pin)))

    /* True if every pin in the list is assigned (>= 0). Prefer the macro: BOARD_PINS_ASSIGNED(BOARD_PIN_A,
     * BOARD_PIN_B). */
    static inline bool board_pins_assigned(const int *pins, size_t n)
    {
        for (size_t i = 0; i < n; i++)
        {
            if (pins[i] < 0) return false;
        }
        return true;
    }
#define BOARD_PINS_ASSIGNED(...)                                                                                       \
    board_pins_assigned((const int[]){__VA_ARGS__}, sizeof((const int[]){__VA_ARGS__}) / sizeof(int))

#ifdef __cplusplus
}
#endif
