/*
 * ServoBus.hpp - DS serial servo bus over a UART (half duplex, TX open-drain on board v0.0.1).
 * Packet encoding lives in ds_proto.h (pure C, host-tested); this class only moves bytes.
 * Thread safe: one mutex serialises the bus (a hardware resource); the motion task is its main user.
 * Hardware: UART with its own driver ring buffer; the packets are short, so the driver's interrupt path does the work.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include "ds_proto.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

struct ServoBusConfig
{
    // Primary / hands bus:
    int uart_port;
    int tx_gpio;
    int rx_gpio;
    int dir_gpio; // -1 = none; else UART RTS drives the half-duplex buffer (RS485 half-duplex mode)
    uint32_t baud;
    bool echo;          // single-wire: TX bytes come back on RX
    bool tx_open_drain; // open drain with pullup
    bool sync_write;    // use SYNC WRITE for set_goals
    uint32_t reply_timeout_ms;

    // Optional secondary / pelvis & legs bus (-1 if unused/single bus):
    int uart_port_legs;
    int tx_gpio_legs;
    int rx_gpio_legs;
    int dir_gpio_legs;
    uint32_t baud_legs;
    bool echo_legs;
    bool tx_open_drain_legs;
};

struct ServoBusStats
{
    uint32_t tx_packets, rx_ok, rx_timeout, rx_bad;
};

class ServoBus
{
public:
    /** Config from Kconfig + board pins. */
    static ServoBusConfig default_config();

    explicit ServoBus(const ServoBusConfig &cfg);
    ~ServoBus();
    ServoBus(const ServoBus &) = delete;
    ServoBus &operator=(const ServoBus &) = delete;

    /** ESP_ERR_NOT_SUPPORTED if neither hands nor legs pins are assigned. */
    esp_err_t init();

    esp_err_t set_goal(uint8_t id, uint16_t position, uint16_t time_ms);
    /** All goals in one cycle: split across buses if dual-bus, one SYNC WRITE or single writes per bus. */
    esp_err_t set_goals(const uint8_t *ids, const uint16_t *positions, uint16_t time_ms, size_t n);
    esp_err_t read_position(uint8_t id, uint16_t *position);
    esp_err_t read_voltage(uint8_t id, uint8_t *raw);
    esp_err_t read_temperature(uint8_t id, uint8_t *deg_c);
    /** id = DS_BROADCAST_ID (0xFE) for all servos (broadcasts to both buses). */
    esp_err_t torque(uint8_t id, bool enable);
    esp_err_t ping(uint8_t id);
    /** Change one servo's ID (only that servo must answer old_id; never uses broadcast unlike Zing). */
    esp_err_t set_id(uint8_t old_id, uint8_t new_id);
    ServoBusStats stats();
    /** Bench diagnostic (CONFIG_ZANG_SERVO_DIAG), call BEFORE init(): looks for servos on every JP1 PWM pin and the 47/48 pair
     *  (READ position of IDs 0..max_id at 115200 and 1 Mbaud, spare UART4) and logs where one answers. */
    static void hunt(uint8_t max_id);
    /** Bench diagnostic (CONFIG_ZANG_SERVO_DIAG): per port, the raw bytes seen after one PING (an echo proves TX reaches the
     *  pin), then a PING scan of IDs 0..max_id; every answering ID is logged. */
    void diagnose(uint8_t max_id);

private:
    struct PortState
    {
        int uart_port = -1;
        int tx_gpio = -1;
        int rx_gpio = -1;
        int dir_gpio = -1;
        uint32_t baud = 115200;
        bool echo = true;
        bool tx_open_drain = true;
        uint32_t reply_timeout_ms = 10;

        SemaphoreHandle_t lock = nullptr;
        StaticSemaphore_t lock_buf = {};
        bool installed = false;
        ServoBusStats stats = {};
        uint8_t tx[DS_MAX_PACKET] = {};
        uint8_t rx[DS_MAX_PACKET * 2] = {};
    };

    esp_err_t init_port(PortState &p, const char *name);
    PortState &port_for_id(uint8_t id);
    esp_err_t send_locked(PortState &p, int n);
    esp_err_t transact_locked(PortState &p, int n, uint8_t id, ds_reply_t *reply);
    esp_err_t port_read_reg(PortState &p, uint8_t id, uint8_t reg, uint8_t nbytes, uint8_t *out);
    esp_err_t port_set_goals(PortState &p, const uint8_t *ids, const uint16_t *positions, uint16_t time_ms, size_t n);
    esp_err_t port_torque(PortState &p, uint8_t id, bool enable);
    void diagnose_port(PortState &p, const char *name, uint8_t max_id);

    ServoBusConfig cfg_;
    PortState port_hands_;
    PortState port_legs_;
};
