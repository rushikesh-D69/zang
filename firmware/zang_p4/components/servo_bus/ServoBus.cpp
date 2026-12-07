/* ServoBus.cpp - UART transport for the DS servo bus (single or dual bus). */
#include "ServoBus.hpp"

#include <cstdio>
#include <cstring>
#include "board_pins.h"
#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_check.h"
#include "esp_log.h"

static const char *TAG = "servo_bus";
constexpr size_t MAX_SERVOS = 32;

namespace
{
/** Holds the bus mutex for a scope. */
class Guard
{
public:
    explicit Guard(SemaphoreHandle_t m) : m_(m) { xSemaphoreTake(m_, portMAX_DELAY); }
    ~Guard() { xSemaphoreGive(m_); }
    Guard(const Guard &) = delete;
    Guard &operator=(const Guard &) = delete;

private:
    SemaphoreHandle_t m_;
};
} // namespace

ServoBusConfig ServoBus::default_config()
{
    ServoBusConfig c = {};
    c.baud = CONFIG_ZANG_SERVO_BAUD;
#if CONFIG_ZANG_SERVO_SINGLE_WIRE_ECHO
    c.echo = true;
#endif
#if CONFIG_ZANG_SERVO_SYNC_WRITE
    c.sync_write = true;
#endif
#if CONFIG_ZANG_SERVO_TX_OPEN_DRAIN
    c.tx_open_drain = true;
#endif
    c.reply_timeout_ms = CONFIG_ZANG_SERVO_REPLY_TIMEOUT_MS;

#if CONFIG_ZANG_BOARD_QUAD_FRONT
    // Quad Front (found by the boot pin hunt on the real robot): arms (IDs 10..15) on PWM_3 (GPIO51, JP1 pin 4),
    // waist + pelvis + legs (IDs 1..9) on PWM_7 (GPIO1, JP1 pin 8).
    // Both are serial bus servos over single-wire half-duplex UART.
    c.uart_port = CONFIG_ZANG_SERVO_UART_PORT;     // UART 1
    c.tx_gpio = BOARD_PIN_PWM_3;                  // GPIO51
    c.rx_gpio = BOARD_PIN_PWM_3;                  // GPIO51
    c.dir_gpio = -1;
    c.echo = true;
    c.tx_open_drain = true;

    c.uart_port_legs = CONFIG_ZANG_SERVO_LEGS_UART_PORT; // UART 3
    c.tx_gpio_legs = BOARD_PIN_PWM_7;                    // GPIO1
    c.rx_gpio_legs = BOARD_PIN_PWM_7;                    // GPIO1
    c.dir_gpio_legs = -1;
    c.baud_legs = CONFIG_ZANG_SERVO_BAUD;
    c.echo_legs = true;
    c.tx_open_drain_legs = true;
#else
    // Zang v0.0.1 humanoid board: single serial bus on SERVO_TX/RX
    c.uart_port = CONFIG_ZANG_SERVO_UART_PORT;
    c.tx_gpio = BOARD_PIN_SERVO_TX;
    c.rx_gpio = BOARD_PIN_SERVO_RX;
    c.dir_gpio = BOARD_PIN_SERVO_DIR;
    c.uart_port_legs = -1;
    c.tx_gpio_legs = -1;
    c.rx_gpio_legs = -1;
    c.dir_gpio_legs = -1;
    c.baud_legs = 0;
    c.echo_legs = false;
    c.tx_open_drain_legs = false;
#endif
    return c;
}

ServoBus::ServoBus(const ServoBusConfig &cfg) : cfg_(cfg)
{
    port_hands_.uart_port = cfg_.uart_port;
    port_hands_.tx_gpio = cfg_.tx_gpio;
    port_hands_.rx_gpio = cfg_.rx_gpio;
    port_hands_.dir_gpio = cfg_.dir_gpio;
    port_hands_.baud = cfg_.baud;
    port_hands_.echo = cfg_.echo;
    port_hands_.tx_open_drain = cfg_.tx_open_drain;
    port_hands_.reply_timeout_ms = cfg_.reply_timeout_ms;

    port_legs_.uart_port = cfg_.uart_port_legs;
    port_legs_.tx_gpio = cfg_.tx_gpio_legs;
    port_legs_.rx_gpio = cfg_.rx_gpio_legs;
    port_legs_.dir_gpio = cfg_.dir_gpio_legs;
    port_legs_.baud = cfg_.baud_legs;
    port_legs_.echo = cfg_.echo_legs;
    port_legs_.tx_open_drain = cfg_.tx_open_drain_legs;
    port_legs_.reply_timeout_ms = cfg_.reply_timeout_ms;
}

ServoBus::~ServoBus()
{
    if (port_hands_.installed && uart_is_driver_installed(static_cast<uart_port_t>(port_hands_.uart_port)))
        uart_driver_delete(static_cast<uart_port_t>(port_hands_.uart_port));
    if (port_legs_.installed && uart_is_driver_installed(static_cast<uart_port_t>(port_legs_.uart_port)))
        uart_driver_delete(static_cast<uart_port_t>(port_legs_.uart_port));
}

esp_err_t ServoBus::init_port(PortState &p, const char *name)
{
    if (p.tx_gpio < 0 || p.rx_gpio < 0) return ESP_ERR_NOT_SUPPORTED;
    p.lock = xSemaphoreCreateMutexStatic(&p.lock_buf);
    ESP_RETURN_ON_FALSE(p.lock, ESP_ERR_NO_MEM, TAG, "lock");
    const uart_port_t port = static_cast<uart_port_t>(p.uart_port);
    uart_config_t ucfg = {};
    ucfg.baud_rate = (int)p.baud;
    ucfg.data_bits = UART_DATA_8_BITS;
    ucfg.parity = UART_PARITY_DISABLE;
    ucfg.stop_bits = UART_STOP_BITS_1;
    ucfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    ucfg.source_clk = UART_SCLK_DEFAULT;
    esp_err_t err = uart_driver_install(port, 512, 0, 0, nullptr, 0);
    if (err == ESP_OK)
    {
        p.installed = true;
        err = uart_param_config(port, &ucfg);
    }
    // Open-drain + pull-up FIRST: gpio_set_direction() routes the pin to the plain GPIO output (it detaches any
    // peripheral signal), so calling it after uart_set_pin() would cut the UART TX off the pin and no servo would
    // ever receive a packet. uart_set_pin() below connects the signals and leaves the open-drain / pull bits alone.
    if (err == ESP_OK && p.tx_open_drain)
    {
        const gpio_num_t tx = static_cast<gpio_num_t>(p.tx_gpio);
        if (p.tx_gpio == p.rx_gpio)
        {
            err = gpio_set_direction(tx, GPIO_MODE_INPUT_OUTPUT_OD);
            if (err == ESP_OK) err = gpio_pullup_en(tx);
        }
        else
        {
            err = gpio_set_direction(tx, GPIO_MODE_OUTPUT_OD);
        }
    }
    if (err == ESP_OK)
    {
        err = uart_set_pin(port, p.tx_gpio, p.rx_gpio,
                           p.dir_gpio >= 0 ? p.dir_gpio : UART_PIN_NO_CHANGE,
                           UART_PIN_NO_CHANGE);
    }
    if (err == ESP_OK && p.dir_gpio >= 0)
    {
        err = uart_set_mode(port, UART_MODE_RS485_HALF_DUPLEX);
    }
    if (err != ESP_OK)
    {
        ESP_LOGE(TAG, "init %s port failed: %s", name, esp_err_to_name(err));
        if (p.installed) uart_driver_delete(port); // a half-configured port must not count as installed
        p.installed = false;
        return err;
    }
    ESP_LOGI(TAG, "%s port: UART%d %lu baud, TX%d RX%d DIR%d, echo=%d open_drain=%d",
             name, p.uart_port, (unsigned long)p.baud, p.tx_gpio, p.rx_gpio,
             p.dir_gpio, p.echo, p.tx_open_drain);
    return ESP_OK;
}

esp_err_t ServoBus::init()
{
    bool hands_assigned = (port_hands_.tx_gpio >= 0 && port_hands_.rx_gpio >= 0);
    bool legs_assigned = (port_legs_.tx_gpio >= 0 && port_legs_.rx_gpio >= 0);
    if (!hands_assigned && !legs_assigned)
    {
        ESP_LOGW(TAG, "SERVO pins unassigned: servo bus disabled (virtual servos)");
        return ESP_ERR_NOT_SUPPORTED;
    }

    esp_err_t err_hands = ESP_OK;
    if (hands_assigned)
    {
        err_hands = init_port(port_hands_, "hands");
    }

    esp_err_t err_legs = ESP_OK;
    if (legs_assigned)
    {
        err_legs = init_port(port_legs_, "pelvis_legs");
    }

    if (!port_hands_.installed && !port_legs_.installed)
    {
        ESP_LOGE(TAG, "failed to initialize any servo bus port");
        return (err_hands != ESP_OK) ? err_hands : err_legs;
    }

    ESP_LOGI(TAG, "Servo bus active: hands (UART%d) = %s, pelvis_legs (UART%d) = %s",
             port_hands_.uart_port, port_hands_.installed ? "YES" : "NO",
             port_legs_.uart_port, port_legs_.installed ? "YES" : "NO");
    return ESP_OK;
}

ServoBus::PortState &ServoBus::port_for_id(uint8_t id)
{
    // Dual bus (the legs port is configured): arms (IDs 10..15) -> hands port (PWM_3), pelvis & legs (IDs 1..9) ->
    // legs port (PWM_3). Routing depends on configuration, not on init success: a failed port must drop its own
    // commands, never receive the other bus's.
    if (port_legs_.tx_gpio >= 0 && (id < 10 || id > 15))
    {
        return port_legs_;
    }
    return port_hands_;
}

/** Caller holds the port lock. Sends p.tx[0..n), waits until on the wire, and drains the echo if enabled. */
esp_err_t ServoBus::send_locked(PortState &p, int n)
{
    if (n <= 0) return ESP_ERR_INVALID_ARG;
    const uart_port_t port = static_cast<uart_port_t>(p.uart_port);
    uart_flush_input(port);
    if (uart_write_bytes(port, p.tx, (size_t)n) != n) return ESP_FAIL;
    esp_err_t err = uart_wait_tx_done(port, pdMS_TO_TICKS(50));
    p.stats.tx_packets++;
    return err;
}

/** Caller holds the port lock. Send a request built in p.tx[0..n) and wait for the reply of `id`. */
esp_err_t ServoBus::transact_locked(PortState &p, int n, uint8_t id, ds_reply_t *reply)
{
    ESP_RETURN_ON_ERROR(send_locked(p, n), TAG, "send");
    const uart_port_t port = static_cast<uart_port_t>(p.uart_port);
    const size_t skip = p.echo ? (size_t)n : 0;
    size_t got = 0;
    TickType_t deadline = xTaskGetTickCount() + pdMS_TO_TICKS(p.reply_timeout_ms) + 1;
    while (got < sizeof(p.rx))
    {
        TickType_t now = xTaskGetTickCount();
        if ((int32_t)(deadline - now) <= 0) break;
        int r = uart_read_bytes(port, &p.rx[got], sizeof(p.rx) - got, deadline - now);
        if (r <= 0) break;
        got += (size_t)r;
        ds_status_t st = ds_find_reply(p.rx, got, skip, id, reply);
        if (st == DS_OK)
        {
            p.stats.rx_ok++;
            return reply->error ? ESP_ERR_INVALID_RESPONSE : ESP_OK;
        }
        if (st == DS_ERR_CHECKSUM || st == DS_ERR_LENGTH) p.stats.rx_bad++;
    }
    p.stats.rx_timeout++;
    return ESP_ERR_TIMEOUT;
}

esp_err_t ServoBus::port_read_reg(PortState &p, uint8_t id, uint8_t reg, uint8_t nbytes, uint8_t *out)
{
    if (!p.installed || !p.lock || !out || id == DS_BROADCAST_ID) return ESP_ERR_INVALID_ARG;
    Guard g(p.lock);
    ds_reply_t r;
    esp_err_t err = transact_locked(p, ds_build_read(p.tx, sizeof(p.tx), id, reg, nbytes), id, &r);
    if (err == ESP_OK && r.n_params < nbytes) err = ESP_ERR_INVALID_SIZE;
    if (err == ESP_OK) memcpy(out, r.params, nbytes);
    return err;
}

esp_err_t ServoBus::read_position(uint8_t id, uint16_t *position)
{
    uint8_t b[2];
    esp_err_t err = port_read_reg(port_for_id(id), id, DS_REG_PRESENT_POSITION, 2, b);
    if (err == ESP_OK && position) *position = ds_be16(b);
    return err;
}

esp_err_t ServoBus::read_voltage(uint8_t id, uint8_t *raw)
{
    return port_read_reg(port_for_id(id), id, DS_REG_PRESENT_VOLTAGE, 1, raw);
}

esp_err_t ServoBus::read_temperature(uint8_t id, uint8_t *deg_c)
{
    return port_read_reg(port_for_id(id), id, DS_REG_PRESENT_TEMP, 1, deg_c);
}

esp_err_t ServoBus::ping(uint8_t id)
{
    PortState &p = port_for_id(id);
    if (!p.installed || !p.lock) return ESP_ERR_NOT_SUPPORTED;
    Guard g(p.lock);
    ds_reply_t r;
    return transact_locked(p, ds_build(p.tx, sizeof(p.tx), id, DS_INST_PING, nullptr, 0), id, &r);
}

esp_err_t ServoBus::set_id(uint8_t old_id, uint8_t new_id)
{
    PortState &p = port_for_id(old_id);
    if (!p.installed || !p.lock || old_id == DS_BROADCAST_ID || new_id >= DS_BROADCAST_ID)
        return ESP_ERR_INVALID_ARG;
    Guard g(p.lock);
    return send_locked(p, ds_build_write(p.tx, sizeof(p.tx), old_id, DS_REG_ID, &new_id, 1));
}

esp_err_t ServoBus::port_torque(PortState &p, uint8_t id, bool enable)
{
    if (!p.installed || !p.lock) return ESP_OK;
    Guard g(p.lock);
    return send_locked(p, ds_build_torque(p.tx, sizeof(p.tx), id, enable));
}

esp_err_t ServoBus::torque(uint8_t id, bool enable)
{
    if (id == DS_BROADCAST_ID)
    {
        esp_err_t err_h = port_hands_.installed ? port_torque(port_hands_, id, enable) : ESP_OK;
        esp_err_t err_l = port_legs_.installed ? port_torque(port_legs_, id, enable) : ESP_OK;
        return (err_h != ESP_OK) ? err_h : err_l;
    }
    return port_torque(port_for_id(id), id, enable);
}

esp_err_t ServoBus::set_goal(uint8_t id, uint16_t position, uint16_t time_ms)
{
    PortState &p = port_for_id(id);
    if (!p.installed || !p.lock) return ESP_ERR_INVALID_STATE;
    Guard g(p.lock);
    return send_locked(p, ds_build_goal(p.tx, sizeof(p.tx), id, position, time_ms));
}

esp_err_t ServoBus::port_set_goals(PortState &p, const uint8_t *ids, const uint16_t *positions, uint16_t time_ms, size_t n)
{
    if (!p.installed || !p.lock || !ids || !positions || !n) return ESP_OK;
    Guard g(p.lock);
    esp_err_t err = ESP_OK;
    if (cfg_.sync_write)
    {
        err = send_locked(p, ds_build_sync_goal(p.tx, sizeof(p.tx), ids, positions, time_ms, n));
    }
    else
    {
        for (size_t i = 0; i < n && err == ESP_OK; i++)
            err = send_locked(p, ds_build_goal(p.tx, sizeof(p.tx), ids[i], positions[i], time_ms));
    }
    return err;
}

esp_err_t ServoBus::set_goals(const uint8_t *ids, const uint16_t *positions, uint16_t time_ms, size_t n)
{
    ESP_RETURN_ON_FALSE(ids && positions && n, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    if (port_legs_.tx_gpio < 0)
    {
        return port_set_goals(port_hands_, ids, positions, time_ms, n);
    }
    // Dual bus: separate into hands (IDs 10..15) on PWM_3 and pelvis/legs (IDs 1..9) on PWM_3
    uint8_t h_ids[MAX_SERVOS];
    uint16_t h_pos[MAX_SERVOS];
    size_t h_n = 0;

    uint8_t l_ids[MAX_SERVOS];
    uint16_t l_pos[MAX_SERVOS];
    size_t l_n = 0;

    for (size_t i = 0; i < n && i < MAX_SERVOS; i++)
    {
        if (ids[i] >= 10 && ids[i] <= 15)
        {
            h_ids[h_n] = ids[i];
            h_pos[h_n] = positions[i];
            h_n++;
        }
        else
        {
            l_ids[l_n] = ids[i];
            l_pos[l_n] = positions[i];
            l_n++;
        }
    }
    esp_err_t err_h = ESP_OK;
    esp_err_t err_l = ESP_OK;
    if (h_n > 0) err_h = port_set_goals(port_hands_, h_ids, h_pos, time_ms, h_n);
    if (l_n > 0) err_l = port_set_goals(port_legs_, l_ids, l_pos, time_ms, l_n);
    return (err_h != ESP_OK) ? err_h : err_l;
}

ServoBusStats ServoBus::stats()
{
    ServoBusStats s = {};
    if (port_hands_.lock)
    {
        Guard g(port_hands_.lock);
        s.tx_packets += port_hands_.stats.tx_packets;
        s.rx_ok += port_hands_.stats.rx_ok;
        s.rx_timeout += port_hands_.stats.rx_timeout;
        s.rx_bad += port_hands_.stats.rx_bad;
    }
    if (port_legs_.lock)
    {
        Guard g(port_legs_.lock);
        s.tx_packets += port_legs_.stats.tx_packets;
        s.rx_ok += port_legs_.stats.rx_ok;
        s.rx_timeout += port_legs_.stats.rx_timeout;
        s.rx_bad += port_legs_.stats.rx_bad;
    }
    return s;
}

void ServoBus::diagnose_port(PortState &p, const char *name, uint8_t max_id)
{
    if (!p.installed || !p.lock) return;
    Guard g(p.lock);
    const uart_port_t port = static_cast<uart_port_t>(p.uart_port);
    // 1) raw look: PING id 1, whatever comes back within 30 ms (single wire: at least the echo of our own bytes)
    const int n = ds_build(p.tx, sizeof(p.tx), 1, DS_INST_PING, nullptr, 0);
    uart_flush_input(port);
    uart_write_bytes(port, p.tx, (size_t)n);
    uart_wait_tx_done(port, pdMS_TO_TICKS(50));
    uint8_t raw[24];
    const int got = uart_read_bytes(port, raw, sizeof(raw), pdMS_TO_TICKS(30));
    char hex[3 * sizeof(raw) + 1] = "";
    for (int i = 0; i < got; i++)
        snprintf(hex + 3 * i, 4, "%02X ", raw[i]);
    ESP_LOGI(TAG, "diag %s: sent %d B, saw %d B on RX: %s%s", name, n, got, got > 0 ? hex : "(nothing: TX does not reach the pin)",
             (p.echo && got == n) ? " <- only our own echo, no servo answered" : "");
    // 2) ping scan at the configured baud, then at the other usual servo bauds
    static const uint32_t BAUDS[] = {0, 1000000, 500000, 250000, 230400, 128000, 57600, 38400, 9600}; // 0 = configured
    for (uint32_t b : BAUDS)
    {
        const uint32_t baud = b ? b : p.baud;
        if (b && b == p.baud) continue;
        uart_set_baudrate(port, baud);
        int found = 0;
        for (int id = 0; id <= max_id; id++)
        {
            ds_reply_t r;
            if (transact_locked(p, ds_build_read(p.tx, sizeof(p.tx), (uint8_t)id, DS_REG_PRESENT_POSITION, 2), (uint8_t)id, &r) == ESP_OK)
            {
                ESP_LOGI(TAG, "diag %s: servo ID %d answers (READ position) at %lu baud", name, id, (unsigned long)baud);
                found++;
            }
        }
        ESP_LOGI(TAG, "diag %s: %d servo(s) answered IDs 0..%d at %lu baud", name, found, max_id, (unsigned long)baud);
    }
    uart_set_baudrate(port, p.baud);
}

void ServoBus::diagnose(uint8_t max_id)
{
    diagnose_port(port_hands_, "hands", max_id);
    diagnose_port(port_legs_, "pelvis_legs", max_id);
}

// ---- pin hunt -------------------------------------------------------------------------------------------------------
namespace
{
/** READ position of `id` on a bare UART; echo = single wire (our own bytes come back first). True if `id` answered. */
bool hunt_probe(uart_port_t port, uint8_t id, bool echo)
{
    uint8_t tx[DS_MAX_PACKET], rx[DS_MAX_PACKET * 2];
    const int n = ds_build_read(tx, sizeof(tx), id, DS_REG_PRESENT_POSITION, 2);
    const size_t skip = echo ? (size_t)n : 0;
    uart_flush_input(port);
    uart_write_bytes(port, tx, (size_t)n);
    uart_wait_tx_done(port, pdMS_TO_TICKS(50));
    size_t got = 0;
    TickType_t deadline = xTaskGetTickCount() + pdMS_TO_TICKS(10) + 1;
    while (got < sizeof(rx))
    {
        const TickType_t now = xTaskGetTickCount();
        if ((int32_t)(deadline - now) <= 0) break;
        const int r = uart_read_bytes(port, &rx[got], sizeof(rx) - got, deadline - now);
        if (r <= 0) break;
        got += (size_t)r;
        ds_reply_t rep;
        if (ds_find_reply(rx, got, skip, id, &rep) == DS_OK) return true;
    }
    return false;
}
} // namespace

void ServoBus::hunt(uint8_t max_id)
{
    struct Cand
    {
        int tx, rx;
        const char *name;
    };
    static const Cand CANDS[] = {{47, 47, "PWM_1 (JP1 pin 2)"}, {48, 48, "PWM_2 (JP1 pin 3)"}, {51, 51, "PWM_3 (JP1 pin 4)"},
                                 {4, 4, "PWM_4 (JP1 pin 5)"},   {3, 3, "PWM_5 (JP1 pin 6)"},   {2, 2, "PWM_6 (JP1 pin 7)"},
                                 {1, 1, "PWM_7 (JP1 pin 8)"},   {0, 0, "PWM_8 (JP1 pin 9)"},   {47, 48, "TX=47 RX=48 (two wires)"},
                                 {48, 47, "TX=48 RX=47 (two wires)"}};
    static const uint32_t BAUDS[] = {115200, 1000000};
    const uart_port_t port = static_cast<uart_port_t>(4);
    ESP_LOGI(TAG, "hunt: looking for servos on %d pin options, IDs 0..%d, 115200 and 1000000 baud", (int)(sizeof(CANDS) / sizeof(CANDS[0])), max_id);
    int total = 0;
    for (const Cand &c : CANDS)
    {
        uart_config_t u = {};
        u.baud_rate = 115200;
        u.data_bits = UART_DATA_8_BITS;
        u.parity = UART_PARITY_DISABLE;
        u.stop_bits = UART_STOP_BITS_1;
        u.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
        u.source_clk = UART_SCLK_DEFAULT;
        const bool same = c.tx == c.rx;
        if (uart_driver_install(port, 512, 0, 0, nullptr, 0) != ESP_OK) continue;
        uart_param_config(port, &u);
        if (same)
        {
            gpio_set_direction(static_cast<gpio_num_t>(c.tx), GPIO_MODE_INPUT_OUTPUT_OD); // before uart_set_pin (see init_port)
            gpio_pullup_en(static_cast<gpio_num_t>(c.tx));
        }
        else
        {
            gpio_set_direction(static_cast<gpio_num_t>(c.rx), GPIO_MODE_INPUT);
            gpio_pullup_en(static_cast<gpio_num_t>(c.rx));
        }
        uart_set_pin(port, c.tx, c.rx, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
        int found = 0;
        for (uint32_t baud : BAUDS)
        {
            uart_set_baudrate(port, baud);
            for (int id = 0; id <= max_id; id++)
            {
                if (hunt_probe(port, (uint8_t)id, same))
                {
                    ESP_LOGI(TAG, "hunt: SERVO ID %d answers on %s at %lu baud", id, c.name, (unsigned long)baud);
                    found++;
                }
            }
        }
        total += found;
        if (!found) ESP_LOGI(TAG, "hunt: %s: nothing", c.name);
        uart_driver_delete(port);
        gpio_reset_pin(static_cast<gpio_num_t>(c.tx));
        if (c.rx != c.tx) gpio_reset_pin(static_cast<gpio_num_t>(c.rx));
    }
    ESP_LOGI(TAG, "hunt: done, %d answer(s) in total", total);
}
