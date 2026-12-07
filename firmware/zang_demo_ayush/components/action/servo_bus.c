/* servo_bus.c - see servo_bus.h. Same wire behaviour as zang_p4's ServoBus (open drain + pull-up, echo drained). */
#include "servo_bus.h"

#include <string.h>
#include "driver/gpio.h"
#include "driver/uart.h"
#include "ds_proto.h"
#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

static const char *TAG = "servo_bus";

typedef struct
{
    const char *name;
    int uart, gpio;
    bool ok;
    uint8_t tx[DS_MAX_PACKET], rx[64];
} bus_t;

static bus_t s_arms = {.name = "arms", .uart = CONFIG_AYUSH_SERVO_ARMS_UART, .gpio = CONFIG_AYUSH_SERVO_ARMS_GPIO};
static bus_t s_legs = {.name = "waist+legs", .uart = CONFIG_AYUSH_SERVO_LEGS_UART, .gpio = CONFIG_AYUSH_SERVO_LEGS_GPIO};

static bus_t *bus_for(uint8_t id)
{
    return id >= 10 && id <= 15 ? &s_arms : &s_legs;
}

static esp_err_t bus_init(bus_t *b)
{
    if (b->gpio < 0) return ESP_ERR_NOT_SUPPORTED;
    const uart_port_t port = (uart_port_t)b->uart;
    const uart_config_t cfg = {
        .baud_rate = CONFIG_AYUSH_SERVO_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_RETURN_ON_ERROR(uart_driver_install(port, 512, 0, 0, NULL, 0), TAG, "%s driver", b->name);
    esp_err_t err = uart_param_config(port, &cfg);
    // single wire: open drain + pull-up BEFORE uart_set_pin (gpio_set_direction would detach the UART signal)
    if (err == ESP_OK) err = gpio_set_direction((gpio_num_t)b->gpio, GPIO_MODE_INPUT_OUTPUT_OD);
    if (err == ESP_OK) err = gpio_pullup_en((gpio_num_t)b->gpio);
    if (err == ESP_OK) err = uart_set_pin(port, b->gpio, b->gpio, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE);
    if (err != ESP_OK)
    {
        uart_driver_delete(port);
        ESP_LOGE(TAG, "%s: %s", b->name, esp_err_to_name(err));
        return err;
    }
    b->ok = true;
    ESP_LOGI(TAG, "%s bus: UART%d on GPIO%d, %d baud", b->name, b->uart, b->gpio, CONFIG_AYUSH_SERVO_BAUD);
    return ESP_OK;
}

/* Send b->tx[0..n) and wait until it is on the wire. The echo of our own bytes is dropped by the next flush. */
static esp_err_t send(bus_t *b, int n)
{
    if (n <= 0) return ESP_ERR_INVALID_ARG;
    const uart_port_t port = (uart_port_t)b->uart;
    uart_flush_input(port);
    if (uart_write_bytes(port, b->tx, (size_t)n) != n) return ESP_FAIL;
    return uart_wait_tx_done(port, pdMS_TO_TICKS(50));
}

esp_err_t servo_bus_init(void)
{
    esp_err_t a = bus_init(&s_arms), l = bus_init(&s_legs);
    return s_arms.ok || s_legs.ok ? ESP_OK : (a != ESP_OK ? a : l);
}

esp_err_t servo_bus_torque_all(bool on)
{
    esp_err_t err = ESP_OK;
    bus_t *buses[2] = {&s_arms, &s_legs};
    for (int i = 0; i < 2; i++)
    {
        if (!buses[i]->ok) continue;
        esp_err_t e = send(buses[i], ds_build_torque(buses[i]->tx, sizeof(buses[i]->tx), DS_BROADCAST_ID, on));
        if (e != ESP_OK) err = e;
    }
    return err;
}

esp_err_t servo_bus_read_position(uint8_t id, uint16_t *ticks)
{
    bus_t *b = bus_for(id);
    if (!b->ok) return ESP_ERR_INVALID_STATE;
    const int n = ds_build_read(b->tx, sizeof(b->tx), id, DS_REG_PRESENT_POSITION, 2);
    ESP_RETURN_ON_ERROR(send(b, n), TAG, "send");
    size_t got = 0;
    const TickType_t deadline = xTaskGetTickCount() + pdMS_TO_TICKS(CONFIG_AYUSH_SERVO_REPLY_TIMEOUT_MS) + 1;
    while (got < sizeof(b->rx))
    {
        const TickType_t now = xTaskGetTickCount();
        if ((int32_t)(deadline - now) <= 0) break;
        int r = uart_read_bytes((uart_port_t)b->uart, &b->rx[got], sizeof(b->rx) - got, deadline - now);
        if (r <= 0) break;
        got += (size_t)r;
        ds_reply_t rep;
        if (ds_find_reply(b->rx, got, (size_t)n /* skip our echo */, id, &rep) == DS_OK)
        {
            if (rep.error || rep.n_params < 2) return ESP_ERR_INVALID_RESPONSE;
            *ticks = ds_be16(rep.params);
            return ESP_OK;
        }
    }
    return ESP_ERR_TIMEOUT;
}

/* Both buses run in parallel: packet k of the arms and packet k of the legs go out together (about 1.1 ms per goal
 * packet at 115200 baud, so 9 slots per cycle instead of 15). */
esp_err_t servo_bus_set_goals(const uint8_t *ids, const uint16_t *ticks, uint16_t time_ms, size_t n)
{
    size_t idx[2][16], cnt[2] = {0, 0};
    bus_t *buses[2] = {&s_arms, &s_legs};
    for (size_t i = 0; i < n; i++)
    {
        const int k = bus_for(ids[i]) == &s_arms ? 0 : 1;
        if (cnt[k] < 16) idx[k][cnt[k]++] = i;
    }
    esp_err_t err = ESP_OK;
    const size_t slots = cnt[0] > cnt[1] ? cnt[0] : cnt[1];
    for (size_t s = 0; s < slots; s++)
    {
        for (int k = 0; k < 2; k++)
        {
            bus_t *b = buses[k];
            if (!b->ok || s >= cnt[k]) continue;
            const size_t i = idx[k][s];
            const int len = ds_build_goal(b->tx, sizeof(b->tx), ids[i], ticks[i], time_ms);
            uart_flush_input((uart_port_t)b->uart);
            if (len <= 0 || uart_write_bytes((uart_port_t)b->uart, b->tx, (size_t)len) != len) err = ESP_FAIL;
        }
        for (int k = 0; k < 2; k++)
        {
            if (!buses[k]->ok || s >= cnt[k]) continue;
            esp_err_t e = uart_wait_tx_done((uart_port_t)buses[k]->uart, pdMS_TO_TICKS(50));
            if (e != ESP_OK) err = e;
        }
    }
    return err;
}
