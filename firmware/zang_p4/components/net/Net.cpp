/* Net.cpp - Wi-Fi STA over ESP-Hosted (ESP32-C2 co-processor), mDNS advertisement, C2 reset helper. */
#include "Net.hpp"

#include <cstdio>
#include <cstring>
#include "board.h"
#include "driver/gpio.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "mdns.h"
#include "nvs.h"
#include "sdkconfig.h"
#include "zlink.h"

// The ESP-Hosted component owns its UART/reset options; they must match the board pin table.
#if defined(CONFIG_ESP_HOSTED_UART_HOST_INTERFACE)
#if CONFIG_ESP_HOSTED_UART_PIN_TX != CONFIG_ZANG_PIN_C2_UART_TX ||                                                     \
    CONFIG_ESP_HOSTED_UART_PIN_RX != CONFIG_ZANG_PIN_C2_UART_RX
#error "ESP-Hosted UART pins differ from CONFIG_ZANG_PIN_C2_UART_TX/RX (see docs/PINOUT.md)"
#endif
#if CONFIG_ESP_HOSTED_UART_GPIO_RESET_SLAVE != CONFIG_ZANG_PIN_C2_EN
#error "ESP-Hosted reset GPIO differs from CONFIG_ZANG_PIN_C2_EN"
#endif
#endif

static const char *TAG = "net";
static constexpr EventBits_t BIT_GOT_IP = BIT0;
static const char *NVS_NS = "zang_net";
#if CONFIG_ZANG_NET_SOFTAP
static const char *AP_IP = "192.168.4.1"; // esp_netif default for the soft-AP
#endif

void Net::event_entry(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    static_cast<Net *>(arg)->on_event(base, id, data);
}

void Net::reconnect_entry(void *arg)
{
    esp_wifi_connect();
}

void Net::on_event(esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START && sta_)
    {
        esp_wifi_connect();
    }
    else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED)
    {
        xEventGroupClearBits(events_, BIT_GOT_IP);
        Ip none = {};
        ip_.write(none);
        const uint64_t delay_us = (retry_ < 5 ? 500 : 5000) * 1000ULL; // keep trying forever, slower after 5 attempts
        retry_++;
        esp_timer_stop(reconnect_timer_);
        esp_timer_start_once(reconnect_timer_, delay_us);
    }
#if CONFIG_ZANG_NET_SOFTAP
    else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_START)
    {
        ESP_LOGI(TAG, "access point \"%s\" up: robot at %s", CONFIG_ZANG_NET_AP_SSID, AP_IP);
        if (!sta_)
        {
            Ip ip = {};
            strlcpy(ip.text, AP_IP, sizeof(ip.text));
            ip_.write(ip);
            xEventGroupSetBits(events_, BIT_GOT_IP);
        }
    }
    else if (base == WIFI_EVENT && id == WIFI_EVENT_AP_STACONNECTED)
    {
        auto *e = static_cast<wifi_event_ap_staconnected_t *>(data);
        ESP_LOGI(TAG, "AP: client " MACSTR " joined", MAC2STR(e->mac));
    }
#endif
    else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP)
    {
        auto *e = static_cast<ip_event_got_ip_t *>(data);
        Ip ip = {};
        snprintf(ip.text, sizeof(ip.text), IPSTR, IP2STR(&e->ip_info.ip));
        ip_.write(ip);
        retry_ = 0;
        ESP_LOGI(TAG, "connected, IP %s (%s.local)", ip.text, CONFIG_ZANG_HOSTNAME);
        xEventGroupSetBits(events_, BIT_GOT_IP);
    }
}

bool Net::load_credentials(char *ssid, size_t ssid_cap, char *pass, size_t pass_cap)
{
    nvs_handle_t h;
    if (nvs_open(NVS_NS, NVS_READONLY, &h) == ESP_OK)
    {
        size_t a = ssid_cap, b = pass_cap;
        bool ok = nvs_get_str(h, "ssid", ssid, &a) == ESP_OK && nvs_get_str(h, "pass", pass, &b) == ESP_OK;
        nvs_close(h);
        if (ok && ssid[0]) return true;
    }
    strlcpy(ssid, CONFIG_ZANG_WIFI_SSID, ssid_cap);
    strlcpy(pass, CONFIG_ZANG_WIFI_PASSWORD, pass_cap);
    return ssid[0] != '\0';
}

esp_err_t Net::set_credentials(const char *ssid, const char *password)
{
    ESP_RETURN_ON_FALSE(ssid && password && strlen(ssid) < 32 && strlen(password) < 64, ESP_ERR_INVALID_ARG, TAG,
                        "bad credentials");
    nvs_handle_t h;
    ESP_RETURN_ON_ERROR(nvs_open(NVS_NS, NVS_READWRITE, &h), TAG, "nvs");
    esp_err_t err = nvs_set_str(h, "ssid", ssid);
    if (err == ESP_OK) err = nvs_set_str(h, "pass", password);
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err;
}

void Net::start_mdns()
{
    if (mdns_init() != ESP_OK) return;
    mdns_hostname_set(CONFIG_ZANG_HOSTNAME);
    mdns_instance_name_set("Zang humanoid");
    mdns_service_add(nullptr, "_zlink", "_udp", ZLINK_UDP_PORT, nullptr, 0);
    mdns_service_add(nullptr, "_zlink", "_tcp", ZLINK_TCP_PORT, nullptr, 0);
}

esp_err_t Net::init()
{
#ifdef CONFIG_ZANG_C2_DOWNLOAD_MODE
    ESP_LOGW(TAG,
             "C2 DOWNLOAD MODE image: no Wi-Fi. Flash the C2 now (make demo-c2-flash), then flash the P4 demo again");
    return c2_reset(true);
#endif
    char ssid[33], pass[65];
    sta_ = load_credentials(ssid, sizeof(ssid), pass, sizeof(pass));
#if CONFIG_ZANG_NET_SOFTAP
    if (!sta_) ESP_LOGI(TAG, "no Wi-Fi SSID: access point only");
#else
    if (!sta_)
    {
        ESP_LOGW(TAG, "no Wi-Fi SSID (NVS or CONFIG_ZANG_WIFI_SSID): network disabled");
        return ESP_ERR_NOT_FOUND;
    }
#endif
    events_ = xEventGroupCreateStatic(&event_buf_);
    ESP_RETURN_ON_FALSE(events_, ESP_ERR_NO_MEM, TAG, "event group");
    const esp_timer_create_args_t ta = {.callback = reconnect_entry, .arg = this, .name = "wifi_reconnect"};
    ESP_RETURN_ON_ERROR(esp_timer_create(&ta, &reconnect_timer_), TAG, "timer");
    if (BOARD_PIN_C2_BOOT >= 0)
    { // make sure the C2 boots its firmware, not ROM download mode
        gpio_config_t io = {.pin_bit_mask = BOARD_BIT(BOARD_PIN_C2_BOOT), .mode = GPIO_MODE_OUTPUT};
        gpio_config(&io);
        gpio_set_level(static_cast<gpio_num_t>(BOARD_PIN_C2_BOOT), 1);
    }
#if CONFIG_ZANG_NET_QUIET_HOSTED
    esp_log_level_set("H_UART_DRV", ESP_LOG_NONE);
#endif
    ESP_RETURN_ON_ERROR(esp_netif_init(), TAG, "netif");
    stack_up_ = true;
    esp_err_t err = esp_event_loop_create_default();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) return err;
    if (sta_)
    {
        esp_netif_t *sta = esp_netif_create_default_wifi_sta();
        esp_netif_set_hostname(sta, CONFIG_ZANG_HOSTNAME);
    }
#if CONFIG_ZANG_NET_SOFTAP
    esp_netif_create_default_wifi_ap();
#endif
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_RETURN_ON_ERROR(esp_wifi_init(&cfg), TAG, "wifi init (is the C2 running zang_c2_hosted?)");
    ESP_RETURN_ON_ERROR(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, event_entry, this), TAG, "wifi evt");
    ESP_RETURN_ON_ERROR(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, event_entry, this), TAG, "ip evt");
    wifi_mode_t mode = WIFI_MODE_STA;
#if CONFIG_ZANG_NET_SOFTAP
    mode = sta_ ? WIFI_MODE_APSTA : WIFI_MODE_AP;
#endif
    ESP_RETURN_ON_ERROR(esp_wifi_set_mode(mode), TAG, "mode");
    if (sta_)
    {
        wifi_config_t wc = {};
        strlcpy(reinterpret_cast<char *>(wc.sta.ssid), ssid, sizeof(wc.sta.ssid));
        strlcpy(reinterpret_cast<char *>(wc.sta.password), pass, sizeof(wc.sta.password));
        wc.sta.threshold.authmode = pass[0] ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
        ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_STA, &wc), TAG, "config");
    }
#if CONFIG_ZANG_NET_SOFTAP
    {
        wifi_config_t ac = {};
        strlcpy(reinterpret_cast<char *>(ac.ap.ssid), CONFIG_ZANG_NET_AP_SSID, sizeof(ac.ap.ssid));
        ac.ap.ssid_len = (uint8_t)strlen(CONFIG_ZANG_NET_AP_SSID);
        strlcpy(reinterpret_cast<char *>(ac.ap.password), CONFIG_ZANG_NET_AP_PASSWORD, sizeof(ac.ap.password));
        ac.ap.channel = CONFIG_ZANG_NET_AP_CHANNEL;
        ac.ap.max_connection = 4;
        const bool open = strlen(CONFIG_ZANG_NET_AP_PASSWORD) < 8;
        if (open && CONFIG_ZANG_NET_AP_PASSWORD[0])
            ESP_LOGW(TAG, "AP password shorter than 8 characters: open network");
        ac.ap.authmode = open ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA2_PSK;
        ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_AP, &ac), TAG, "ap config");
    }
#endif
    ESP_RETURN_ON_ERROR(esp_wifi_start(), TAG, "start");
    esp_wifi_set_ps(WIFI_PS_NONE); // latency over power: ZLink is real-time
    start_mdns();
    if (sta_)
        ESP_LOGI(TAG, "connecting to \"%s\" via ESP32-C2 (ESP-Hosted UART %d baud)", ssid,
                 CONFIG_ESP_HOSTED_UART_BAUDRATE);
    return ESP_OK;
}

esp_err_t Net::wait_connected(uint32_t timeout_ms)
{
    if (!events_) return ESP_ERR_INVALID_STATE;
    EventBits_t b = xEventGroupWaitBits(events_, BIT_GOT_IP, pdFALSE, pdTRUE, pdMS_TO_TICKS(timeout_ms));
    return (b & BIT_GOT_IP) ? ESP_OK : ESP_ERR_TIMEOUT;
}

bool Net::is_connected() const
{
    return events_ && (xEventGroupGetBits(events_) & BIT_GOT_IP);
}

void Net::ip_str(char *buf, size_t cap) const
{
    Ip ip;
    ip_.read(ip);
    strlcpy(buf, ip.text, cap);
}

esp_err_t Net::c2_reset(bool download_mode)
{
    ESP_RETURN_ON_FALSE(BOARD_PIN_C2_EN >= 0, ESP_ERR_NOT_SUPPORTED, TAG, "C2_EN unassigned");
    gpio_config_t io = {.pin_bit_mask = BOARD_BIT(BOARD_PIN_C2_EN), .mode = GPIO_MODE_OUTPUT};
    if (BOARD_PIN_C2_BOOT >= 0) io.pin_bit_mask |= BOARD_BIT(BOARD_PIN_C2_BOOT);
    ESP_RETURN_ON_ERROR(gpio_config(&io), TAG, "gpio");
    if (BOARD_PIN_C2_BOOT >= 0) gpio_set_level(static_cast<gpio_num_t>(BOARD_PIN_C2_BOOT), download_mode ? 0 : 1);
    gpio_set_level(static_cast<gpio_num_t>(BOARD_PIN_C2_EN), 0);
    vTaskDelay(pdMS_TO_TICKS(20));
    gpio_set_level(static_cast<gpio_num_t>(BOARD_PIN_C2_EN), 1); // strap is latched on this edge
    vTaskDelay(pdMS_TO_TICKS(50));
    if (BOARD_PIN_C2_BOOT >= 0 && download_mode)
    {
        ESP_LOGI(TAG, "C2 is in ROM download mode (UART0 GPIO19/20 <-> P4 GPIO%d/%d)", BOARD_PIN_C2_UART_TX,
                 BOARD_PIN_C2_UART_RX);
    }
    return ESP_OK;
}
