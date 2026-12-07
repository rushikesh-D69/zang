/*
 * Net.hpp - Wi-Fi station (and, with CONFIG_ZANG_NET_SOFTAP, an access point) through the ESP32-C2 co-processor
 * (ESP-Hosted over UART + esp_wifi_remote), mDNS. Credentials: NVS ("zang_net") first, Kconfig defaults second. mDNS:
 * <hostname>.local, _zlink._udp:4210. No task of its own: events arrive on the default event loop task; reconnects are
 * scheduled with an esp_timer (the event handler never sleeps).
 */
#pragma once

#include <cstddef>
#include "SeqLock.hpp"
#include "esp_err.h"
#include "esp_event.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"

class Net
{
public:
    Net() = default;
    ~Net() = default;
    Net(const Net &) = delete;
    Net &operator=(const Net &) = delete;

    /** Start Wi-Fi (non-blocking). ESP_ERR_NOT_FOUND if no SSID is configured anywhere. */
    esp_err_t init();
    /** Wait for an IP. ESP_ERR_TIMEOUT on timeout. Safe from any task. */
    esp_err_t wait_connected(uint32_t timeout_ms);
    bool is_connected() const;
    /** lwIP is initialised (sockets can be created) even if Wi-Fi itself did not come up. */
    bool stack_up() const { return stack_up_; }
    /** Dotted IPv4 address into buf ("" if not connected). Safe from any task. */
    void ip_str(char *buf, size_t cap) const;

    /** Persist credentials in NVS (used from the next init / reboot). */
    static esp_err_t set_credentials(const char *ssid, const char *password);
    /**
     * Reset the C2 through EN_C2, optionally holding BOOT_C2 low to enter its ROM download mode (for flashing the
     * C2 from the P4 with esp-serial-flasher later). Do not call while ESP-Hosted is running unless you restart it.
     */
    static esp_err_t c2_reset(bool download_mode);

private:
    struct Ip
    {
        char text[16];
    };

    static void event_entry(void *arg, esp_event_base_t base, int32_t id, void *data);
    static void reconnect_entry(void *arg);
    void on_event(esp_event_base_t base, int32_t id, void *data);
    static bool load_credentials(char *ssid, size_t ssid_cap, char *pass, size_t pass_cap);
    static void start_mdns();

    StaticEventGroup_t event_buf_;
    EventGroupHandle_t events_ = nullptr;
    esp_timer_handle_t reconnect_timer_ = nullptr;
    SeqLock<Ip> ip_;
    int retry_ = 0;
    bool sta_ = false; // a station SSID is configured
    bool stack_up_ = false;
};
