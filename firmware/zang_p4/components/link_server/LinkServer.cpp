/* LinkServer.cpp - UDP + TCP (lwIP BSD sockets) and USB-Serial-JTAG transports for ZLink. */
#include "LinkServer.hpp"

#include <cerrno>
#include <cstring>
#include "esp_check.h"
#include "esp_log.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "sdkconfig.h"
#if CONFIG_ZANG_LINK_USB
#include "driver/usb_serial_jtag.h"
#include "driver/usb_serial_jtag_vfs.h"
#endif

static const char *TAG = "link";

esp_err_t LinkServer::init(LinkListener *listener)
{
    ESP_RETURN_ON_FALSE(listener, ESP_ERR_INVALID_ARG, TAG, "null listener");
    listener_ = listener;
    tx_lock_ = xSemaphoreCreateMutexStatic(&tx_lock_buf_);
    ESP_RETURN_ON_FALSE(tx_lock_, ESP_ERR_NO_MEM, TAG, "lock");
    if (usb_init() != ESP_OK) ESP_LOGW(TAG, "USB link not available (Wi-Fi link only)");
    return ESP_OK;
}

esp_err_t LinkServer::start_net()
{
    ESP_RETURN_ON_FALSE(tx_lock_ && listener_, ESP_ERR_INVALID_STATE, TAG, "init() first");
    if (net_started_) return ESP_OK;
    udp_sock_ = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(udp_port_);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (udp_sock_ < 0 || bind(udp_sock_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0)
    {
        ESP_LOGE(TAG, "UDP %u bind failed: errno %d", udp_port_, errno);
        if (udp_sock_ >= 0) close(udp_sock_);
        udp_sock_ = -1;
        return ESP_FAIL;
    }
    // The task feeds the watchdog between frames: wake up at least every 500 ms.
    struct timeval tv = {.tv_sec = 0, .tv_usec = 500000};
    setsockopt(udp_sock_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ESP_RETURN_ON_ERROR(udp_task_.start(udp_entry, this), TAG, "udp task");
    ESP_RETURN_ON_ERROR(tcp_task_.start(tcp_entry, this), TAG, "tcp task");
    net_started_ = true;
    ESP_LOGI(TAG, "listening: UDP %u, TCP %u", udp_port_, tcp_port_);
    return ESP_OK;
}

// ------------------------------------------------------------------ USB (USB-Serial-JTAG CDC)

esp_err_t LinkServer::usb_init()
{
#if CONFIG_ZANG_LINK_USB
    usb_serial_jtag_driver_config_t cfg = {.tx_buffer_size = CONFIG_ZANG_LINK_USB_TX_BYTES,
                                           .rx_buffer_size = CONFIG_ZANG_LINK_USB_RX_BYTES};
    esp_err_t err = usb_serial_jtag_driver_install(&cfg);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) return err; // already installed is fine
    // The console writes through the same driver from now on, so its characters and our frames never interleave
    // inside the FIFO (before this, console output polls the FIFO behind the driver's back).
    usb_serial_jtag_vfs_use_driver();
    zlink_stream_init(&usb_stream_);
    ESP_RETURN_ON_ERROR(usb_task_.start(usb_entry, this), TAG, "usb task");
    usb_up_ = true;
    ESP_LOGI(TAG, "USB link ready (ZLink over the USB-Serial-JTAG port)");
    return ESP_OK;
#else
    return ESP_ERR_NOT_SUPPORTED;
#endif
}

void LinkServer::usb_entry(void *arg)
{
    static_cast<LinkServer *>(arg)->usb_run();
}

void LinkServer::usb_run()
{
#if CONFIG_ZANG_LINK_USB
    esp_task_wdt_add(nullptr);
    uint8_t chunk[256];
    uint32_t crc_seen = 0;
    for (;;)
    {
        esp_task_wdt_reset();
        int n = usb_serial_jtag_read_bytes(chunk, sizeof(chunk), pdMS_TO_TICKS(50));
        if (n <= 0) continue;
        size_t off = 0;
        while (off < (size_t)n)
        {
            off += zlink_stream_push(&usb_stream_, &chunk[off], (size_t)n - off);
            zlink_frame_t f;
            while (zlink_stream_next(&usb_stream_, &f))
            {
                usb_last_rx_ms_ = (uint32_t)(esp_timer_get_time() / 1000);
                usb_seen_ = true;
                rx_frames_++;
                listener_->on_frame(f, LinkVia::USB);
            }
        }
        if (usb_stream_.crc_errors != crc_seen)
        {
            rx_bad_ += usb_stream_.crc_errors - crc_seen;
            crc_seen = usb_stream_.crc_errors;
        }
    }
#endif
}

bool LinkServer::usb_active() const
{
#if CONFIG_ZANG_LINK_USB
    if (!usb_up_ || !usb_seen_.load()) return false;
    if ((uint32_t)(esp_timer_get_time() / 1000) - usb_last_rx_ms_.load() > USB_ACTIVE_MS) return false;
    return usb_serial_jtag_is_connected();
#else
    return false;
#endif
}

esp_err_t LinkServer::usb_write(const uint8_t *data, size_t n)
{
#if CONFIG_ZANG_LINK_USB
    // a whole frame is one ring-buffer item; wait a few ms for room, then drop (the host reads the next STATE anyway)
    if (usb_serial_jtag_write_bytes(data, n, pdMS_TO_TICKS(5)) == (int)n) return ESP_OK;
    usb_dropped_++;
    return ESP_FAIL;
#else
    return ESP_ERR_NOT_SUPPORTED;
#endif
}

void LinkServer::udp_entry(void *arg)
{
    static_cast<LinkServer *>(arg)->udp_run();
}
void LinkServer::tcp_entry(void *arg)
{
    static_cast<LinkServer *>(arg)->tcp_run();
}

void LinkServer::udp_run()
{
    esp_task_wdt_add(nullptr); // the link is critical: a stuck handler must reset the robot, not hang it
    for (;;)
    {
        esp_task_wdt_reset();
        struct sockaddr_storage from;
        socklen_t flen = sizeof(from);
        int n = recvfrom(udp_sock_, udp_rx_, sizeof(udp_rx_), 0, reinterpret_cast<struct sockaddr *>(&from), &flen);
        if (n <= 0) continue; // timeout (feed the watchdog) or a transient error
        zlink_frame_t f;
        size_t used;
        if (zlink_decode(udp_rx_, (size_t)n, &f, &used) != ZLINK_OK || used != (size_t)n)
        {
            rx_bad_++;
            continue;
        }
        xSemaphoreTake(tx_lock_, portMAX_DELAY);
        udp_peer_ = from;
        udp_peer_valid_ = true;
        xSemaphoreGive(tx_lock_);
        rx_frames_++;
        listener_->on_frame(f, LinkVia::UDP);
    }
}

void LinkServer::tcp_run()
{
    int listener = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(tcp_port_);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    int one = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (listener < 0 || bind(listener, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0 ||
        listen(listener, 1) != 0)
    {
        ESP_LOGE(TAG, "TCP %u listen failed: errno %d", tcp_port_, errno);
        vTaskDelete(nullptr);
        return;
    }
    uint8_t chunk[512];
    for (;;)
    {
        int c = accept(listener, nullptr, nullptr);
        if (c < 0) continue;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        xSemaphoreTake(tx_lock_, portMAX_DELAY);
        tcp_client_ = c;
        xSemaphoreGive(tx_lock_);
        tcp_clients_++;
        zlink_stream_init(&tcp_stream_);
        ESP_LOGI(TAG, "TCP client connected");
        for (;;)
        {
            int n = recv(c, chunk, sizeof(chunk), 0);
            if (n <= 0) break;
            size_t off = 0;
            while (off < (size_t)n)
            {
                off += zlink_stream_push(&tcp_stream_, &chunk[off], (size_t)n - off);
                zlink_frame_t f;
                while (zlink_stream_next(&tcp_stream_, &f))
                {
                    rx_frames_++;
                    listener_->on_frame(f, LinkVia::TCP);
                }
            }
        }
        xSemaphoreTake(tx_lock_, portMAX_DELAY);
        tcp_client_ = -1;
        xSemaphoreGive(tx_lock_);
        close(c);
        ESP_LOGI(TAG, "TCP client gone (crc errors %lu)", (unsigned long)tcp_stream_.crc_errors);
    }
}

esp_err_t LinkServer::send(LinkVia via, uint8_t type, const uint8_t *payload, uint16_t len)
{
    ESP_RETURN_ON_FALSE(tx_lock_, ESP_ERR_INVALID_STATE, TAG, "not started");
    esp_err_t err = ESP_ERR_INVALID_STATE; // no peer on any channel
    xSemaphoreTake(tx_lock_, portMAX_DELAY);
    size_t n = 0;
    if (zlink_encode(type, tx_seq_++, payload, len, tx_buf_, sizeof(tx_buf_), &n) != ZLINK_OK)
    {
        err = ESP_ERR_INVALID_SIZE;
    }
    else
    {
        bool sent = false, failed = false;
        if (via == LinkVia::UDP && udp_peer_valid_)
        {
            if (sendto(udp_sock_, tx_buf_, n, 0, reinterpret_cast<struct sockaddr *>(&udp_peer_),
                       sizeof(struct sockaddr_in)) == (int)n)
                sent = true;
            else
                failed = true;
        }
        else if (via == LinkVia::TCP && tcp_client_ >= 0)
        {
            if (::send(tcp_client_, tx_buf_, n, 0) == (int)n)
                sent = true;
            else
                failed = true;
        }
        // the asynchronous messages (via UDP) also go to a USB host; replies to a USB frame go back over USB only
        if ((via == LinkVia::USB || via == LinkVia::UDP) && usb_active())
        {
            if (usb_write(tx_buf_, n) == ESP_OK)
                sent = true;
            else
                failed = true;
        }
        err = sent ? ESP_OK : (failed ? ESP_FAIL : ESP_ERR_INVALID_STATE);
    }
    if (err == ESP_OK)
        tx_frames_++;
    else if (err == ESP_FAIL)
        tx_fail_++;
    xSemaphoreGive(tx_lock_);
    return err;
}

LinkStats LinkServer::stats() const
{
    return {rx_frames_.load(), rx_bad_.load(),      tx_frames_.load(),
            tx_fail_.load(),   tcp_clients_.load(), usb_dropped_.load()};
}

void LinkServer::log_stack_marks() const
{
    ESP_LOGI(TAG, "stack free min: %s %u B of %u, %s %u B of %u, %s %u B of %u", udp_task_.name(),
             (unsigned)udp_task_.stack_free_min(), (unsigned)udp_task_.stack_size(), tcp_task_.name(),
             (unsigned)tcp_task_.stack_free_min(), (unsigned)tcp_task_.stack_size(), usb_task_.name(),
             (unsigned)usb_task_.stack_free_min(), (unsigned)usb_task_.stack_size());
}
