/*
 * LinkServer.hpp - ZLink transports on the robot: UDP (real-time, port 4210), TCP (bulk, port 4211) and USB
 * (the USB-Serial-JTAG CDC port, one byte stream carrying every message).
 * One TCP client at a time. The UDP peer is whoever sent the last valid frame; STATE goes back to it. A USB host is
 * "active" while a valid frame has arrived within USB_ACTIVE_MS; the asynchronous messages (STATE, EVENT, camera,
 * mic: sent with LinkVia::UDP) then also go out over USB. The console shares the USB port (its characters are
 * separate ring-buffer items, our frames are written whole), so hosts must resync on the frame magic.
 *
 * Tasks: "zlink_udp" and "zlink_usb" (subscribed to the task watchdog: their receives time out so they can feed it)
 * and "zlink_tcp". Received frames are delivered to the listener on the transport task, so keep the callback short.
 * send() is safe from any task (one mutex around the socket write; no real-time task calls it).
 * The codec (frames, CRC, stream resync) is the pure-C zlink core.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "lwip/sockets.h"
#include "zang_tasks.h"
#include "zlink.h"

enum class LinkVia : uint8_t
{
    UDP = 0,
    TCP = 1,
    USB = 2
};
static constexpr int LINK_N_VIA = 3;

/** Receives every valid frame. Called on the UDP, TCP or USB task (possibly all at once). */
class LinkListener
{
public:
    virtual void on_frame(const zlink_frame_t &frame, LinkVia via) = 0;

protected:
    ~LinkListener() = default;
};

struct LinkStats
{
    uint32_t rx_frames, rx_bad, tx_frames, tx_fail, tcp_clients, usb_dropped;
};

class LinkServer
{
public:
    LinkServer(uint16_t udp_port, uint16_t tcp_port) : udp_port_(udp_port), tcp_port_(tcp_port) {}
    ~LinkServer() = default;
    LinkServer(const LinkServer &) = delete;
    LinkServer &operator=(const LinkServer &) = delete;

    /** Starts the USB link (no network needed) and the transmit lock. Call as soon as the listener can handle frames.
     */
    esp_err_t init(LinkListener *listener);
    /** Binds the UDP / TCP sockets and starts their tasks. Call once lwIP is up (after Net::init), even if Wi-Fi is
     * not. */
    esp_err_t start_net();
    /** Encode and send a message to the current peer on `via`. ESP_ERR_INVALID_STATE if there is no peer yet. */
    esp_err_t send(LinkVia via, uint8_t type, const uint8_t *payload, uint16_t len);
    bool has_peer() const { return udp_peer_valid_.load() || usb_active(); }
    /** A host talks to us over USB right now (valid frame within USB_ACTIVE_MS, port still enumerated). */
    bool usb_active() const;
    LinkStats stats() const;
    void log_stack_marks() const;

private:
    static void udp_entry(void *arg);
    static void tcp_entry(void *arg);
    static void usb_entry(void *arg);
    void udp_run();
    void tcp_run();
    void usb_run();
    esp_err_t usb_init();
    esp_err_t usb_write(const uint8_t *data, size_t n); // under tx_lock_

    uint16_t udp_port_, tcp_port_;
    LinkListener *listener_ = nullptr;
    int udp_sock_ = -1;
    int tcp_client_ = -1; // -1 = none; protected by tx_lock_
    struct sockaddr_storage udp_peer_ = {};
    std::atomic<bool> udp_peer_valid_{false};
    uint16_t tx_seq_ = 0;
    SemaphoreHandle_t tx_lock_ = nullptr;
    StaticSemaphore_t tx_lock_buf_;
    std::atomic<uint32_t> rx_frames_{0}, rx_bad_{0}, tx_frames_{0}, tx_fail_{0}, tcp_clients_{0}, usb_dropped_{0};
    uint8_t udp_rx_[ZLINK_MAX_FRAME];
    uint8_t tx_buf_[ZLINK_MAX_FRAME];
    zlink_stream_t tcp_stream_;
    zlink_stream_t usb_stream_;
    bool usb_up_ = false;
    bool net_started_ = false;
    std::atomic<uint32_t> usb_last_rx_ms_{0};
    std::atomic<bool> usb_seen_{false};
    static constexpr uint32_t USB_ACTIVE_MS = 3000;
    StaticTask<ZANG_TASK_LINK_UDP> udp_task_;
    StaticTask<ZANG_TASK_LINK_TCP> tcp_task_;
    StaticTask<ZANG_TASK_LINK_USB> usb_task_;
};
