/*
 * App.hpp - wires the drivers to ZLink: dispatches host messages, runs the robot state machine, publishes STATE.
 *
 * Tasks: state_tx (STATE publisher), app_evt (motion events -> state machine + EVENT messages). ZLink frames
 * arrive on the link server's tasks and are handled in place.
 * Any module pointer may be null (driver absent or skipped): the app degrades instead of failing.
 * Built once in app_main and injected with its modules; nothing here is global.
 */
#pragma once

#include <atomic>
#include <cstdint>
#include "app_sm.h"
#include "Audio.hpp"
#include "Board.hpp"
#include "Camera.hpp"
#include "Display.hpp"
#include "esp_err.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "Storage.hpp"
#include "Imu.hpp"
#include "LinkServer.hpp"
#include "Net.hpp"
#include "img_asm.h"
#include "Motion.hpp"
#include "zang_tasks.h"
#include "zlink.h"

/**
 * Optional build-profile extension (the demo build's Demo module). It sees every ZLink frame before the App and may
 * claim it (its own messages, or a display mode only it can draw). For frames it does not claim it may still react,
 * e.g. stop its own motion when the host takes over. Runs on the link tasks: must not block.
 */
class AppExtension
{
public:
    /** true = consumed; then *ack >= 0 is sent back as an ACK status (-1 = no ACK). */
    virtual bool on_frame(const zlink_frame_t &f, int *ack) = 0;
    /** OR-ed into HELLO_ACK.fw_ver (e.g. ZLINK_FW_DEMO_BIT). */
    virtual uint16_t hello_flags() const { return 0; }

protected:
    ~AppExtension() = default;
};

class App : public LinkListener
{
public:
    struct Config
    {
        Board *board = nullptr;
        Motion *motion = nullptr;
        Audio *audio = nullptr;
        Display *display = nullptr;
        Camera *camera = nullptr;
        Imu *imu = nullptr;
        Storage *storage = nullptr;
        Net *net = nullptr;
        LinkServer *link = nullptr;
        AppExtension *ext = nullptr; // build-profile extension (demo build), may be null
        bool board_ok = false;       // false = pin conflict: stay in ESTOP
    };

    explicit App(const Config &cfg);
    ~App() = default;
    App(const App &) = delete;
    App &operator=(const App &) = delete;

    /** Starts the ZLink server, the STATE publisher and the event task. Call once, after the drivers. */
    esp_err_t init();
    /** Log the stack high-water mark of every task (called at boot and again once the robot has run a while). */
    void log_stack_marks() const;

    // ---- for the extension (safe from any task)
    /** Moving commands are allowed (torque on, not latched in ESTOP). */
    bool can_move() const { return app_sm_can_move(state_.load()); }
    bool estopped() const { return state_.load() == APP_ESTOP; }
    /** A host (studio) has talked to us over UDP. */
    bool host_linked() const { return cfg_.link && cfg_.link->has_peer(); }
    /** Send an EVENT to the host (no-op without a link). */
    void emit_event(uint8_t kind, const uint8_t *data, uint16_t n) { send_event(kind, data, n); }
    /** The extension started its own motion stream (keeps the state machine in step). */
    void ext_stream_started() { sm(APP_EV_STREAM_START); }
    /** Run a CMD as if the host had sent it (e.g. TORQUE_ON for an autostart). */
    esp_err_t local_cmd(uint8_t code);
    /** Play an SD .zact (absolute path, or relative to the SD root) with its companion audio, exactly like CMD
     *  PLAY_FILE: the audio is started from the motion clock. */
    esp_err_t play_file(const char *path);
    /** Ease home over move_ms (like CMD GO_HOME). */
    esp_err_t go_home(uint16_t move_ms);
    /** Move every joint to q (model rad) in move_ms, like JOINT_TARGETS from a host (needs torque on). */
    esp_err_t move_to(const float *q, uint16_t move_ms);

private:
    // ---- ZLink dispatch (App.cpp)
    static bool stream_source_entry(void *ctx, uint32_t *stream_id, uint32_t *pos_ms);
    static void audio_start_entry(void *arg);
    static void state_task_entry(void *arg);
    static void event_task_entry(void *arg);
    static void marks_entry(void *arg);

    void on_frame(const zlink_frame_t &f, LinkVia via) override;
    void on_motion_event(const MotionEvent &ev);
    void event_task();
    esp_err_t do_cmd(const zlink_cmd_t *cmd, LinkVia via);
    esp_err_t cmd_play_file(const zlink_cmd_t *cmd);
    void send_calib_report(LinkVia via);
    void send_event(uint8_t kind, const uint8_t *data, uint16_t n);
    void send(LinkVia via, uint8_t type, const uint8_t *payload, uint16_t len);
    bool sm(app_event_t ev);
    void show_state(app_state_t st);
    void state_task();
    void publish_state();
    static uint8_t err_to_status(esp_err_t e);

    // ---- media messages (AppMedia.cpp)
    bool on_media_frame(const zlink_frame_t *f, LinkVia via, int rx);
    esp_err_t media_cmd(const zlink_cmd_t *cmd);
    void media_init();
    void on_display_image(const zlink_frame_t *f, LinkVia via);
    void image_done(uint16_t id, uint8_t status, uint16_t seq, LinkVia via);
    esp_err_t cmd_camera_stream(const zlink_cmd_t *cmd);
    esp_err_t cmd_snapshot();
    esp_err_t cmd_mic_stream(const zlink_cmd_t *cmd);
    void cam_reconcile();
    void cam_send_frame(const CameraFrame *f);
    bool preview_wanted();
    static void on_cam_frame_entry(const CameraFrame *f, void *ctx);
    static void cam_timer_entry(void *arg);
    static void on_mic_entry(const int16_t *pcm, size_t n, uint32_t rate, void *ctx);
    void on_cam_frame(const CameraFrame *f);
    void on_mic(const int16_t *pcm, size_t n, uint32_t rate);
    uint8_t display_mode() const;
    uint8_t emotion() const;

    Config cfg_;
    std::atomic<app_state_t> state_{APP_BOOT};
    std::atomic<uint8_t> state_hz_{0};
    StaticTask<ZANG_TASK_STATE_TX> state_task_;
    StaticTask<ZANG_TASK_APP_EVENTS> event_task_;
    esp_timer_handle_t marks_timer_ = nullptr;

    // audio
    uint32_t audio_stream_id_ = 0;
    bool audio_stream_open_ = false;
    bool opus_warned_ = false;
    esp_timer_handle_t audio_start_timer_ = nullptr;
    char pending_audio_[96] = {};

    // Per-transport scratch for decoded messages (UDP and TCP tasks may be inside on_frame at the same time).
    struct RxScratch
    {
        zlink_traj_chunk_t chunk;
        uint16_t dt[ZLINK_TRAJ_MAX_FRAMES];
        float q[ZLINK_TRAJ_MAX_FRAMES][ZLINK_N_JOINTS];
        zlink_face_params_t face_params;
        zlink_face_track_t face_track;
        face_key_t keys[ZLINK_FACE_MAX_KEYS];
    };
    RxScratch rx_[LINK_N_VIA]; // one per transport task (UDP, TCP, USB)

    // media
    std::atomic<bool> host_face_{false};
    img_asm_t img_;
    SemaphoreHandle_t cam_lock_ = nullptr;
    bool cam_stream_ = false;
    CameraSize cam_size_ = CameraSize::QVGA;
    uint8_t cam_fps_ = 10, cam_quality_ = 0;
    bool snapshot_ = false;
    int warmup_ = 0; // frames to skip after a cold start for a snapshot (auto exposure)
    bool cam_running_ = false;
    int64_t next_send_us_ = 0, next_preview_us_ = 0;
    uint32_t frame_id_ = 0;
    esp_timer_handle_t cam_timer_ = nullptr;
    uint8_t cam_pkt_[ZLINK_MAX_PAYLOAD];
    uint8_t mic_pkt_[ZLINK_MAX_PAYLOAD];
    bool mic_on_ = false;
};
