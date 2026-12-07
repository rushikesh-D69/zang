/*
 * Camera.hpp - DVP camera (OV2640 via esp_cam_sensor) on the P4 DVP controller (LCD_CAM + GDMA).
 *
 * Capture modes (Kconfig):
 *   default                 the OV2640 compresses to JPEG itself (QVGA 320x240 or VGA 640x480)
 *   ZANG_CAMERA_YUV_MODE    the sensor sends YUV422, the P4 hardware JPEG encoder compresses it (falls back to the
 *                           sensor JPEG if the encoder cannot be created)
 * Either way the frame callback receives a JPEG.
 *
 * Task: "camera". It owns the DVP controller and the sensor; finished frames arrive from the DMA ISR through a
 * queue, and configure()/start()/stop() are executed on that task (RpcQueue), so no lock is shared with the callback.
 * The callback runs on the camera task and must return quickly; the frame buffer is only valid inside it.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include "Board.hpp"
#include "RpcQueue.hpp"
#include "StaticQueue.hpp"
#include "esp_cam_ctlr.h"
#include "esp_err.h"
#include "zang_tasks.h"

struct CameraFrame
{
    const uint8_t *data;
    size_t len; // JPEG size in bytes
    int width, height;
    bool jpeg;    // always true
    int64_t t_us; // capture-complete time (esp_timer)
    uint32_t seq;
};

enum class CameraSize : uint8_t
{
    QVGA = 0, // 320x240
    VGA = 1,  // 640x480
    COUNT
};

struct CameraStats
{
    uint32_t frames, dropped;
    float fps;
    const char *sensor; // e.g. "OV2640"
    const char *format;
};

class Camera
{
public:
    using FrameCallback = void (*)(const CameraFrame *frame, void *ctx);

    explicit Camera(Board &board) : board_(board) {}
    ~Camera() = default;
    Camera(const Camera &) = delete;
    Camera &operator=(const Camera &) = delete;

    /** ESP_ERR_NOT_SUPPORTED if disabled in Kconfig or pins unassigned; ESP_ERR_NOT_FOUND if no sensor answers. */
    esp_err_t init();
    /** Resolution and JPEG quality (1..100). A new size rebuilds the DVP controller (about 100 ms; frames are lost). */
    esp_err_t configure(CameraSize size, uint8_t quality);
    /** Start the sensor stream: cb runs on the camera task for every JPEG frame. */
    esp_err_t start(FrameCallback cb, void *ctx);
    esp_err_t stop();
    esp_err_t get_stats(CameraStats *out) const;
    void log_stack_marks() const;

private:
    static constexpr int N_BUF = 2;
    enum class Op : uint8_t
    {
        CONFIGURE,
        START,
        STOP
    };
    struct Command
    {
        Op op;
        CameraSize size;
        uint8_t quality;
        FrameCallback cb;
        void *ctx;
    };

    static bool on_get_new_trans(esp_cam_ctlr_handle_t h, esp_cam_ctlr_trans_t *t, void *arg);
    static bool on_trans_finished(esp_cam_ctlr_handle_t h, esp_cam_ctlr_trans_t *t, void *arg);
    static void task_entry(void *arg);
    void run();
    esp_err_t execute(const Command &c);
    void process_frame(const esp_cam_ctlr_trans_t &t);
    void release_buffer(const uint8_t *buf);
    esp_err_t detect_sensor();
    esp_err_t set_quality();
    esp_err_t configure_sensor();
    esp_err_t sensor_stream(bool on);
    esp_err_t ctlr_start();
    esp_err_t ctlr_up();
    void ctlr_down();
    esp_err_t encoder_init();
    esp_err_t encode(const uint8_t *yuv, size_t len, const uint8_t **jpeg, size_t *jpeg_len);

    Board &board_;

    // owned by the camera task
    esp_cam_ctlr_handle_t ctlr_ = nullptr;
    void *sensor_ = nullptr; // esp_cam_sensor_device_t
    uint8_t *buf_[N_BUF] = {};
    size_t buf_len_ = 0;
    FrameCallback cb_ = nullptr;
    void *cb_ctx_ = nullptr;
    bool running_ = false, up_ = false, enabled_ = false;
    bool yuv_ = false; // YUV422 capture + hardware JPEG encode
    CameraSize size_ = CameraSize::QVGA;
    uint8_t quality_ = 60;
    uint32_t seq_ = 0;
    int64_t t_first_ = 0;
    void *encoder_ = nullptr; // jpeg_encoder_handle_t
    uint8_t *jpeg_out_ = nullptr;
    size_t jpeg_cap_ = 0;

    // shared with the DMA ISR
    std::atomic<uint32_t> busy_{0}; // bit i: buffer i is being filled or is held by the task
    std::atomic<uint32_t> dropped_{0};
    StaticQueue<esp_cam_ctlr_trans_t, N_BUF> done_;

    // published
    std::atomic<uint32_t> frames_{0};
    std::atomic<bool> ready_{false};
    RpcQueue<Command, 4> commands_;
    StaticTask<ZANG_TASK_CAMERA> task_;
};
