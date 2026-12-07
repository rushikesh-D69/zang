/*
 * Display.hpp - SPI TFT: face (SDF renderer + animation engine), images, text, camera preview, status.
 *
 * Accelerators: PPA SRM (scale / crop / byte-swap of images and camera frames, dirty-rectangle copies into the DMA
 * line buffers), PPA FILL (clears), PPA BLEND (text and status overlay), the hardware JPEG decoder, and the SPI GDMA
 * through esp_lcd. Every one has a CPU fallback and is checked at boot (Ppa::init). The face itself is drawn by the
 * CPU (FPU) with bounding-box culling.
 *
 * Task: "display" (core 0). It is the only owner of the framebuffer, the face engine, the mode state and the PPA
 * client; every other task sends it messages (RpcQueue). Calls that carry a pointer wait for the display task to
 * finish with it, so the caller's buffer is never touched afterwards. All methods are safe from any task.
 *
 * Modes (ZLink DISPLAY_MODE): 0 face, 1 image, 2 text, 3 camera preview, 4 status, 5 cockpit (an app-drawn scene: the
 * demo build registers its renderer with set_renderer(); without one, mode 5 is refused).
 * The class holds task stacks, so it must be a static object (internal RAM).
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include "DmaBuffer.hpp"
#include "FaceEngine.hpp"
#include "JpegDecoder.hpp"
#include "Ppa.hpp"
#include "RpcQueue.hpp"
#include "canvas.h"
#include "esp_err.h"
#include "esp_lcd_types.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "zang_tasks.h"

enum class DisplayMode : uint8_t
{
    FACE = 0,
    IMAGE = 1,
    TEXT = 2,
    CAMERA = 3,
    STATUS = 4,
    COCKPIT = 5, // drawn every frame by the registered Renderer (demo build)
};

/** Coarse faces used by the app state machine; each maps to a faces.json emotion. */
enum class DisplayFace : uint8_t
{
    NEUTRAL = 0,
    HAPPY,
    SAD,
    SURPRISED,
    SLEEPY,
    LISTENING,
    THINKING,
    FAULT, // the error face (X eyes in red)
    COUNT
};

/** What the boot self-test measured. Times are per frame, in milliseconds; "spi" is the time not spent in PPA. */
struct DisplayTimings
{
    float full_fps;                    // full-screen fill + send frames per second
    float partial_fps;                 // face-region render + send frames per second
    float fill_ppa_ms;                 // clearing the framebuffer with the PPA
    float fill_cpu_ms;                 // the same with the CPU loop
    float copy_ppa_ms;                 // framebuffer -> DMA line buffers for a full frame (PPA)
    float spi_ms;                      // full frame on the wire (frame time minus PPA waiting)
    float face_render_ms;              // CPU time to render the face region
    float jpeg_ms;                     // hardware JPEG decode of the 320x240 test image (0 if no decoder)
    float srm_ppa_ms;                  // PPA crop + scale of the decoded image to 240x240
    float srm_cpu_ms;                  // the CPU nearest-neighbour scaler for comparison
    bool ppa_fill, ppa_srm, ppa_blend; // which PPA blocks are in use
};

class Display
{
public:
    static constexpr const char *IMAGE_DIR = "/sdcard/img"; // stored images: IMAGE_DIR/<id>.jpg (SD mount + /img)

    /** Draws the whole 240 x 240 scene of mode 5 into c (stride c->w) on the display task, every frame. Must be fast
     * (no blocking, no locks held by other tasks) and only read state through lock-free snapshots. */
    using Renderer = void (*)(canvas_t *c, uint32_t now_ms, void *ctx);
    /** Playhead of the current motion stream, for FACE_TRACK. Returns false when no stream plays. */
    using StreamSource = bool (*)(void *ctx, uint32_t *stream_id, uint32_t *pos_ms);

    Display() = default;
    ~Display() = default;
    Display(const Display &) = delete;
    Display &operator=(const Display &) = delete;

    /** ESP_ERR_NOT_SUPPORTED if the LCD pins are unassigned. Starts the display task. */
    esp_err_t init();
    esp_err_t set_backlight(uint8_t percent);
    void set_stream_source(StreamSource fn, void *ctx);
    /** Register the mode-5 renderer (nullptr unregisters; the display falls back to the face). */
    esp_err_t set_renderer(Renderer fn, void *ctx);

    // ---- face (mode 0). FACE_SET / FACE_PARAMS / FACE_TRACK also switch to face mode.
    esp_err_t face_set(uint8_t emotion, uint8_t intensity, uint16_t blend_ms, int8_t gaze_x, int8_t gaze_y,
                       uint8_t flags);
    esp_err_t face_params(uint16_t blend_ms, int n, const uint8_t *ids, const float *values);
    esp_err_t face_track(uint32_t stream_id, const face_key_t *keys, int n);
    esp_err_t set_face(DisplayFace face);

    // ---- other modes
    /** Mode 1 shows image_id: the cached last decoded image, else IMAGE_DIR/<id>.jpg (ESP_ERR_NOT_FOUND). */
    esp_err_t set_mode(DisplayMode mode, uint16_t image_id);
    DisplayMode mode() const { return static_cast<DisplayMode>(pub_mode_.load()); }
    uint8_t emotion() const { return pub_emotion_.load(); }
    /** Text (mode 2): size 1..4, RGB565 colours, duration 0 = until the mode changes, else back to the face after it.
     */
    esp_err_t show_text(uint8_t size, uint16_t fg, uint16_t bg, uint16_t duration_ms, const char *text, int n);
    /** One status text for mode 4 (ASCII, wraps). */
    esp_err_t set_status(const char *text);
    /** Decode a JPEG (hardware), fit it into 240x240 (PPA) and show it as image_id (mode 1). */
    esp_err_t show_jpeg(uint16_t image_id, const uint8_t *jpg, size_t len);
    /** Same for raw RGB565 little-endian 240x240 (DISPLAY_IMAGE format 0). */
    esp_err_t show_rgb565(uint16_t image_id, const uint16_t *px, size_t n_px);
    /** Camera preview frame (JPEG); drawn only while the mode is 3 (centre-cropped to the panel). */
    esp_err_t camera_frame(const uint8_t *jpg, size_t len);
    /** Blit RGB565 pixels (native little-endian uint16) into the framebuffer. */
    esp_err_t blit_rgb565(int x, int y, int w, int h, const uint16_t *px);
    /** Store a JPEG as IMAGE_DIR/<id>.jpg (creates the folder). Does not need the display. */
    static esp_err_t store_jpeg(uint16_t image_id, const uint8_t *jpg, size_t len);
    /** Buffers for DISPLAY_IMAGE reassembly (cache-line aligned DMA-capable PSRAM) and their release. */
    static void *alloc_image_buffer(size_t n) { return JpegDecoder::alloc_input(n); }
    static void free_image_buffer(void *p) { JpegDecoder::free_input(p); }

    /** Measure frame rates and the accelerator timings (blocks the animator for a few seconds); logs the result. */
    esp_err_t self_test(DisplayTimings *out);
    void log_stack_marks() const;

private:
    static constexpr int TRACK_CHUNK = 16;
    static constexpr int MAX_PARAMS = 32;
    static constexpr int TEXT_MAX = 256;
    enum class Msg : uint8_t
    {
        FACE_SET,
        FACE_PARAMS,
        FACE_TRACK,
        SET_MODE,
        SHOW_TEXT,
        SET_STATUS,
        SET_STREAM_SOURCE,
        SET_RENDERER,
        IMAGE,
        RGB565,
        CAMERA,
        BLIT,
        SELF_TEST
    };
    struct Message
    {
        Msg type;
        union
        {
            struct
            {
                uint8_t emotion, intensity;
                uint16_t blend_ms;
                int8_t gaze_x, gaze_y;
                uint8_t flags;
            } face_set;
            struct
            {
                uint16_t blend_ms;
                uint8_t n;
                uint8_t ids[MAX_PARAMS];
                float values[MAX_PARAMS];
            } params;
            struct
            {
                uint32_t stream_id;
                uint8_t n;
                face_key_t keys[TRACK_CHUNK];
            } track;
            struct
            {
                uint8_t mode;
                uint16_t image_id;
            } set_mode;
            struct
            {
                uint8_t size;
                uint16_t fg, bg, duration_ms, n;
                char text[TEXT_MAX];
            } text;
            struct
            {
                char text[64];
            } status;
            struct
            {
                StreamSource fn;
                void *ctx;
            } stream;
            struct
            {
                Renderer fn;
                void *ctx;
            } renderer;
            struct
            {
                uint16_t image_id;
                const DecodedImage *dec;
            } image;
            struct
            {
                uint16_t image_id;
                const uint16_t *px;
            } rgb565;
            struct
            {
                const DecodedImage *dec;
            } camera;
            struct
            {
                int x, y, w, h;
                const uint16_t *px;
            } blit;
        };
    };
    using Queue = RpcQueue<Message, 24>;

    static bool on_trans_done(esp_lcd_panel_io_handle_t io, esp_lcd_panel_io_event_data_t *e, void *ctx);
    static void task_entry(void *arg);
    void run();
    esp_err_t handle(const Message &m);
    void frame();
    esp_err_t backlight_init();
    esp_err_t panel_init();

    // framebuffer and pixel pipeline (display task only)
    void flush();
    void flush_wait();
    void clear_bg();
    void fill_canvas(int x, int y, int w, int h, uint16_t rgb565);
    void draw_text_block(const char *text, int n, int scale, uint16_t fg, uint16_t bg);
    void draw_image_screen();
    void fit_to(const DecodedImage &dec, img_fit_t mode, uint16_t *dst, size_t dst_bytes, int dst_w, int dst_h);
    void set_mode_task(DisplayMode m);
    void to_face();
    esp_err_t load_sd_image(uint16_t id);
    esp_err_t show_decoded(uint16_t image_id, const uint8_t *jpg, size_t len);
    esp_err_t post(const Message &m) { return commands_.post(m); }
    esp_err_t self_test_run();

    esp_lcd_panel_io_handle_t io_ = nullptr;
    esp_lcd_panel_handle_t panel_ = nullptr;
    DmaBuffer canvas_buf_;  // W x H framebuffer, panel byte order, PSRAM
    DmaBuffer img_buf_;     // 240 x 240 cached image, panel byte order, PSRAM
    DmaBuffer cam_buf_;     // 240 x 240 CPU-fallback target of the camera scaler
    DmaBuffer line_[2];     // DMA line buffers, internal RAM
    DmaBuffer overlay_buf_; // ARGB8888 glyph overlay for the PPA blend (PSRAM)
    DmaBuffer scratch_buf_; // blend output before the byte swap into the framebuffer (PSRAM)
    canvas_t canvas_ = {};
    int next_line_ = 0;
    SemaphoreHandle_t inflight_ = nullptr; // counting, 2: one token per free DMA line buffer (given from the SPI ISR)
    StaticSemaphore_t inflight_buf_;
    Ppa ppa_;
    JpegDecoder jpeg_;
    FaceEngine face_;
    Queue commands_;

    // owned by the display task
    DisplayMode mode_ = DisplayMode::FACE;
    bool mode_dirty_ = false;
    StreamSource stream_fn_ = nullptr;
    void *stream_ctx_ = nullptr;
    Renderer renderer_fn_ = nullptr;
    void *renderer_ctx_ = nullptr;
    uint16_t img_id_ = 0;
    bool img_valid_ = false;
    char text_[TEXT_MAX] = {};
    int text_n_ = 0;
    uint8_t text_size_ = 1;
    uint16_t text_fg_ = 0, text_bg_ = 0;
    int64_t text_until_ms_ = 0; // 0 = until changed
    char status_[64] = {};
    uint32_t flush_ppa_us_ = 0; // PPA waiting time inside flush(), for the self-test
    DisplayTimings timings_ = {};

    // published
    std::atomic<uint8_t> pub_mode_{0};
    std::atomic<uint8_t> pub_emotion_{0};
    std::atomic<uint8_t> backlight_{0};
    std::atomic<bool> pub_img_valid_{false};
    std::atomic<bool> pub_has_renderer_{false};
    std::atomic<uint16_t> pub_img_id_{0};
    bool ready_ = false;

    StaticTask<ZANG_TASK_DISPLAY> task_;
};
