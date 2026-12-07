/*
 * Display.cpp - SPI TFT bring-up, face/image/text/camera/status modes, dirty-rect flushing.
 *
 * Pixel path (see Display.hpp for the accelerators):
 *   framebuffer (PSRAM, panel byte order) --PPA SRM copy--> DMA line buffer --esp_lcd/SPI GDMA--> panel
 *   JPEG --HW decoder--> RGB565 --PPA SRM crop/scale/byte-swap--> framebuffer or image cache
 *   text --CPU glyphs into an ARGB overlay--> PPA blend over the filled background --> framebuffer
 * Everything that touches the framebuffer runs on the display task.
 */
#include "Display.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include "board.h"
#include "canvas.h"
#include "driver/ledc.h"
#include "driver/spi_master.h"
#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_lcd_panel_io.h"
#include "esp_lcd_panel_ops.h"
#include "esp_lcd_panel_vendor.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "face_sdf.h"
#include "faces_lib.h"
#include "ppa_plan.h"
#include "sdkconfig.h"
#if CONFIG_ZANG_LCD_ILI9341
#include "esp_lcd_ili9341.h"
#elif CONFIG_ZANG_LCD_GC9A01
#include "esp_lcd_gc9a01.h"
#endif
#if CONFIG_ZANG_LCD_SELF_TEST
#include "selftest_jpeg.h"
#endif

static const char *TAG = "display";

namespace
{
constexpr int W = CONFIG_ZANG_LCD_WIDTH;
constexpr int H = CONFIG_ZANG_LCD_HEIGHT;
constexpr int LINES = CONFIG_ZANG_LCD_LINES_PER_BUF;
constexpr spi_host_device_t LCD_HOST = SPI2_HOST;
constexpr ledc_timer_t BL_TIMER = LEDC_TIMER_1;
constexpr ledc_channel_t BL_CHAN = LEDC_CHANNEL_1;
constexpr int FACE_PX = 240; // the face / images are 240 x 240, centred on the panel
constexpr int OX = (W - FACE_PX) / 2;
constexpr int OY = (H - FACE_PX) / 2;
constexpr int FIT_MIN_PERMILLE = 900; // PPA fit is used when it loses at most 10% of the ideal size
static_assert(W >= FACE_PX && H >= FACE_PX, "the face renderer needs a panel of at least 240 x 240");
#if CONFIG_ZANG_LCD_ROT_90 || CONFIG_ZANG_LCD_ROT_270
static_assert(CONFIG_ZANG_LCD_WIDTH == CONFIG_ZANG_LCD_HEIGHT, "90 / 270 degree rotation needs a square panel");
#endif
#if CONFIG_ZANG_LCD_ILI9341
const char *PANEL_NAME = "ILI9341";
#elif CONFIG_ZANG_LCD_GC9A01
const char *PANEL_NAME = "GC9A01";
#else
const char *PANEL_NAME = "ST7789";
#endif

inline uint32_t now_ms32()
{
    return (uint32_t)(esp_timer_get_time() / 1000);
}
inline uint32_t us_since(int64_t t0)
{
    return (uint32_t)(esp_timer_get_time() - t0);
}
inline uint32_t argb_opaque(uint16_t rgb565)
{ // 5/6/5 -> 8 bits by replicating the top bits, so white stays white
    uint32_t r = (rgb565 >> 11) & 31, g = (rgb565 >> 5) & 63, b = rgb565 & 31;
    return 0xFF000000u | (((r << 3) | (r >> 2)) << 16) | (((g << 2) | (g >> 4)) << 8) | ((b << 3) | (b >> 2));
}
} // namespace

// ------------------------------------------------------------------ SPI completion (ISR)

bool IRAM_ATTR Display::on_trans_done(esp_lcd_panel_io_handle_t io, esp_lcd_panel_io_event_data_t *e, void *ctx)
{
    Display *self = static_cast<Display *>(ctx);
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(self->inflight_, &woken);
    return woken == pdTRUE;
}

// ------------------------------------------------------------------ framebuffer -> panel

/**
 * Send the canvas' dirty rectangle. Transfers complete in order, so taking a token guarantees the buffer used two
 * transfers ago is free again. The rectangle is copied into the line buffer by the PPA (2D-DMA) while the previous
 * chunk is still on the wire; the CPU only waits for the copy.
 */
void Display::flush()
{
    canvas_t *c = &canvas_;
    if (!c->has_dirty) return;
    const int x0 = c->dx0, x1 = c->dx1 + 1, w = x1 - x0;
    for (int y = c->dy0; y <= c->dy1; y += LINES)
    {
        int n = c->dy1 + 1 - y;
        if (n > LINES) n = LINES;
        xSemaphoreTake(inflight_, portMAX_DELAY);
        DmaBuffer &line = line_[next_line_];
        next_line_ ^= 1;
        const int64_t t0 = esp_timer_get_time();
        esp_err_t err = ppa_.copy(canvas_buf_.data(), W, H, x0, y, w, n, line.data(), line.capacity());
        if (err == ESP_OK)
        {
            line.dma_wrote(0, (size_t)w * n * 2); // PPA wrote it; drop stale lines before the SPI driver syncs
        }
        else
        { // CPU fallback
            for (int k = 0; k < n; k++)
                memcpy(&line.px()[k * w], &c->px[(y + k) * W + x0], (size_t)w * 2);
        }
        flush_ppa_us_ += us_since(t0);
        esp_lcd_panel_draw_bitmap(panel_, x0, y, x1, y + n, line.data());
    }
    c->has_dirty = false;
}

/** Wait until both DMA buffers are idle (all queued transfers done). */
void Display::flush_wait()
{
    xSemaphoreTake(inflight_, portMAX_DELAY);
    xSemaphoreTake(inflight_, portMAX_DELAY);
    xSemaphoreGive(inflight_);
    xSemaphoreGive(inflight_);
}

// ------------------------------------------------------------------ drawing (display task)

/** Solid block in the framebuffer: PPA fill, CPU loop as the fallback. */
void Display::fill_canvas(int x, int y, int w, int h, uint16_t rgb565)
{
    if (x < 0) w += x, x = 0;
    if (y < 0) h += y, y = 0;
    if (x + w > W) w = W - x;
    if (y + h > H) h = H - y;
    if (w <= 0 || h <= 0) return;
    // the framebuffer is in panel byte order: the PPA writes the 16-bit word as given
    if (ppa_.fill(canvas_buf_.data(), canvas_buf_.capacity(), W, H, x, y, w, h, rgb565_swap(rgb565)) == ESP_OK)
    {
        canvas_dirty(&canvas_, x, y, x + w - 1, y + h - 1);
        return;
    }
    canvas_fill_rect(&canvas_, x, y, w, h, rgb565);
}

void Display::clear_bg()
{
    fill_canvas(0, 0, W, H, face_bg_rgb565());
}

/** Wrapped, centred text over a bg-filled panel: PPA fill + glyph overlay blend; the CPU drawer as the fallback. */
void Display::draw_text_block(const char *text, int n, int scale, uint16_t fg, uint16_t bg)
{
    if (ppa_.fill_ok() && ppa_.blend_ok() && ppa_.srm_ok() && overlay_buf_ && scratch_buf_)
    {
        text_layout_t l;
        canvas_text_layout(W, H, text, n, scale, &l);
        int x0, y0, x1, y1;
        text_layout_bounds(&l, &x0, &y0, &x1, &y1);
        fill_canvas(0, 0, W, H, bg);
        if (x1 <= x0 || y1 <= y0) return; // no glyphs: just the background
        const int ow = x1 - x0, oh = y1 - y0;
        overlay_text_argb(static_cast<uint32_t *>(overlay_buf_.data()), ow, oh, x0, y0, text, &l, argb_opaque(fg));
        overlay_buf_.cpu_wrote(0, (size_t)ow * oh * 4);
        // blend into a scratch picture (native byte order), then byte-swap it into the framebuffer
        if (ppa_.blend(canvas_buf_.data(), W, H, x0, y0, overlay_buf_.data(), ow, oh, scratch_buf_.data(),
                       scratch_buf_.capacity(), true) == ESP_OK)
        {
            scratch_buf_.dma_wrote(0, (size_t)ow * oh * 2);
            if (ppa_.copy(scratch_buf_.data(), ow, oh, 0, 0, ow, oh, canvas_buf_.data(), canvas_buf_.capacity(), true,
                          W, H, x0, y0) == ESP_OK)
            {
                canvas_dirty(&canvas_, x0, y0, x1 - 1, y1 - 1);
                return;
            }
        }
        // fall through: redo the whole block on the CPU
    }
    canvas_text_block(&canvas_, text, n, scale, fg, bg);
}

/** Scale a decoded image into a 240x240 panel-order picture: PPA when it fits well, else the CPU scaler. */
void Display::fit_to(const DecodedImage &dec, img_fit_t mode, uint16_t *dst, size_t dst_bytes, int dst_w, int dst_h)
{
    ppa_fit_t plan;
    if (ppa_.srm_ok() && ppa_fit_plan(dec.width, dec.height, dst_w, dst_h, mode, &plan) &&
        (mode == IMG_COVER || plan.fill_permille >= FIT_MIN_PERMILLE))
    {
        bool ok = true;
        if (mode == IMG_FIT && (plan.dst_w < dst_w || plan.dst_h < dst_h))
        { // bars: clear the whole picture first
            ok = ppa_.fill(dst, dst_bytes, dst_w, dst_h, 0, 0, dst_w, dst_h, rgb565_swap(face_bg_rgb565())) == ESP_OK;
            if (!ok)
            {
                const uint16_t bg = rgb565_swap(face_bg_rgb565());
                for (int i = 0; i < dst_w * dst_h; i++)
                    dst[i] = bg;
                ok = true;
            }
        }
        if (ok && ppa_.scale(dec.px, dec.stride, dec.rows, plan, dst, dst_bytes, dst_w, dst_h, true) == ESP_OK) return;
    }
    img_scale_to_panel(dec.px, dec.width, dec.height, dec.stride, dst, dst_w, dst_h, mode, face_bg_rgb565());
}

void Display::draw_image_screen()
{
    clear_bg();
    if (!img_valid_) return;
    if (ppa_.copy(img_buf_.data(), FACE_PX, FACE_PX, 0, 0, FACE_PX, FACE_PX, canvas_buf_.data(), canvas_buf_.capacity(),
                  false, W, H, OX, OY) == ESP_OK)
    {
        canvas_dirty(&canvas_, OX, OY, OX + FACE_PX - 1, OY + FACE_PX - 1);
        return;
    }
    canvas_blit_be(&canvas_, OX, OY, FACE_PX, FACE_PX, img_buf_.px(), FACE_PX);
}

void Display::set_mode_task(DisplayMode m)
{
    mode_ = m;
    mode_dirty_ = true;
    pub_mode_ = static_cast<uint8_t>(m);
}

void Display::to_face()
{
    if (mode_ != DisplayMode::FACE) set_mode_task(DisplayMode::FACE);
}

// ------------------------------------------------------------------ the display task

void Display::task_entry(void *arg)
{
    static_cast<Display *>(arg)->run();
}

void Display::frame()
{
    bool force = mode_dirty_;
    mode_dirty_ = false;
    if (mode_ == DisplayMode::TEXT && text_until_ms_ && (int64_t)now_ms32() >= text_until_ms_)
    {
        set_mode_task(DisplayMode::FACE);
        force = true;
        mode_dirty_ = false;
    }
    switch (mode_)
    {
    case DisplayMode::FACE:
    {
        if (force) clear_bg();
        uint32_t sid = 0, pos = 0;
        const bool streaming = stream_fn_ && stream_fn_(stream_ctx_, &sid, &pos);
        face_rect_t r;
        if (face_.step(now_ms32(), streaming, sid, pos, force, canvas_.px + OY * W + OX, W, &r))
        {
            canvas_dirty(&canvas_, OX + r.x0, OY + r.y0, OX + r.x1 - 1, OY + r.y1 - 1);
        }
        break;
    }
    case DisplayMode::IMAGE:
        if (force) draw_image_screen();
        break;
    case DisplayMode::TEXT:
        if (force) draw_text_block(text_, text_n_, text_size_, text_fg_, text_bg_);
        break;
    case DisplayMode::STATUS:
        if (force) draw_text_block(status_, (int)strlen(status_), 2, 0xFFFF, 0x0000);
        break;
    case DisplayMode::CAMERA:
        if (force) clear_bg(); // frames arrive from the camera task
        break;
    case DisplayMode::COCKPIT:
        if (!renderer_fn_)
        {
            set_mode_task(DisplayMode::FACE);
            break;
        }
        if (force) clear_bg();
        {
            canvas_t sub = {canvas_.px + OY * W + OX, W, FACE_PX, false, 0, 0, 0, 0}; // stride W, 240 x 240 scene
            renderer_fn_(&sub, now_ms32(), renderer_ctx_);
            canvas_dirty(&canvas_, OX, OY, OX + FACE_PX - 1, OY + FACE_PX - 1);
        }
        break;
    }
    flush();
    pub_emotion_ = face_.emotion();
}

void Display::run()
{
    const TickType_t period = pdMS_TO_TICKS(1000 / CONFIG_ZANG_LCD_FPS);
    TickType_t next = xTaskGetTickCount() + period;
    for (;;)
    {
        const int32_t remaining = (int32_t)(next - xTaskGetTickCount());
        Queue::Item it;
        if (remaining > 0 && commands_.poll(it, (TickType_t)remaining))
        {
            commands_.reply(it, handle(it.cmd));
            continue;
        }
        const TickType_t now = xTaskGetTickCount();
        next += period;
        if ((int32_t)(next - now) <= 0) next = now + period; // fell behind: do not burst
        frame();
    }
}

esp_err_t Display::handle(const Message &m)
{
    switch (m.type)
    {
    case Msg::FACE_SET:
        face_.set(now_ms32(), m.face_set.emotion, m.face_set.intensity, m.face_set.blend_ms, m.face_set.gaze_x,
                  m.face_set.gaze_y, m.face_set.flags);
        to_face();
        break;
    case Msg::FACE_PARAMS:
        face_.params(now_ms32(), m.params.blend_ms, m.params.n, m.params.ids, m.params.values);
        to_face();
        break;
    case Msg::FACE_TRACK:
        face_.track_add(m.track.stream_id, m.track.keys, m.track.n);
        break;
    case Msg::SET_MODE:
        set_mode_task(static_cast<DisplayMode>(m.set_mode.mode));
        break;
    case Msg::SHOW_TEXT:
        memcpy(text_, m.text.text, (size_t)m.text.n);
        text_[m.text.n] = 0;
        text_n_ = m.text.n;
        text_size_ = m.text.size;
        text_fg_ = m.text.fg;
        text_bg_ = m.text.bg;
        text_until_ms_ = m.text.duration_ms ? (int64_t)now_ms32() + m.text.duration_ms : 0;
        set_mode_task(DisplayMode::TEXT);
        break;
    case Msg::SET_STATUS:
        strlcpy(status_, m.status.text, sizeof(status_));
        if (mode_ == DisplayMode::STATUS) mode_dirty_ = true;
        break;
    case Msg::SET_STREAM_SOURCE:
        stream_fn_ = m.stream.fn;
        stream_ctx_ = m.stream.ctx;
        break;
    case Msg::SET_RENDERER:
        renderer_fn_ = m.renderer.fn;
        renderer_ctx_ = m.renderer.ctx;
        pub_has_renderer_ = renderer_fn_ != nullptr;
        if (!renderer_fn_ && mode_ == DisplayMode::COCKPIT) set_mode_task(DisplayMode::FACE);
        break;
    case Msg::IMAGE:
        fit_to(*m.image.dec, IMG_FIT, img_buf_.px(), img_buf_.capacity(), FACE_PX, FACE_PX);
        img_id_ = m.image.image_id;
        img_valid_ = true;
        pub_img_id_ = img_id_;
        pub_img_valid_ = true;
        set_mode_task(DisplayMode::IMAGE);
        break;
    case Msg::RGB565:
    {
        // the caller's pixels are native byte order; the cache is in panel order
        if (ppa_.copy(m.rgb565.px, FACE_PX, FACE_PX, 0, 0, FACE_PX, FACE_PX, img_buf_.data(), img_buf_.capacity(),
                      true) != ESP_OK)
        {
            for (int i = 0; i < FACE_PX * FACE_PX; i++)
                img_buf_.px()[i] = rgb565_swap(m.rgb565.px[i]);
        }
        img_id_ = m.rgb565.image_id;
        img_valid_ = true;
        pub_img_id_ = img_id_;
        pub_img_valid_ = true;
        set_mode_task(DisplayMode::IMAGE);
        break;
    }
    case Msg::CAMERA:
    {
        if (mode_ != DisplayMode::CAMERA) return ESP_ERR_INVALID_STATE;
        const DecodedImage &dec = *m.camera.dec;
        ppa_fit_t plan;
        if (ppa_.srm_ok() && ppa_fit_plan(dec.width, dec.height, FACE_PX, FACE_PX, IMG_COVER, &plan))
        {
            plan.dst_x += OX; // straight into the framebuffer: crop + scale + byte swap in one PPA pass
            plan.dst_y += OY;
            if (ppa_.scale(dec.px, dec.stride, dec.rows, plan, canvas_buf_.data(), canvas_buf_.capacity(), W, H,
                           true) == ESP_OK)
            {
                canvas_dirty(&canvas_, OX, OY, OX + FACE_PX - 1, OY + FACE_PX - 1);
                break;
            }
        }
        img_scale_to_panel(dec.px, dec.width, dec.height, dec.stride, cam_buf_.px(), FACE_PX, FACE_PX, IMG_COVER,
                           face_bg_rgb565());
        canvas_blit_be(&canvas_, OX, OY, FACE_PX, FACE_PX, cam_buf_.px(), FACE_PX);
        break;
    }
    case Msg::BLIT:
    {
        const auto &b = m.blit;
        for (int yy = 0; yy < b.h; yy++)
        {
            int py = b.y + yy;
            if (py < 0 || py >= H) continue;
            for (int xx = 0; xx < b.w; xx++)
            {
                int pxx = b.x + xx;
                if (pxx < 0 || pxx >= W) continue;
                canvas_.px[py * W + pxx] = rgb565_swap(b.px[yy * b.w + xx]);
            }
        }
        canvas_dirty(&canvas_, b.x, b.y, b.x + b.w - 1, b.y + b.h - 1);
        break;
    }
    case Msg::SELF_TEST:
        return self_test_run();
    }
    pub_emotion_ = face_.emotion();
    return ESP_OK;
}

// ------------------------------------------------------------------ backlight / panel / init

esp_err_t Display::backlight_init()
{
    ledc_timer_config_t t = {};
    t.speed_mode = LEDC_LOW_SPEED_MODE;
    t.duty_resolution = LEDC_TIMER_10_BIT;
    t.timer_num = BL_TIMER;
    t.freq_hz = 20000;
    t.clk_cfg = LEDC_AUTO_CLK;
    ESP_RETURN_ON_ERROR(ledc_timer_config(&t), TAG, "ledc timer");
    ledc_channel_config_t ch = {};
    ch.gpio_num = BOARD_PIN_LCD_BL;
    ch.speed_mode = LEDC_LOW_SPEED_MODE;
    ch.channel = BL_CHAN;
    ch.timer_sel = BL_TIMER;
    ch.duty = 0;
#if !CONFIG_ZANG_LCD_BL_ACTIVE_HIGH
    ch.flags.output_invert = 1; // v0.0.1: P-MOSFET gate, LOW = on
#endif
    return ledc_channel_config(&ch);
}

esp_err_t Display::set_backlight(uint8_t percent)
{
    if (BOARD_PIN_LCD_BL < 0) return ESP_ERR_NOT_SUPPORTED;
    if (percent > 100) percent = 100;
    ESP_RETURN_ON_ERROR(ledc_set_duty(LEDC_LOW_SPEED_MODE, BL_CHAN, 1023u * percent / 100u), TAG, "duty");
    esp_err_t err = ledc_update_duty(LEDC_LOW_SPEED_MODE, BL_CHAN);
    if (err == ESP_OK) backlight_ = percent;
    return err;
}

esp_err_t Display::panel_init()
{
    spi_bus_config_t bus = {};
    bus.sclk_io_num = BOARD_PIN_LCD_SCLK;
    bus.mosi_io_num = BOARD_PIN_LCD_MOSI;
    bus.miso_io_num = -1;
    bus.quadwp_io_num = -1;
    bus.quadhd_io_num = -1;
    bus.max_transfer_sz = W * LINES * 2;
    ESP_RETURN_ON_ERROR(spi_bus_initialize(LCD_HOST, &bus, SPI_DMA_CH_AUTO), TAG, "spi bus");
    esp_lcd_panel_io_spi_config_t io_cfg = {};
    io_cfg.dc_gpio_num = BOARD_PIN_LCD_DC;
    io_cfg.cs_gpio_num = BOARD_PIN_LCD_CS;
    io_cfg.pclk_hz = CONFIG_ZANG_LCD_PCLK_MHZ * 1000 * 1000;
    io_cfg.lcd_cmd_bits = 8;
    io_cfg.lcd_param_bits = 8;
    io_cfg.spi_mode = CONFIG_ZANG_LCD_SPI_MODE;
    io_cfg.trans_queue_depth = 4;
    io_cfg.on_color_trans_done = on_trans_done;
    io_cfg.user_ctx = this;
    ESP_RETURN_ON_ERROR(esp_lcd_new_panel_io_spi((esp_lcd_spi_bus_handle_t)LCD_HOST, &io_cfg, &io_), TAG, "io");
    esp_lcd_panel_dev_config_t pcfg = {};
    pcfg.reset_gpio_num = BOARD_PIN_LCD_RST; // -1: driver sends SWRESET (v0.0.1 has no reset line)
#if CONFIG_ZANG_LCD_BGR
    pcfg.rgb_ele_order = LCD_RGB_ELEMENT_ORDER_BGR;
#else
    pcfg.rgb_ele_order = LCD_RGB_ELEMENT_ORDER_RGB;
#endif
    pcfg.bits_per_pixel = 16;
#if CONFIG_ZANG_LCD_ILI9341
    ESP_RETURN_ON_ERROR(esp_lcd_new_panel_ili9341(io_, &pcfg, &panel_), TAG, "ili9341");
#elif CONFIG_ZANG_LCD_GC9A01
    ESP_RETURN_ON_ERROR(esp_lcd_new_panel_gc9a01(io_, &pcfg, &panel_), TAG, "gc9a01");
#else
    ESP_RETURN_ON_ERROR(esp_lcd_new_panel_st7789(io_, &pcfg, &panel_), TAG, "st7789");
#endif
    ESP_RETURN_ON_ERROR(esp_lcd_panel_reset(panel_), TAG, "reset");
    ESP_RETURN_ON_ERROR(esp_lcd_panel_init(panel_), TAG, "init");
#if CONFIG_ZANG_LCD_INVERT_COLOR
    esp_lcd_panel_invert_color(panel_, true);
#else
    esp_lcd_panel_invert_color(panel_, false);
#endif
    // Picture rotation through the controller's MADCTL: swap = transpose; transpose + mirror_y = 90 degrees
    // anticlockwise, transpose + mirror_x = 90 clockwise, mirror both = 180. The framebuffer, the face renderer and the
    // dirty rectangles stay in the unrotated frame (the panel is square for 90 / 270).
    bool swap = false, mx = false, my = false;
#if CONFIG_ZANG_LCD_ROT_90
    swap = true, my = true;
#elif CONFIG_ZANG_LCD_ROT_180
    mx = true, my = true;
#elif CONFIG_ZANG_LCD_ROT_270
    swap = true, mx = true;
#endif
#if CONFIG_ZANG_LCD_MIRROR_H
    mx = !mx; // the column order runs horizontally on the screen in every rotation: a left-right flip
#endif
    esp_lcd_panel_swap_xy(panel_, swap);
    esp_lcd_panel_mirror(panel_, mx, my);
    esp_lcd_panel_set_gap(panel_, CONFIG_ZANG_LCD_X_GAP, CONFIG_ZANG_LCD_Y_GAP);
    esp_lcd_panel_disp_on_off(panel_, true);
    return ESP_OK;
}

esp_err_t Display::init()
{
    if (!BOARD_PINS_ASSIGNED(BOARD_PIN_LCD_MOSI, BOARD_PIN_LCD_SCLK, BOARD_PIN_LCD_DC))
    {
        ESP_LOGW(TAG, "LCD pins unassigned: display disabled");
        return ESP_ERR_NOT_SUPPORTED;
    }
    // Buffers: frames in PSRAM, line buffers in DMA-capable internal RAM, all cache-line aligned.
    ESP_RETURN_ON_ERROR(canvas_buf_.alloc((size_t)W * H * 2, MALLOC_CAP_SPIRAM), TAG, "framebuffer");
    ESP_RETURN_ON_ERROR(img_buf_.alloc((size_t)FACE_PX * FACE_PX * 2, MALLOC_CAP_SPIRAM), TAG, "image cache");
    ESP_RETURN_ON_ERROR(cam_buf_.alloc((size_t)FACE_PX * FACE_PX * 2, MALLOC_CAP_SPIRAM), TAG, "camera buffer");
    for (auto &l : line_)
    {
        ESP_RETURN_ON_ERROR(l.alloc((size_t)W * LINES * 2, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL), TAG, "line buffer");
    }
    canvas_.px = canvas_buf_.px();
    canvas_.w = W;
    canvas_.h = H;
    inflight_ = xSemaphoreCreateCountingStatic(2, 2, &inflight_buf_);
    ESP_RETURN_ON_FALSE(inflight_, ESP_ERR_NO_MEM, TAG, "semaphore");
    ESP_RETURN_ON_ERROR(commands_.init(), TAG, "command queue");

    // Accelerators: each failure is logged once and that block falls back to the CPU.
    ppa_.init();
    if (ppa_.blend_ok())
    {
        if (overlay_buf_.alloc((size_t)FACE_PX * FACE_PX * 4, MALLOC_CAP_SPIRAM) != ESP_OK ||
            scratch_buf_.alloc((size_t)FACE_PX * FACE_PX * 2, MALLOC_CAP_SPIRAM) != ESP_OK)
        {
            ESP_LOGW(TAG, "no PSRAM for the text overlay: CPU text");
            overlay_buf_.release();
            scratch_buf_.release();
        }
    }
    jpeg_.init(); // no decoder: images and the camera preview report an error, the rest works

    ESP_RETURN_ON_ERROR(panel_init(), TAG, "panel");
    clear_bg();
    flush();
    if (BOARD_PIN_LCD_BL >= 0 && backlight_init() == ESP_OK) set_backlight(80);

    face_.init(now_ms32(), esp_random());
    mode_ = DisplayMode::FACE;
    mode_dirty_ = true;
    ESP_RETURN_ON_ERROR(task_.start(task_entry, this), TAG, "task");
    ready_ = true;
    ESP_LOGI(TAG, "%dx%d %s @ %d MHz, %d-line DMA buffers x2, face %d emotions", W, H, PANEL_NAME,
             CONFIG_ZANG_LCD_PCLK_MHZ, LINES, FACE_N_EMOTIONS);
    return ESP_OK;
}

void Display::log_stack_marks() const
{
    if (ready_)
        ESP_LOGI(TAG, "stack free min: %s %u B of %u", task_.name(), (unsigned)task_.stack_free_min(),
                 (unsigned)task_.stack_size());
}

// ------------------------------------------------------------------ API (any task)

void Display::set_stream_source(StreamSource fn, void *ctx)
{
    if (!ready_) return;
    Message m = {};
    m.type = Msg::SET_STREAM_SOURCE;
    m.stream.fn = fn;
    m.stream.ctx = ctx;
    post(m);
}

esp_err_t Display::set_renderer(Renderer fn, void *ctx)
{
    ESP_RETURN_ON_FALSE(ready_, ESP_ERR_INVALID_STATE, TAG, "display not running");
    Message m = {};
    m.type = Msg::SET_RENDERER;
    m.renderer.fn = fn;
    m.renderer.ctx = ctx;
    return commands_.call(m); // synchronous: set_mode(COCKPIT) right after sees the renderer
}

esp_err_t Display::face_set(uint8_t emotion, uint8_t intensity, uint16_t blend_ms, int8_t gaze_x, int8_t gaze_y,
                            uint8_t flags)
{
    ESP_RETURN_ON_FALSE(ready_, ESP_ERR_INVALID_STATE, TAG, "not initialised");
    Message m = {};
    m.type = Msg::FACE_SET;
    m.face_set = {emotion, intensity, blend_ms, gaze_x, gaze_y, flags};
    return post(m);
}

esp_err_t Display::face_params(uint16_t blend_ms, int n, const uint8_t *ids, const float *values)
{
    ESP_RETURN_ON_FALSE(ready_ && ids && values && n >= 0, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    if (n > MAX_PARAMS) n = MAX_PARAMS;
    Message m = {};
    m.type = Msg::FACE_PARAMS;
    m.params.blend_ms = blend_ms;
    m.params.n = (uint8_t)n;
    memcpy(m.params.ids, ids, (size_t)n);
    memcpy(m.params.values, values, (size_t)n * sizeof(float));
    return post(m);
}

/** The face engine appends keys when the stream id matches the stored one, so a long list goes in chunks. */
esp_err_t Display::face_track(uint32_t stream_id, const face_key_t *keys, int n)
{
    ESP_RETURN_ON_FALSE(ready_ && keys && n >= 0, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    for (int off = 0; off < n; off += TRACK_CHUNK)
    {
        Message m = {};
        m.type = Msg::FACE_TRACK;
        m.track.stream_id = stream_id;
        m.track.n = (uint8_t)(n - off < TRACK_CHUNK ? n - off : TRACK_CHUNK);
        memcpy(m.track.keys, &keys[off], m.track.n * sizeof(face_key_t));
        ESP_RETURN_ON_ERROR(post(m), TAG, "queue full");
    }
    return ESP_OK;
}

esp_err_t Display::set_face(DisplayFace face)
{
    ESP_RETURN_ON_FALSE(face < DisplayFace::COUNT, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    static const uint8_t emo[static_cast<int>(DisplayFace::COUNT)] = {
        FACE_EMO_NEUTRAL, FACE_EMO_HAPPY,     FACE_EMO_SAD,      FACE_EMO_SURPRISED,
        FACE_EMO_SLEEPY,  FACE_EMO_LISTENING, FACE_EMO_THINKING, FACE_EMO_DIZZY,
    };
    esp_err_t err = face_set(emo[static_cast<int>(face)], 255, 250, 0, 0, 0);
    if (err == ESP_OK && face == DisplayFace::FAULT)
    { // X eyes in red
        static const uint8_t ids[2] = {FP_HUE, FP_SAT};
        static const float vals[2] = {4.0f, 0.9f};
        err = face_params(250, 2, ids, vals);
    }
    return err;
}

esp_err_t Display::show_text(uint8_t size, uint16_t fg, uint16_t bg, uint16_t duration_ms, const char *text, int n)
{
    ESP_RETURN_ON_FALSE(ready_ && text && n >= 0, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    if (size < 1) size = 1;
    if (size > 4) size = 4;
    if (n > TEXT_MAX - 1) n = TEXT_MAX - 1;
    Message m = {};
    m.type = Msg::SHOW_TEXT;
    m.text.size = size;
    m.text.fg = fg;
    m.text.bg = bg;
    m.text.duration_ms = duration_ms;
    m.text.n = (uint16_t)n;
    memcpy(m.text.text, text, (size_t)n);
    return post(m);
}

esp_err_t Display::set_status(const char *text)
{
    ESP_RETURN_ON_FALSE(ready_, ESP_ERR_INVALID_STATE, TAG, "not initialised");
    Message m = {};
    m.type = Msg::SET_STATUS;
    strlcpy(m.status.text, text ? text : "", sizeof(m.status.text));
    return post(m);
}

/** Decode (hardware) under the decoder lock and hand the result to the display task, which scales it. */
esp_err_t Display::show_decoded(uint16_t image_id, const uint8_t *jpg, size_t len)
{
    jpeg_.lock();
    DecodedImage dec;
    esp_err_t err = jpeg_.decode(jpg, len, &dec);
    if (err == ESP_OK)
    {
        Message m = {};
        m.type = Msg::IMAGE;
        m.image = {image_id, &dec};
        err = commands_.call(m, pdMS_TO_TICKS(1000)); // returns once the display task is done with dec
    }
    jpeg_.unlock();
    return err;
}

esp_err_t Display::show_jpeg(uint16_t image_id, const uint8_t *jpg, size_t len)
{
    ESP_RETURN_ON_FALSE(ready_ && jpg, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    return show_decoded(image_id, jpg, len);
}

esp_err_t Display::show_rgb565(uint16_t image_id, const uint16_t *px, size_t n_px)
{
    ESP_RETURN_ON_FALSE(ready_ && px && n_px == (size_t)FACE_PX * FACE_PX, ESP_ERR_INVALID_SIZE, TAG,
                        "need 240x240 px");
    Message m = {};
    m.type = Msg::RGB565;
    m.rgb565 = {image_id, px};
    return commands_.call(m, pdMS_TO_TICKS(1000));
}

esp_err_t Display::camera_frame(const uint8_t *jpg, size_t len)
{
    ESP_RETURN_ON_FALSE(ready_ && jpg, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    if (mode() != DisplayMode::CAMERA) return ESP_ERR_INVALID_STATE;
    jpeg_.lock();
    DecodedImage dec;
    esp_err_t err = jpeg_.decode(jpg, len, &dec);
    if (err == ESP_OK)
    {
        Message m = {};
        m.type = Msg::CAMERA;
        m.camera.dec = &dec;
        err = commands_.call(m, pdMS_TO_TICKS(200));
    }
    jpeg_.unlock();
    return err;
}

esp_err_t Display::blit_rgb565(int x, int y, int w, int h, const uint16_t *px)
{
    ESP_RETURN_ON_FALSE(ready_ && px && w > 0 && h > 0, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    Message m = {};
    m.type = Msg::BLIT;
    m.blit = {x, y, w, h, px};
    return commands_.call(m, pdMS_TO_TICKS(1000));
}

esp_err_t Display::load_sd_image(uint16_t id)
{
    char path[48];
    snprintf(path, sizeof(path), "%s/%u.jpg", IMAGE_DIR, (unsigned)id);
    FILE *f = fopen(path, "rb");
    if (!f) return ESP_ERR_NOT_FOUND;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    esp_err_t err = ESP_ERR_INVALID_SIZE;
    if (len > 0 && len < 2 * 1024 * 1024)
    {
        uint8_t *buf = static_cast<uint8_t *>(alloc_image_buffer((size_t)len));
        err = ESP_ERR_NO_MEM;
        if (buf)
        {
            err = fread(buf, 1, (size_t)len, f) == (size_t)len ? ESP_OK : ESP_FAIL;
            if (err == ESP_OK) err = show_decoded(id, buf, (size_t)len);
            free_image_buffer(buf);
        }
    }
    fclose(f);
    return err;
}

esp_err_t Display::set_mode(DisplayMode mode, uint16_t image_id)
{
    ESP_RETURN_ON_FALSE(ready_ && mode <= DisplayMode::COCKPIT, ESP_ERR_INVALID_ARG, TAG, "bad mode");
    ESP_RETURN_ON_FALSE(mode != DisplayMode::COCKPIT || pub_has_renderer_, ESP_ERR_NOT_SUPPORTED, TAG,
                        "no cockpit renderer in this build");
    if (mode == DisplayMode::IMAGE && !(pub_img_valid_ && pub_img_id_ == image_id))
    {
        return load_sd_image(image_id); // decodes the stored file, then switches to the image mode
    }
    Message m = {};
    m.type = Msg::SET_MODE;
    m.set_mode = {static_cast<uint8_t>(mode), image_id};
    return post(m);
}

esp_err_t Display::store_jpeg(uint16_t image_id, const uint8_t *jpg, size_t len)
{
    ESP_RETURN_ON_FALSE(jpg && len, ESP_ERR_INVALID_ARG, TAG, "null");
    if (mkdir(IMAGE_DIR, 0775) != 0 && errno != EEXIST)
    {
        ESP_LOGW(TAG, "mkdir %s failed (errno %d): SD card mounted?", IMAGE_DIR, errno);
        return ESP_ERR_NOT_FOUND;
    }
    char path[48];
    snprintf(path, sizeof(path), "%s/%u.jpg", IMAGE_DIR, (unsigned)image_id);
    FILE *f = fopen(path, "wb");
    if (!f) return ESP_FAIL;
    size_t w = fwrite(jpg, 1, len, f);
    int cl = fclose(f);
    return (w == len && cl == 0) ? ESP_OK : ESP_FAIL;
}

// ------------------------------------------------------------------ self test

esp_err_t Display::self_test(DisplayTimings *out)
{
    ESP_RETURN_ON_FALSE(ready_, ESP_ERR_INVALID_STATE, TAG, "not initialised");
    Message m = {};
    m.type = Msg::SELF_TEST;
    esp_err_t err = commands_.call(m, pdMS_TO_TICKS(30000));
    if (out) *out = timings_;
    return err;
}

/** Runs on the display task. Each stage logs per-frame times; PPA, JPEG and SPI are reported separately. */
esp_err_t Display::self_test_run()
{
    DisplayTimings r = {};
    r.ppa_fill = ppa_.fill_ok();
    r.ppa_srm = ppa_.srm_ok();
    r.ppa_blend = ppa_.blend_ok();

    // 1. full-screen frames: fill + copy through the line buffers + SPI
    const int n_full = 20;
    static const uint16_t colors[3] = {0xF800, 0x07E0, 0x001F};
    uint32_t fill_us = 0;
    flush_ppa_us_ = 0;
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < n_full; i++)
    {
        const int64_t a = esp_timer_get_time();
        fill_canvas(0, 0, W, H, colors[i % 3]);
        fill_us += us_since(a);
        flush();
    }
    flush_wait();
    const uint32_t full_us = us_since(t0);
    r.full_fps = n_full * 1e6f / (float)full_us;
    r.fill_ppa_ms = fill_us / 1000.0f / n_full;
    r.copy_ppa_ms = flush_ppa_us_ / 1000.0f / n_full;
    r.spi_ms = (full_us > flush_ppa_us_ ? full_us - flush_ppa_us_ : 0) / 1000.0f / n_full;
    {
        const int64_t a = esp_timer_get_time(); // the CPU loop for comparison (not sent)
        for (int i = 0; i < 5; i++)
            canvas_fill_rect(&canvas_, 0, 0, W, H, colors[i % 3]);
        r.fill_cpu_ms = us_since(a) / 1000.0f / 5;
        canvas_.has_dirty = false;
    }
    clear_bg();
    flush();
    flush_wait();

    // 2. face frames: render the union of the old and new bounding box and send it, as the animator does
    const int n_part = 60;
    face_frame_t f;
    memset(&f, 0, sizeof(f));
    memcpy(f.p, face_emotions[FACE_EMO_HAPPY].p, sizeof(f.p));
    face_rect_t prev = {0, 0, 0, 0};
    uint32_t render_us = 0;
    flush_ppa_us_ = 0;
    t0 = esp_timer_get_time();
    for (int i = 0; i < n_part; i++)
    {
        f.blink = (i % 10) < 2 ? 0.05f : 1.0f;
        const int64_t a = esp_timer_get_time();
        face_rect_t nb = face_sdf_bbox(&f);
        face_rect_t u = face_rect_union(prev, nb);
        if (!face_rect_empty(u))
        {
            face_sdf_render_rgb565be(&f, u, canvas_.px + OY * W + OX, W);
            canvas_dirty(&canvas_, OX + u.x0, OY + u.y0, OX + u.x1 - 1, OY + u.y1 - 1);
        }
        render_us += us_since(a);
        prev = nb;
        flush();
    }
    flush_wait();
    r.partial_fps = n_part * 1e6f / (float)us_since(t0);
    r.face_render_ms = render_us / 1000.0f / n_part;

    // 3. image path: hardware JPEG decode, then crop + scale to 240x240 with the PPA and with the CPU
#if CONFIG_ZANG_LCD_SELF_TEST
    if (jpeg_.ready())
    {
        constexpr int N = 10;
        uint32_t dec_us = 0, srm_us = 0, cpu_us = 0;
        jpeg_.lock();
        DecodedImage dec = {};
        for (int i = 0; i < N; i++)
        {
            const int64_t a = esp_timer_get_time();
            if (jpeg_.decode(SELFTEST_JPEG, sizeof(SELFTEST_JPEG), &dec) != ESP_OK) break;
            dec_us += us_since(a);
        }
        if (dec.px)
        {
            ppa_fit_t plan;
            if (ppa_.srm_ok() && ppa_fit_plan(dec.width, dec.height, FACE_PX, FACE_PX, IMG_COVER, &plan))
            {
                for (int i = 0; i < N; i++)
                {
                    const int64_t a = esp_timer_get_time();
                    if (ppa_.scale(dec.px, dec.stride, dec.rows, plan, cam_buf_.data(), cam_buf_.capacity(), FACE_PX,
                                   FACE_PX, true) != ESP_OK)
                        break;
                    srm_us += us_since(a);
                }
            }
            for (int i = 0; i < N; i++)
            {
                const int64_t a = esp_timer_get_time();
                img_scale_to_panel(dec.px, dec.width, dec.height, dec.stride, cam_buf_.px(), FACE_PX, FACE_PX,
                                   IMG_COVER, face_bg_rgb565());
                cpu_us += us_since(a);
            }
        }
        jpeg_.unlock();
        r.jpeg_ms = dec_us / 1000.0f / N;
        r.srm_ppa_ms = srm_us / 1000.0f / N;
        r.srm_cpu_ms = cpu_us / 1000.0f / N;
    }
#endif
    mode_dirty_ = true;
    timings_ = r;
    ESP_LOGI(TAG, "self-test: full frame %.1f fps, face frame %.1f fps (target %d)", r.full_fps, r.partial_fps,
             CONFIG_ZANG_LCD_FPS);
    ESP_LOGI(TAG,
             "  per full frame: fill %.2f ms (CPU %.2f), PPA copy %.2f ms, SPI %.2f ms | face render (CPU) %.2f ms",
             r.fill_ppa_ms, r.fill_cpu_ms, r.copy_ppa_ms, r.spi_ms, r.face_render_ms);
    ESP_LOGI(TAG, "  camera-size JPEG: HW decode %.2f ms, PPA crop+scale %.2f ms (CPU nearest-neighbour %.2f ms)",
             r.jpeg_ms, r.srm_ppa_ms, r.srm_cpu_ms);
    ESP_LOGI(TAG, "  PPA blocks in use: fill %s, SRM %s, blend %s", r.ppa_fill ? "yes" : "NO (CPU)",
             r.ppa_srm ? "yes" : "NO (CPU)", r.ppa_blend ? "yes" : "NO (CPU)");
    return ESP_OK;
}
