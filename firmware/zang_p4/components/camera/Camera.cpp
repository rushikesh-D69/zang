/*
 * Camera.cpp - OV2640 (esp_cam_sensor) on the ESP32-P4 DVP controller, double-buffered frame delivery.
 * Cache coherence: the DVP driver invalidates (M2C) each finished frame before it is reported, and the JPEG encoder
 * driver writes back (C2M) its input; the frame buffers come from esp_cam_ctlr_alloc_buffer (cache-line aligned).
 */
#include "Camera.hpp"

#include "esp_check.h"
#include "esp_log.h"
#include "sdkconfig.h"

static const char *TAG = "camera";

#if !CONFIG_ZANG_CAMERA_ENABLE

esp_err_t Camera::init()
{
    ESP_LOGI(TAG, "camera disabled in Kconfig");
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::configure(CameraSize, uint8_t)
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::start(FrameCallback, void *)
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::stop()
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::get_stats(CameraStats *) const
{
    return ESP_ERR_NOT_SUPPORTED;
}
void Camera::log_stack_marks() const {}
bool Camera::on_get_new_trans(esp_cam_ctlr_handle_t, esp_cam_ctlr_trans_t *, void *)
{
    return false;
}
bool Camera::on_trans_finished(esp_cam_ctlr_handle_t, esp_cam_ctlr_trans_t *, void *)
{
    return false;
}
void Camera::task_entry(void *) {}
void Camera::run() {}
esp_err_t Camera::execute(const Command &)
{
    return ESP_ERR_NOT_SUPPORTED;
}
void Camera::process_frame(const esp_cam_ctlr_trans_t &) {}
void Camera::release_buffer(const uint8_t *) {}
esp_err_t Camera::detect_sensor()
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::set_quality()
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::configure_sensor()
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::sensor_stream(bool)
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::ctlr_up()
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::ctlr_start()
{
    return ESP_ERR_NOT_SUPPORTED;
}
void Camera::ctlr_down() {}
esp_err_t Camera::encoder_init()
{
    return ESP_ERR_NOT_SUPPORTED;
}
esp_err_t Camera::encode(const uint8_t *, size_t, const uint8_t **, size_t *)
{
    return ESP_ERR_NOT_SUPPORTED;
}

#else

#include <cstdlib>
#include <cstring>
#include "board.h"
#include "driver/jpeg_encode.h"
#include "esp_attr.h"
#include "esp_cam_ctlr_dvp.h"
#include "esp_cam_sensor.h"
#include "esp_cam_sensor_detect.h"
#include "esp_heap_caps.h"
extern "C"
{
#include "esp_sccb_i2c.h"
#include "esp_sccb_intf.h"
#include "driver/gpio.h"
#include "driver/i2c_master.h"
}
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace
{
/** Why does nothing answer on SCCB? Reports the idle line levels and every address that ACKs (XCLK is running). */
void scan_sccb(i2c_master_bus_handle_t bus)
{
    const int sda = gpio_get_level(static_cast<gpio_num_t>(BOARD_PIN_I2C_SDA));
    const int scl = gpio_get_level(static_cast<gpio_num_t>(BOARD_PIN_I2C_SCL));
    ESP_LOGW(TAG,
             "SCCB idle levels: SDA(GPIO%d)=%d SCL(GPIO%d)=%d (both must be 1; 0 = line held low: short, or a "
             "camera that is not powered pulls it down)",
             BOARD_PIN_I2C_SDA, sda, BOARD_PIN_I2C_SCL, scl);
    int found = 0;
    for (int a = 0x08; a < 0x78; a++)
    {
        if (i2c_master_probe(bus, a, 20) == ESP_OK)
        {
            ESP_LOGW(TAG,
                     "SCCB: a device answers at 0x%02X (OV2640 = 0x30, OV5640 / GC2145 / OV7670-family = 0x3C / 0x21)",
                     a);
            found++;
            i2c_device_config_t dc = {};
            dc.dev_addr_length = I2C_ADDR_BIT_LEN_7;
            dc.device_address = a;
            dc.scl_speed_hz = 100000;
            i2c_master_dev_handle_t dev = nullptr;
            if (i2c_master_bus_add_device(bus, &dc, &dev) == ESP_OK)
            {
                // 16-bit register addresses (OV5640: 0x300A/0x300B = 56 40; OV2640 / OV3660 differ) then 8-bit ones
                // (OV7670 0x0A/0x0B = 76 73; GC2145 0xF0/0xF1 = 21 45; GC0308 0x00 = 9B; OV2640 0x0A/0x0B = 26 42).
                const uint8_t r16[2][2] = {{0x30, 0x0A}, {0x30, 0x0B}};
                uint8_t v[2] = {0, 0};
                for (int i = 0; i < 2; i++) i2c_master_transmit_receive(dev, r16[i], 2, &v[i], 1, 50);
                ESP_LOGW(TAG, "SCCB 0x%02X: 16-bit regs 0x300A/0x300B = %02X %02X", a, v[0], v[1]);
                const uint8_t r8[5] = {0x0A, 0x0B, 0xF0, 0xF1, 0x00};
                uint8_t w[5] = {0};
                for (int i = 0; i < 5; i++) i2c_master_transmit_receive(dev, &r8[i], 1, &w[i], 1, 50);
                ESP_LOGW(TAG, "SCCB 0x%02X: 8-bit regs 0A/0B = %02X %02X, F0/F1 = %02X %02X, 00 = %02X", a, w[0], w[1],
                         w[2], w[3], w[4]);
                i2c_master_bus_rm_device(dev);
            }
        }
    }
    if (!found)
    {
        ESP_LOGW(TAG,
                 "SCCB: nothing answers at 0x08..0x77. Camera unpowered, PWDN pin high, FPC not seated / wrong way "
                 "round, or SIO_C / SIO_D not reaching GPIO%d / GPIO%d",
                 BOARD_PIN_I2C_SCL, BOARD_PIN_I2C_SDA);
    }
}

struct SizeInfo
{
    int w, h;
    const char *jpeg_format; // sensor-side JPEG (OV2640)
    const char *jpeg_alt;    // the same on the OV3660 (the module on the Quad Front board answers 0x3C, chip ID 0x3660)
    const char *yuv_format;  // sensor-side YUV422 (UYVY)
};
// The OV2640 compresses to JPEG itself: QVGA 320x240 (50 fps) or VGA 640x480 (25 fps). The DVP controller's frame
// buffer for JPEG is h_res * v_res bytes, a safe upper bound for these sizes at any quality (YUV422: twice that).
const SizeInfo SIZES[static_cast<int>(CameraSize::COUNT)] = {
    {320, 240, "DVP_8bit_20Minput_JPEG_320x240_50fps", "DVP_8bit_20Minput_JPEG_320x240_25fps",
     "DVP_8bit_20Minput_YUV422_UYVY_320x240_25fps"},
    {640, 480, "DVP_8bit_20Minput_JPEG_640x480_25fps", "DVP_8bit_20Minput_JPEG_640x480_25fps",
     "DVP_8bit_20Minput_YUV422_UYVY_640x480_6fps"},
};
} // namespace

#define SZ(c)    SIZES[static_cast<int>(c)]
#define SENSOR() static_cast<esp_cam_sensor_device_t *>(sensor_)

// ------------------------------------------------------------------ ISR callbacks (IRAM)

bool IRAM_ATTR Camera::on_get_new_trans(esp_cam_ctlr_handle_t h, esp_cam_ctlr_trans_t *t, void *arg)
{
    Camera *c = static_cast<Camera *>(arg);
    uint32_t cur = c->busy_.load(std::memory_order_relaxed);
    for (int i = 0; i < N_BUF; i++)
    {
        if (cur & (1u << i)) continue;
        if (c->busy_.compare_exchange_strong(cur, cur | (1u << i)))
        {
            t->buffer = c->buf_[i];
            t->buflen = c->buf_len_;
            return false;
        }
        cur = c->busy_.load(std::memory_order_relaxed);
        i = -1; // somebody changed the mask: rescan
    }
    c->dropped_.fetch_add(1, std::memory_order_relaxed); // the driver falls back to its backup buffer: frame dropped
    return false;
}

bool IRAM_ATTR Camera::on_trans_finished(esp_cam_ctlr_handle_t h, esp_cam_ctlr_trans_t *t, void *arg)
{
    Camera *c = static_cast<Camera *>(arg);
    BaseType_t woken = pdFALSE;
    if (!c->done_.send_from_isr(*t, &woken))
    {
        for (int i = 0; i < N_BUF; i++)
        {
            if (t->buffer == c->buf_[i]) c->busy_.fetch_and(~(1u << i), std::memory_order_relaxed);
        }
        c->dropped_.fetch_add(1, std::memory_order_relaxed);
    }
    return woken == pdTRUE;
}

// ------------------------------------------------------------------ camera task

void Camera::release_buffer(const uint8_t *buf)
{
    for (int i = 0; i < N_BUF; i++)
    {
        if (buf == buf_[i]) busy_.fetch_and(~(1u << i), std::memory_order_relaxed);
    }
}

void Camera::process_frame(const esp_cam_ctlr_trans_t &t)
{
    const int64_t now = esp_timer_get_time();
    if (!frames_.load()) t_first_ = now;
    if (cb_ && running_ && up_ && t.received_size > 4)
    {
        const uint8_t *data = static_cast<const uint8_t *>(t.buffer);
        size_t len = t.received_size;
        bool ok = true;
        if (yuv_) ok = encode(data, len, &data, &len) == ESP_OK;
        if (ok)
        {
            CameraFrame f = {data, len, SZ(size_).w, SZ(size_).h, true, now, seq_};
            cb_(&f, cb_ctx_);
        }
    }
    seq_++;
    frames_.fetch_add(1);
    release_buffer(static_cast<const uint8_t *>(t.buffer));
}

void Camera::task_entry(void *arg)
{
    static_cast<Camera *>(arg)->run();
}

void Camera::run()
{
    esp_cam_ctlr_trans_t t;
    for (;;)
    {
        // A frame wakes the task at once; a command waits for the next frame or at most 20 ms.
        if (done_.receive(t, pdMS_TO_TICKS(20))) process_frame(t);
        RpcQueue<Command, 4>::Item it;
        while (commands_.poll(it, 0))
            commands_.reply(it, execute(it.cmd));
    }
}

esp_err_t Camera::execute(const Command &c)
{
    esp_err_t err = ESP_OK;
    switch (c.op)
    {
    case Op::START:
        cb_ = c.cb;
        cb_ctx_ = c.ctx;
        err = up_ ? ESP_OK : ctlr_up();
        if (err == ESP_OK && !running_) err = ctlr_start();
        if (err == ESP_OK) err = sensor_stream(true);
        running_ = err == ESP_OK;
        break;
    case Op::STOP:
        if (running_ && up_)
        {
            sensor_stream(false);
            err = esp_cam_ctlr_stop(ctlr_);
            // The driver's start() does not restart the CAM peripheral (only enable() does) and the buffer that was in
            // the DMA stays marked busy: disable too, and drop every frame in flight (this task owns them), so the
            // next START captures again instead of leaving a black screen.
            esp_cam_ctlr_disable(ctlr_);
            enabled_ = false;
            done_.reset();
            busy_ = 0;
        }
        running_ = false;
        break;
    case Op::CONFIGURE:
    {
        bool was_running = running_;
        if (c.size != size_)
        { // new resolution: rebuild the controller and re-select the sensor format
            ctlr_down();
            size_ = c.size;
            quality_ = c.quality;
            err = ctlr_up();
            if (err == ESP_OK && was_running) err = ctlr_start();
            if (err == ESP_OK && was_running) err = sensor_stream(true);
            running_ = was_running && err == ESP_OK;
        }
        else if (c.quality != quality_)
        {
            quality_ = c.quality;
            err = up_ ? set_quality() : ESP_OK;
        }
        break;
    }
    }
    return err;
}

// ------------------------------------------------------------------ sensor and controller

esp_err_t Camera::detect_sensor()
{
    i2c_master_bus_handle_t bus;
    ESP_RETURN_ON_ERROR(board_.i2c_bus(&bus), TAG, "I2C bus (SCCB) unavailable");
    esp_cam_sensor_config_t cfg = {};
    cfg.reset_pin = static_cast<gpio_num_t>(BOARD_PIN_CAM_RESET);
    cfg.pwdn_pin = static_cast<gpio_num_t>(BOARD_PIN_CAM_PWDN);
    cfg.xclk_pin = GPIO_NUM_NC; // XCLK comes from the DVP controller
    for (esp_cam_sensor_detect_fn_t *p = &__esp_cam_sensor_detect_fn_array_start;
         p < &__esp_cam_sensor_detect_fn_array_end; ++p)
    {
        if (p->port != ESP_CAM_SENSOR_DVP) continue;
        sccb_i2c_config_t sc = {};
        sc.scl_speed_hz = CONFIG_ZANG_CAMERA_SCCB_HZ;
        sc.device_address = p->sccb_addr;
        sc.dev_addr_length = I2C_ADDR_BIT_LEN_7;
        ESP_RETURN_ON_ERROR(sccb_new_i2c_io(bus, &sc, &cfg.sccb_handle), TAG, "sccb");
        cfg.sensor_port = p->port;
        sensor_ = p->detect(&cfg);
        if (sensor_) return ESP_OK;
        esp_sccb_del_i2c_io(cfg.sccb_handle);
    }
    return ESP_ERR_NOT_FOUND;
}

esp_err_t Camera::set_quality()
{
    if (yuv_) return ESP_OK;                           // quality is applied by the hardware encoder per frame
    int32_t q = 1 + ((int32_t)quality_ - 1) * 59 / 99; // 1..100 -> the OV2640's 1..60, higher = better
    if (SENSOR()->name && strstr(SENSOR()->name, "3660"))
        q = 1 + ((int32_t)quality_ - 1) * 39 / 99; // OV3660: 1..40, higher = better (the driver inverts it)
    return esp_cam_sensor_set_para_value(SENSOR(), ESP_CAM_SENSOR_JPEG_QUALITY, &q, sizeof(q));
}

esp_err_t Camera::configure_sensor()
{
    int off = 0;
    esp_cam_sensor_ioctl(SENSOR(), ESP_CAM_SENSOR_IOC_S_STREAM, &off);
    // Soft reset over SCCB (OV2640 COM7 = 0x80): v0.0.1 has no RESET line and PWDN floats.
    esp_cam_sensor_ioctl(SENSOR(), ESP_CAM_SENSOR_IOC_SW_RESET, nullptr);
    vTaskDelay(pdMS_TO_TICKS(10));
    esp_cam_sensor_format_array_t fmts = {};
    ESP_RETURN_ON_ERROR(esp_cam_sensor_query_format(SENSOR(), &fmts), TAG, "query formats");
    const char *name = yuv_ ? SZ(size_).yuv_format : SZ(size_).jpeg_format;
    const esp_cam_sensor_format_t *want = nullptr;
    for (uint32_t i = 0; i < fmts.count; i++)
    {
        if (strcmp(fmts.format_array[i].name, name) == 0 || (!yuv_ && strcmp(fmts.format_array[i].name, SZ(size_).jpeg_alt) == 0))
            want = &fmts.format_array[i];
    }
    if (!want)
    {
        ESP_LOGE(TAG, "sensor has no format %s (enable it in sdkconfig: CONFIG_CAMERA_OV2640_DVP_*)", name);
        return ESP_ERR_NOT_SUPPORTED;
    }
    ESP_RETURN_ON_ERROR(esp_cam_sensor_set_format(SENSOR(), want), TAG, "set format");
    esp_err_t qe = set_quality();
    if (qe != ESP_OK) ESP_LOGW(TAG, "JPEG quality not applied: %s", esp_err_to_name(qe));
    sensor_stream(false); // the OV3660 format tables may switch the stream on
    return ESP_OK; // streaming starts only after the controller (sensor_stream(true)): a frame-done interrupt without a
                   // started transaction dereferences a null buffer in the DVP driver (core dump seen on the OV3660)
}

/** Enable + start back to back: an enabled controller without a started transaction takes a frame-done interrupt on the
 *  first VSYNC with a null buffer and the DVP driver crashes (load access fault in esp_cam_ctlr_dvp_get_jpeg_size). */
esp_err_t Camera::ctlr_start()
{
    if (!enabled_)
    {
        ESP_RETURN_ON_ERROR(esp_cam_ctlr_enable(ctlr_), TAG, "enable");
        enabled_ = true;
    }
    return esp_cam_ctlr_start(ctlr_);
}

esp_err_t Camera::sensor_stream(bool on)
{
    int v = on ? 1 : 0;
    return esp_cam_sensor_ioctl(SENSOR(), ESP_CAM_SENSOR_IOC_S_STREAM, &v);
}

/** Tear the controller down (frames in flight are lost). */
void Camera::ctlr_down()
{
    if (!up_) return;
    esp_cam_ctlr_stop(ctlr_);
    esp_cam_ctlr_disable(ctlr_);
    esp_cam_ctlr_del(ctlr_);
    ctlr_ = nullptr;
    enabled_ = false;
    for (int i = 0; i < N_BUF; i++)
    {
        heap_caps_free(buf_[i]);
        buf_[i] = nullptr;
    }
    done_.reset();
    busy_ = 0;
    up_ = false;
}

/** DVP controller (drives XCLK) -> sensor -> buffers -> enable. */
esp_err_t Camera::ctlr_up()
{
    const int w = SZ(size_).w, h = SZ(size_).h;
    // 1. DVP controller first: it drives XCLK, without which the sensor does not answer on SCCB.
    esp_cam_ctlr_dvp_pin_config_t pins = {};
    pins.data_width = CAM_CTLR_DATA_WIDTH_8;
    const int data[8] = {BOARD_PIN_CAM_D0, BOARD_PIN_CAM_D1, BOARD_PIN_CAM_D2, BOARD_PIN_CAM_D3,
                         BOARD_PIN_CAM_D4, BOARD_PIN_CAM_D5, BOARD_PIN_CAM_D6, BOARD_PIN_CAM_D7};
    for (int i = 0; i < 8; i++)
        pins.data_io[i] = static_cast<gpio_num_t>(data[i]);
    pins.vsync_io = static_cast<gpio_num_t>(BOARD_PIN_CAM_VSYNC);
    pins.de_io = static_cast<gpio_num_t>(BOARD_PIN_CAM_HREF);
    pins.pclk_io = static_cast<gpio_num_t>(BOARD_PIN_CAM_PCLK);
    pins.xclk_io = static_cast<gpio_num_t>(BOARD_PIN_CAM_XCLK);
    esp_cam_ctlr_dvp_config_t dvp = {};
    dvp.ctlr_id = 0;
    dvp.clk_src = CAM_CLK_SRC_DEFAULT;
    dvp.h_res = w;
    dvp.v_res = h;
    dvp.input_data_color_type = yuv_ ? CAM_CTLR_COLOR_YUV422 : CAM_CTLR_COLOR_RGB565; // RGB565 is ignored for JPEG
    dvp.pic_format_jpeg = yuv_ ? 0 : 1;
    dvp.dma_burst_size = 64;
    dvp.xclk_freq = CONFIG_ZANG_CAMERA_XCLK_HZ;
    dvp.pin = &pins;
    ESP_RETURN_ON_ERROR(esp_cam_new_dvp_ctlr(&dvp, &ctlr_), TAG, "dvp controller");
    vTaskDelay(pdMS_TO_TICKS(20)); // sensor PLL lock on XCLK

    // 2. Sensor over SCCB.
    if (!sensor_)
    {
        esp_err_t err = detect_sensor();
        if (err != ESP_OK)
        {
            ESP_LOGW(TAG, "no camera sensor answered on SCCB (check PWDN rework / module)");
            i2c_master_bus_handle_t bus = nullptr;
            if (board_.i2c_bus(&bus) == ESP_OK) scan_sccb(bus);
            esp_cam_ctlr_del(ctlr_);
            ctlr_ = nullptr;
            return err;
        }
    }
    esp_err_t err = configure_sensor();
    if (err != ESP_OK)
    {
        esp_cam_ctlr_del(ctlr_);
        ctlr_ = nullptr;
        return err;
    }

    // 3. Frame buffers + callbacks.
    buf_len_ = (size_t)w * h * (yuv_ ? 2 : 1);
    for (int i = 0; i < N_BUF; i++)
    {
        buf_[i] = static_cast<uint8_t *>(heap_caps_aligned_calloc(64, 1, buf_len_, MALLOC_CAP_SPIRAM) /* 64 = cache line; the driver aligns only to the DMA burst (16) */);
        if (!buf_[i])
        {
            for (int k = 0; k < i; k++)
                heap_caps_free(buf_[k]), buf_[k] = nullptr;
            esp_cam_ctlr_del(ctlr_);
            ctlr_ = nullptr;
            return ESP_ERR_NO_MEM;
        }
    }
    esp_cam_ctlr_evt_cbs_t cbs = {};
    cbs.on_get_new_trans = on_get_new_trans;
    cbs.on_trans_finished = on_trans_finished;
    ESP_RETURN_ON_ERROR(esp_cam_ctlr_register_event_callbacks(ctlr_, &cbs, this), TAG, "callbacks");
    up_ = true; // enabled in ctlr_start(), right before the first transaction (see there)
    return ESP_OK;
}

// ------------------------------------------------------------------ JPEG encoder (YUV mode)

esp_err_t Camera::encoder_init()
{
#if CONFIG_ZANG_CAMERA_YUV_MODE
    const jpeg_encode_engine_cfg_t ec = {.intr_priority = 0, .timeout_ms = 200};
    jpeg_encoder_handle_t enc = nullptr;
    ESP_RETURN_ON_ERROR(jpeg_new_encoder_engine(&ec, &enc), TAG, "jpeg encoder");
    encoder_ = enc;
    const jpeg_encode_memory_alloc_cfg_t mc = {.buffer_direction = JPEG_ENC_ALLOC_OUTPUT_BUFFER};
    size_t got = 0;
    jpeg_cap_ = (size_t)SZ(CameraSize::VGA).w * SZ(CameraSize::VGA).h; // 1 byte/pixel: far above any quality
    jpeg_out_ = static_cast<uint8_t *>(jpeg_alloc_encoder_mem(jpeg_cap_, &mc, &got));
    if (!jpeg_out_)
    {
        jpeg_del_encoder_engine(enc);
        encoder_ = nullptr;
        return ESP_ERR_NO_MEM;
    }
    jpeg_cap_ = got;
    return ESP_OK;
#else
    return ESP_ERR_NOT_SUPPORTED;
#endif
}

esp_err_t Camera::encode(const uint8_t *yuv, size_t len, const uint8_t **jpeg, size_t *jpeg_len)
{
#if CONFIG_ZANG_CAMERA_YUV_MODE
    jpeg_encode_cfg_t cfg = {};
    cfg.width = SZ(size_).w;
    cfg.height = SZ(size_).h;
    cfg.src_type = JPEG_ENCODE_IN_FORMAT_YUV422;
    cfg.sub_sample = JPEG_DOWN_SAMPLING_YUV422;
    cfg.image_quality = quality_;
#if CONFIG_ZANG_CAMERA_YUV_PIXEL_REVERSE
    cfg.pixel_reverse = true; // UYVY vs YUYV order: UNVERIFIED on hardware
#endif
    uint32_t out = 0;
    esp_err_t err = jpeg_encoder_process(static_cast<jpeg_encoder_handle_t>(encoder_), &cfg, yuv, (uint32_t)len,
                                         jpeg_out_, (uint32_t)jpeg_cap_, &out);
    if (err == ESP_OK)
    {
        *jpeg = jpeg_out_;
        *jpeg_len = out;
    }
    return err;
#else
    return ESP_ERR_NOT_SUPPORTED;
#endif
}

// ------------------------------------------------------------------ API

esp_err_t Camera::init()
{
    if (!BOARD_PINS_ASSIGNED(BOARD_PIN_CAM_D0, BOARD_PIN_CAM_D1, BOARD_PIN_CAM_D2, BOARD_PIN_CAM_D3, BOARD_PIN_CAM_D4,
                             BOARD_PIN_CAM_D5, BOARD_PIN_CAM_D6, BOARD_PIN_CAM_D7, BOARD_PIN_CAM_PCLK,
                             BOARD_PIN_CAM_XCLK, BOARD_PIN_CAM_HREF, BOARD_PIN_CAM_VSYNC))
    {
        ESP_LOGW(TAG, "DVP pins unassigned: camera disabled");
        return ESP_ERR_NOT_SUPPORTED;
    }
    ESP_RETURN_ON_ERROR(done_.init(), TAG, "queue");
    ESP_RETURN_ON_ERROR(commands_.init(), TAG, "commands");
    size_ = CameraSize::QVGA;
    quality_ = CONFIG_ZANG_CAMERA_DEFAULT_QUALITY;
#if CONFIG_ZANG_CAMERA_H264
    ESP_LOGW(TAG, "CONFIG_ZANG_CAMERA_H264 is a stub (TODO): frames stay JPEG");
#endif
#if CONFIG_ZANG_CAMERA_YUV_MODE
    yuv_ = encoder_init() == ESP_OK;
    if (!yuv_) ESP_LOGW(TAG, "JPEG encoder unavailable: using the sensor's own JPEG output");
#endif
    esp_err_t err = ctlr_up(); // before the task exists: no concurrent use
    if (err != ESP_OK) return err;
    ESP_RETURN_ON_ERROR(task_.start(task_entry, this), TAG, "task");
    ready_ = true;
    ESP_LOGI(TAG, "%s detected, %s %s, XCLK %d Hz", esp_cam_sensor_get_name(SENSOR()),
             yuv_ ? "YUV422 + HW JPEG" : "JPEG", yuv_ ? SZ(size_).yuv_format : SZ(size_).jpeg_format,
             CONFIG_ZANG_CAMERA_XCLK_HZ);
    return ESP_OK;
}

esp_err_t Camera::start(FrameCallback cb, void *ctx)
{
    ESP_RETURN_ON_FALSE(ready_, ESP_ERR_INVALID_STATE, TAG, "not initialised");
    Command c = {};
    c.op = Op::START;
    c.cb = cb;
    c.ctx = ctx;
    return commands_.call(c, pdMS_TO_TICKS(1000));
}

esp_err_t Camera::stop()
{
    ESP_RETURN_ON_FALSE(ready_, ESP_ERR_INVALID_STATE, TAG, "not initialised");
    Command c = {};
    c.op = Op::STOP;
    return commands_.call(c, pdMS_TO_TICKS(1000));
}

esp_err_t Camera::configure(CameraSize size, uint8_t quality)
{
    ESP_RETURN_ON_FALSE(ready_ && size < CameraSize::COUNT, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;
    Command c = {};
    c.op = Op::CONFIGURE;
    c.size = size;
    c.quality = quality;
    return commands_.call(c, pdMS_TO_TICKS(1000));
}

esp_err_t Camera::get_stats(CameraStats *out) const
{
    ESP_RETURN_ON_FALSE(ready_ && out, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    int64_t dt = esp_timer_get_time() - t_first_;
    uint32_t frames = frames_.load();
    out->frames = frames;
    out->dropped = dropped_.load();
    out->fps = (frames > 1 && dt > 0) ? (float)(frames - 1) * 1e6f / (float)dt : 0.0f;
    out->sensor = esp_cam_sensor_get_name(SENSOR());
    out->format = yuv_ ? SZ(size_).yuv_format : SZ(size_).jpeg_format;
    return ESP_OK;
}

void Camera::log_stack_marks() const
{
    if (ready_)
        ESP_LOGI(TAG, "stack free min: %s %u B of %u", task_.name(), (unsigned)task_.stack_free_min(),
                 (unsigned)task_.stack_size());
}

#endif // CONFIG_ZANG_CAMERA_ENABLE
