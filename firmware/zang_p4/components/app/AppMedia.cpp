/*
 * AppMedia.cpp - ZLink display / face / camera / microphone handling (the media half of class App).
 *
 *   FACE_SET, FACE_PARAMS, FACE_TRACK      -> display (face engine + SDF renderer)
 *   DISPLAY_IMAGE (TCP)                    -> img_asm reassembly -> JPEG decode + PPA fit -> display; SD store
 *   DISPLAY_TEXT, DISPLAY_MODE             -> display
 *   CMD CAMERA_STREAM / SNAPSHOT           -> camera (OV2640 JPEG) -> CAMERA_FRAME chunks over UDP
 *   CMD MIC_STREAM                         -> audio (PDM2PCM 16 kHz) -> MIC_CHUNK over UDP
 *   CMD SET_VOLUME / SET_BRIGHTNESS        -> audio / display
 */
#include <cstring>
#include "App.hpp"
#include "esp_check.h"
#include "esp_log.h"
#include "sdkconfig.h"

static const char *TAG = "media";

#ifndef CONFIG_ZANG_CAMERA_DEFAULT_QUALITY
#define CONFIG_ZANG_CAMERA_DEFAULT_QUALITY 60 // camera component disabled: the value is never used
#endif
#define IMAGE_MAX_BYTES   (CONFIG_ZANG_IMAGE_MAX_KB * 1024)
#define PREVIEW_PERIOD_US 66000 // 15 fps preview

// DISPLAY_IMAGE / IMAGE_DONE status
enum
{
    IMG_OK = 0,
    IMG_ERR_DECODE = 1,
    IMG_ERR_STORE = 2,
    IMG_ERR_DATA = 3,
    IMG_ERR_UNSUPPORTED = 4
};

uint8_t App::display_mode() const
{
    return cfg_.display ? static_cast<uint8_t>(cfg_.display->mode()) : 0;
}
uint8_t App::emotion() const
{
    return cfg_.display ? cfg_.display->emotion() : 0;
}

// ------------------------------------------------------------------ camera

bool App::preview_wanted()
{
    return cfg_.display && cfg_.display->mode() == DisplayMode::CAMERA;
}

void App::cam_send_frame(const CameraFrame *f)
{
    if (!(cfg_.link && cfg_.link->has_peer())) return;
    uint32_t id = ++frame_id_, ms = (uint32_t)(esp_timer_get_time() / 1000);
    for (uint32_t off = 0; off < f->len; off += ZLINK_CAMERA_CHUNK_MAX)
    {
        uint32_t n = f->len - off;
        if (n > ZLINK_CAMERA_CHUNK_MAX) n = ZLINK_CAMERA_CHUNK_MAX;
        zlink_camera_frame_t cf = {.frame_id = id,
                                   .robot_ms = ms,
                                   .w = (uint16_t)f->width,
                                   .h = (uint16_t)f->height,
                                   .format = 1,
                                   .total_len = (uint32_t)f->len,
                                   .offset = off,
                                   .data = f->data + off,
                                   .n_data = (uint16_t)n};
        uint16_t len;
        if (zlink_pack_camera_frame(&cf, cam_pkt_, sizeof(cam_pkt_), &len) != ZLINK_OK) return;
        send(LinkVia::UDP, ZLINK_CAMERA_FRAME, cam_pkt_, len);
        if ((off / ZLINK_CAMERA_CHUNK_MAX) % 6 == 5) vTaskDelay(1); // let the Wi-Fi link drain
    }
}

void App::cam_timer_entry(void *arg)
{
    static_cast<App *>(arg)->cam_reconcile();
}

void App::on_cam_frame_entry(const CameraFrame *f, void *ctx)
{
    static_cast<App *>(ctx)->on_cam_frame(f);
}

// Runs on the camera task: the buffer is only valid here. Never call camera_stop() from here.
void App::on_cam_frame(const CameraFrame *f)
{
    int64_t now = f->t_us;
    xSemaphoreTake(cam_lock_, portMAX_DELAY);
    bool stream = cam_stream_, snap = snapshot_, prev = preview_wanted();
    int64_t period = stream && cam_fps_ ? 1000000 / cam_fps_ : 0;
    bool do_send = false;
    if (snap && warmup_ > 0)
    {
        warmup_--;
        snap = false;
    }
    if (snap)
    {
        do_send = true;
        snapshot_ = false;
    }
    else if (stream && now >= next_send_us_)
    {
        do_send = true;
        next_send_us_ = (next_send_us_ && now - next_send_us_ < period) ? next_send_us_ + period : now + period;
    }
    bool draw = prev && now >= next_preview_us_;
    if (draw) next_preview_us_ = now + PREVIEW_PERIOD_US;
    bool idle = !cam_stream_ && !snapshot_ && !prev;
    xSemaphoreGive(cam_lock_);
    if (do_send) cam_send_frame(f);
    static uint32_t n_frames = 0, n_drawn = 0, n_fail = 0;
    static int64_t t_log = 0;
    n_frames++;
    if (draw)
    {
        esp_err_t de = cfg_.display->camera_frame(f->data, f->len);
        if (de == ESP_OK) n_drawn++;
        else if (n_fail++ < 5) ESP_LOGW(TAG, "camera preview: %s (frame %u bytes, %dx%d)", esp_err_to_name(de), (unsigned)f->len, f->width, f->height);
    }
    if (now - t_log > 2000000)
    {
        t_log = now;
        ESP_LOGD(TAG, "camera: %u frames, %u drawn, %u failed, last %u bytes", (unsigned)n_frames, (unsigned)n_drawn, (unsigned)n_fail, (unsigned)f->len);
    }
    if (idle) esp_timer_start_once(cam_timer_, 1000); // stop the sensor from the timer task
}

void App::cam_reconcile()
{
    if (!cfg_.camera) return;
    xSemaphoreTake(cam_lock_, portMAX_DELAY);
    bool want = cam_stream_ || snapshot_ || preview_wanted();
    CameraSize size = cam_stream_ ? cam_size_ : CameraSize::QVGA;
    uint8_t q = cam_stream_ ? cam_quality_ : CONFIG_ZANG_CAMERA_DEFAULT_QUALITY;
    bool running = cam_running_;
    xSemaphoreGive(cam_lock_);
    ESP_LOGD(TAG, "camera reconcile: want=%d running=%d", (int)want, (int)running);
    if (want)
    {
        esp_err_t err = cfg_.camera->configure(size, q);
        if (err == ESP_OK && !running)
        {
            err = cfg_.camera->start(on_cam_frame_entry, this);
            xSemaphoreTake(cam_lock_, portMAX_DELAY);
            cam_running_ = err == ESP_OK;
            next_send_us_ = next_preview_us_ = 0;
            xSemaphoreGive(cam_lock_);
        }
        if (err != ESP_OK) ESP_LOGW(TAG, "camera: %s", esp_err_to_name(err));
    }
    else if (running)
    {
        cfg_.camera->stop();
        xSemaphoreTake(cam_lock_, portMAX_DELAY);
        cam_running_ = false;
        xSemaphoreGive(cam_lock_);
    }
}

esp_err_t App::cmd_camera_stream(const zlink_cmd_t *cmd)
{
    zlink_camera_stream_t cs;
    if (zlink_cmd_camera_stream(cmd, &cs) != ZLINK_OK || cs.size > 1) return ESP_ERR_INVALID_ARG;
    if (!cfg_.camera) return ESP_ERR_NOT_SUPPORTED;
    xSemaphoreTake(cam_lock_, portMAX_DELAY);
    cam_stream_ = cs.on != 0;
    cam_size_ = cs.size ? CameraSize::VGA : CameraSize::QVGA;
    cam_fps_ = cs.fps ? cs.fps : 10;
    if (cam_fps_ > 30) cam_fps_ = 30;
    cam_quality_ = cs.jpeg_quality ? cs.jpeg_quality : CONFIG_ZANG_CAMERA_DEFAULT_QUALITY;
    xSemaphoreGive(cam_lock_);
    cam_reconcile();
    return ESP_OK;
}

esp_err_t App::cmd_snapshot()
{
    if (!cfg_.camera) return ESP_ERR_NOT_SUPPORTED;
    xSemaphoreTake(cam_lock_, portMAX_DELAY);
    snapshot_ = true;
    warmup_ = cam_running_ ? 0 : 4; // a cold sensor needs a few frames to settle exposure
    xSemaphoreGive(cam_lock_);
    cam_reconcile();
    return ESP_OK;
}

// ------------------------------------------------------------------ microphones

void App::on_mic_entry(const int16_t *pcm, size_t n, uint32_t rate, void *ctx)
{
    static_cast<App *>(ctx)->on_mic(pcm, n, rate);
}

void App::on_mic(const int16_t *pcm, size_t n, uint32_t rate)
{
    uint16_t len;
    if (n * 2 > ZLINK_MAX_PAYLOAD - 8) n = (ZLINK_MAX_PAYLOAD - 8) / 2;
    zlink_mic_chunk_t mc = {.robot_ms = (uint32_t)(esp_timer_get_time() / 1000),
                            .codec = rate == 24000 ? ZLINK_CODEC_PCM16_24K : ZLINK_CODEC_PCM16_16K,
                            .data = (const uint8_t *)pcm,
                            .n_data = (uint16_t)(n * 2)};
    if (zlink_pack_mic_chunk(&mc, mic_pkt_, sizeof(mic_pkt_), &len) == ZLINK_OK)
        send(LinkVia::UDP, ZLINK_MIC_CHUNK, mic_pkt_, len);
}

esp_err_t App::cmd_mic_stream(const zlink_cmd_t *cmd)
{
    zlink_mic_stream_t ms;
    if (zlink_cmd_mic_stream(cmd, &ms) != ZLINK_OK) return ESP_ERR_INVALID_ARG;
    if (!cfg_.audio || !cfg_.audio->has_mic()) return ESP_ERR_NOT_SUPPORTED;
    if (!ms.on)
    {
        mic_on_ = false;
        return cfg_.audio->mic_stop();
    }
#if CONFIG_ZANG_AUDIO_MIC_STEREO
    return ESP_ERR_NOT_SUPPORTED; // MIC_CHUNK carries mono PCM
#else
    if (ms.codec != ZLINK_CODEC_PCM16_16K) return ESP_ERR_NOT_SUPPORTED; // only 16 kHz PCM; no 24 kHz, no Opus
    esp_err_t err = cfg_.audio->mic_start(on_mic_entry, this);
    mic_on_ = err == ESP_OK;
    return err;
#endif
}

esp_err_t App::media_cmd(const zlink_cmd_t *cmd)
{
    switch (cmd->cmd)
    {
    case ZLINK_CMD_MIC_STREAM:
        return cmd_mic_stream(cmd);
    case ZLINK_CMD_CAMERA_STREAM:
        return cmd_camera_stream(cmd);
    case ZLINK_CMD_SNAPSHOT:
        return cmd_snapshot();
    case ZLINK_CMD_SET_VOLUME:
    {
        uint8_t pct;
        if (zlink_cmd_percent(cmd, &pct) != ZLINK_OK || pct > 100) return ESP_ERR_INVALID_ARG;
        return cfg_.audio ? cfg_.audio->set_volume(pct) : ESP_ERR_NOT_SUPPORTED;
    }
    case ZLINK_CMD_SET_BRIGHTNESS:
    {
        uint8_t pct;
        if (zlink_cmd_percent(cmd, &pct) != ZLINK_OK || pct > 100) return ESP_ERR_INVALID_ARG;
        return cfg_.display ? cfg_.display->set_backlight(pct) : ESP_ERR_NOT_SUPPORTED;
    }
    default:
        return ESP_ERR_NOT_FOUND;
    }
}

// ------------------------------------------------------------------ DISPLAY_IMAGE

void App::image_done(uint16_t id, uint8_t status, uint16_t seq, LinkVia via)
{
    uint8_t ev[3] = {(uint8_t)(id & 0xFF), (uint8_t)(id >> 8), status};
    send_event(ZLINK_EV_IMAGE_DONE, ev, sizeof(ev));
    uint8_t out[8];
    uint16_t len;
    zlink_ack_t ack = {.seq_acked = seq,
                       .status = (uint8_t)(status == IMG_OK ? 0 : (status == IMG_ERR_UNSUPPORTED ? 4 : 5))};
    if (zlink_pack_ack(&ack, out, sizeof(out), &len) != ZLINK_OK) return;
    send(via, ZLINK_ACK, out, len);
    if (via == LinkVia::TCP) send(LinkVia::UDP, ZLINK_ACK, out, len); // clients that only read UDP
}

void App::on_display_image(const zlink_frame_t *f, LinkVia via)
{
    zlink_display_image_t im;
    if (zlink_unpack_display_image(f->payload, f->len, &im) != ZLINK_OK) return;
    bool was_active = img_.active;
    img_asm_status_t st =
        img_asm_feed(&img_, im.image_id, im.format, im.flags, im.total_len, im.offset, im.data, im.n_data);
    if (st == IMG_ASM_MORE) return;
    if (st != IMG_ASM_DONE)
    {
        ESP_LOGW(TAG, "image %u: bad chunk (%d)", im.image_id, (int)st);
        if (was_active || im.offset == 0) image_done(im.image_id, IMG_ERR_DATA, f->seq, via);
        return;
    }
    const uint8_t *data = img_asm_data(&img_);
    size_t len = img_asm_len(&img_);
    uint8_t status = IMG_OK;
    if (img_.format == 1)
    {
        if ((img_.flags & ZLINK_IMAGE_SHOW) && (!cfg_.display || cfg_.display->show_jpeg(img_.id, data, len) != ESP_OK))
        {
            status = cfg_.display ? IMG_ERR_DECODE : IMG_ERR_UNSUPPORTED;
        }
        if ((img_.flags & ZLINK_IMAGE_STORE) && Display::store_jpeg(img_.id, data, len) != ESP_OK && status == IMG_OK)
        {
            status = IMG_ERR_STORE;
        }
    }
    else if (img_.format == 0)
    { // raw RGB565 LE, 240 x 240
        if (len != 240u * 240u * 2u)
        {
            status = IMG_ERR_DATA;
        }
        else if (img_.flags & ZLINK_IMAGE_SHOW)
        {
            if (!cfg_.display || cfg_.display->show_rgb565(img_.id, (const uint16_t *)data, len / 2) != ESP_OK)
                status = cfg_.display ? IMG_ERR_DECODE : IMG_ERR_UNSUPPORTED;
        }
        if ((img_.flags & ZLINK_IMAGE_STORE) && status == IMG_OK) status = IMG_ERR_UNSUPPORTED; // SD holds .jpg only
    }
    else
    {
        status = IMG_ERR_UNSUPPORTED;
    }
    ESP_LOGI(TAG, "image %u: %u bytes, format %u, flags %u -> status %u", img_.id, (unsigned)len, img_.format,
             img_.flags, status);
    image_done(img_.id, status, f->seq, via);
    cam_reconcile(); // showing an image leaves camera-preview mode
}

// ------------------------------------------------------------------ face / display messages

bool App::on_media_frame(const zlink_frame_t *f, LinkVia via, int rx_index)
{
    Display *d = cfg_.display;
    RxScratch &rx = rx_[rx_index];
    switch (f->type)
    {
    case ZLINK_FACE_SET:
    {
        zlink_face_set_t fs;
        if (zlink_unpack_face_set(f->payload, f->len, &fs) != ZLINK_OK) break;
        if (fs.emotion >= FACE_N_EMOTIONS)
        {
            ESP_LOGW(TAG, "FACE_SET: unknown emotion %u", fs.emotion);
            break;
        }
        host_face_ = true;
        if (d) d->face_set(fs.emotion, fs.intensity, fs.blend_ms, fs.gaze_x, fs.gaze_y, fs.flags);
        cam_reconcile();
        break;
    }
    case ZLINK_FACE_PARAMS:
    {
        if (zlink_unpack_face_params(f->payload, f->len, &rx.face_params) != ZLINK_OK) break;
        uint8_t ids[ZLINK_FACE_MAX_PARAMS];
        float vals[ZLINK_FACE_MAX_PARAMS];
        for (int i = 0; i < rx.face_params.n; i++)
            ids[i] = rx.face_params.params[i].id, vals[i] = rx.face_params.params[i].value;
        host_face_ = true;
        if (d) d->face_params(rx.face_params.blend_ms, rx.face_params.n, ids, vals);
        cam_reconcile();
        break;
    }
    case ZLINK_FACE_TRACK:
    {
        if (zlink_unpack_face_track(f->payload, f->len, &rx.face_track) != ZLINK_OK) break;
        for (int i = 0; i < rx.face_track.n; i++)
        {
            rx.keys[i] = (face_key_t){.t_ms = rx.face_track.keys[i].t_ms,
                                      .emotion = rx.face_track.keys[i].emotion,
                                      .intensity = rx.face_track.keys[i].intensity,
                                      .blend_ms = rx.face_track.keys[i].blend_ms};
        }
        host_face_ = true;
        if (d) d->face_track(rx.face_track.stream_id, rx.keys, rx.face_track.n);
        break;
    }
    case ZLINK_DISPLAY_IMAGE:
        on_display_image(f, via);
        break;
    case ZLINK_DISPLAY_TEXT:
    {
        zlink_display_text_t t;
        if (zlink_unpack_display_text(f->payload, f->len, &t) != ZLINK_OK) break;
        if (d) d->show_text(t.size, t.fg, t.bg, t.duration_ms, t.text, t.n_text);
        cam_reconcile();
        break;
    }
    case ZLINK_DISPLAY_MODE:
    {
        zlink_display_mode_msg_t dm;
        if (zlink_unpack_display_mode_msg(f->payload, f->len, &dm) != ZLINK_OK || dm.mode > ZLINK_DISPLAY_COCKPIT)
            break;
        if (d)
        {
            esp_err_t err = d->set_mode(static_cast<DisplayMode>(dm.mode), dm.image_id);
            if (err != ESP_OK)
                ESP_LOGW(TAG, "DISPLAY_MODE %u (image %u): %s", dm.mode, dm.image_id, esp_err_to_name(err));
            // set_mode() is queued to the display task: the published mode lags. Wait for it (<= 150 ms) so the
            // camera reconcile below sees the new mode (otherwise "camera" never starts the sensor).
            for (int i = 0; i < 30 && err == ESP_OK && d->mode() != static_cast<DisplayMode>(dm.mode); i++)
                vTaskDelay(pdMS_TO_TICKS(5));
        }
        cam_reconcile();
        break;
    }
    default:
        return false;
    }
    return true;
}

void App::media_init()
{
    cam_lock_ = xSemaphoreCreateMutex();
    const esp_timer_create_args_t ta = {.callback = cam_timer_entry, .arg = this, .name = "cam_reconcile"};
    esp_timer_create(&ta, &cam_timer_);
    img_asm_init(&img_, Display::alloc_image_buffer, Display::free_image_buffer, IMAGE_MAX_BYTES);
    cam_fps_ = 10;
    cam_quality_ = CONFIG_ZANG_CAMERA_DEFAULT_QUALITY;
#if CONFIG_ZANG_STREAM_MIC
    if (cfg_.audio && cfg_.audio->has_mic()) mic_on_ = cfg_.audio->mic_start(on_mic_entry, this) == ESP_OK;
#endif
}
