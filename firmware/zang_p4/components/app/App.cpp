/*
 * App.cpp - ZLink dispatcher, robot state machine glue, STATE publisher.
 *
 * The state machine (app_sm.c) is a pure function over app_state_t; it is advanced with a compare-and-swap on an
 * atomic, so link tasks, the motion event path and the STATE task never need a lock for it.
 */
#include "App.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include "esp_check.h"
#include "esp_log.h"
#include "robot_joints.h"
#include "zang_units.h"

static_assert(ROBOT_N_JOINTS == ZLINK_N_JOINTS, "robot.json joint count must match ZLink v1 (15)");

static const char *TAG = "app";

App::App(const Config &cfg) : cfg_(cfg)
{
    state_hz_ = CONFIG_ZANG_STATE_HZ;
}

// ------------------------------------------------------------------ helpers

uint8_t App::err_to_status(esp_err_t e)
{
    switch (e)
    {
    case ESP_OK:
        return 0;
    case ESP_ERR_INVALID_STATE:
        return 1;
    case ESP_ERR_INVALID_ARG:
        return 2;
    case ESP_ERR_NOT_FOUND:
        return 3;
    case ESP_ERR_NOT_SUPPORTED:
        return 4;
    default:
        return 5;
    }
}

void App::send_event(uint8_t kind, const uint8_t *data, uint16_t n)
{
    uint8_t p[64];
    uint16_t len;
    zlink_event_t ev = {.kind = kind, .data = data, .n_data = n};
    if (zlink_pack_event(&ev, p, sizeof(p), &len) != ZLINK_OK) return;
    // events go to the UDP peer; a TCP-only client (bulk upload) gets them on its connection
    if (cfg_.link->send(LinkVia::UDP, ZLINK_EVENT, p, len) == ESP_ERR_INVALID_STATE)
    {
        cfg_.link->send(LinkVia::TCP, ZLINK_EVENT, p, len);
    }
}

void App::send(LinkVia via, uint8_t type, const uint8_t *payload, uint16_t len)
{
    if (cfg_.link) cfg_.link->send(via, type, payload, len);
}

void App::show_state(app_state_t st)
{
    if (!cfg_.display || cfg_.ext) return; // In demo build, cockpit renderer owns the display
    static const DisplayFace faces[APP_STATE_COUNT] = {
        DisplayFace::THINKING, // APP_BOOT
        DisplayFace::SLEEPY,   // APP_IDLE
        DisplayFace::NEUTRAL,  // APP_HOLD
        DisplayFace::HAPPY,    // APP_STREAMING
        DisplayFace::HAPPY,    // APP_PLAYING_FILE
        DisplayFace::FAULT,    // APP_ESTOP
    };
    if (!host_face_ || st == APP_ESTOP) cfg_.display->set_face(faces[st]);
    char line[40];
    char ip[16] = "";
    if (cfg_.net) cfg_.net->ip_str(ip, sizeof(ip));
    snprintf(line, sizeof(line), "%s %s", app_state_name(st), ip[0] ? ip : "no wifi");
    cfg_.display->set_status(line);
}

/** Apply a state-machine event; logs and notifies on change. Returns whether it was accepted. */
bool App::sm(app_event_t ev)
{
    app_state_t before = state_.load();
    app_state_t after;
    bool ok;
    do
    {
        after = before;
        ok = app_sm_step(&after, ev);
    } while (!state_.compare_exchange_weak(before, after));
    if (after != before)
    {
        show_state(after);
        ESP_LOGI(TAG, "state %s -> %s", app_state_name(before), app_state_name(after));
        uint8_t d = (uint8_t)after;
        send_event(ZLINK_EV_STATE_CHANGED, &d, 1);
    }
    return ok;
}

static void q_from_cdeg(const int16_t *cdeg, float *q)
{
    for (int i = 0; i < ZLINK_N_JOINTS; i++)
        q[i] = cdeg[i] == ZLINK_CDEG_NA ? NAN : zang_cdeg_to_rad(cdeg[i]);
}

// ------------------------------------------------------------------ motion events and clocks

/** Runs on the app_evt task: the motion task only queues events and never waits for the network or the audio. */
void App::on_motion_event(const MotionEvent &ev)
{
    switch (ev.kind)
    {
    case MotionEventKind::STREAM_DONE:
        sm(APP_EV_STREAM_DONE);
        send_event(ZLINK_EV_STREAM_DONE, nullptr, 0);
        break;
    case MotionEventKind::FILE_DONE:
        sm(APP_EV_FILE_DONE);
        send_event(ZLINK_EV_FILE_DONE, nullptr, 0);
        break;
    case MotionEventKind::WATCHDOG:
        ESP_LOGW(TAG, "stream: no host frame for %d ms -> HOLD", CONFIG_ZANG_MOTION_WATCHDOG_MS);
        if (cfg_.audio) cfg_.audio->stop();
        sm(APP_EV_WATCHDOG);
        send_event(ZLINK_EV_WATCHDOG, nullptr, 0);
        break;
    case MotionEventKind::FAULT:
    {
        for (int i = 0; i < ROBOT_N_JOINTS; i++)
        {
            if (robot_joints[i].servo_id == ev.arg)
                ESP_LOGE(TAG, "servo %u (%s) not answering", ev.arg, robot_joints[i].name);
        }
        uint8_t id = ev.arg;
        send_event(ZLINK_EV_SERVO_FAULT, &id, 1);
        break;
    }
    case MotionEventKind::ESTOP:
        ESP_LOGW(TAG, "hardware ESTOP pressed");
        if (cfg_.audio) cfg_.audio->stop();
        sm(APP_EV_ESTOP);
        send_event(ZLINK_EV_ESTOP, nullptr, 0);
        break;
    case MotionEventKind::TARGET_DONE:
        send_event(ZLINK_EV_TARGET_DONE, nullptr, 0);
        break;
    }
}

void App::event_task_entry(void *arg)
{
    static_cast<App *>(arg)->event_task();
}

void App::event_task()
{
    MotionEvent ev;
    for (;;)
    {
        if (cfg_.motion->events().receive(ev, portMAX_DELAY)) on_motion_event(ev);
    }
}

bool App::stream_source_entry(void *ctx, uint32_t *stream_id, uint32_t *pos_ms)
{
    App *self = static_cast<App *>(ctx);
    MotionState ms;
    if (!self->cfg_.motion || self->cfg_.motion->get_state(&ms) != ESP_OK || !ms.streaming) return false;
    *stream_id = ms.stream_id;
    *pos_ms = ms.stream_pos_ms;
    return true;
}

void App::audio_start_entry(void *arg)
{
    App *self = static_cast<App *>(arg);
    if (self->cfg_.audio && self->pending_audio_[0]) self->cfg_.audio->play_wav(self->pending_audio_);
}

void App::marks_entry(void *arg)
{
    static_cast<App *>(arg)->log_stack_marks();
}

void App::log_stack_marks() const
{
    ESP_LOGI(TAG, "stack free min: %s %u B of %u, %s %u B of %u", state_task_.name(),
             (unsigned)state_task_.stack_free_min(), (unsigned)state_task_.stack_size(), event_task_.name(),
             (unsigned)event_task_.stack_free_min(), (unsigned)event_task_.stack_size());
    if (cfg_.motion) cfg_.motion->log_stack_marks();
    if (cfg_.link) cfg_.link->log_stack_marks();
    if (cfg_.display) cfg_.display->log_stack_marks();
    if (cfg_.audio) cfg_.audio->log_stack_marks();
    if (cfg_.camera) cfg_.camera->log_stack_marks();
    if (cfg_.imu) cfg_.imu->log_stack_marks();
}

// ------------------------------------------------------------------ commands

void App::send_calib_report(LinkVia via)
{
    motion_calib_t cal;
    if (!cfg_.motion || cfg_.motion->calib_get(&cal) != ESP_OK) return;
    zlink_calib_report_t r;
    for (int i = 0; i < ZLINK_N_JOINTS; i++)
    {
        r.joints[i].zero_ticks = cal.j[i].zero_ticks;
        r.joints[i].sign = cal.j[i].sign;
        r.joints[i].ticks_per_rev = cal.j[i].ticks_per_rev;
    }
    uint8_t p[5 * ZLINK_N_JOINTS];
    uint16_t len;
    if (zlink_pack_calib_report(&r, p, sizeof(p), &len) == ZLINK_OK) send(via, ZLINK_CALIB_REPORT, p, len);
}

esp_err_t App::cmd_play_file(const zlink_cmd_t *cmd)
{
    char rel[64];
    if (zlink_cmd_play_file_path(cmd, rel, sizeof(rel)) != ZLINK_OK) return ESP_ERR_INVALID_ARG;
    return play_file(rel);
}

esp_err_t App::move_to(const float *q, uint16_t move_ms)
{
    if (!cfg_.motion || !q) return ESP_ERR_NOT_SUPPORTED;
    if (!app_sm_can_move(state_.load())) return ESP_ERR_INVALID_STATE;
    sm(APP_EV_HOLD);
    return cfg_.motion->set_targets(0, (uint16_t)((1u << MOTION_N) - 1), move_ms, q);
}

esp_err_t App::go_home(uint16_t move_ms)
{
    if (!cfg_.motion) return ESP_ERR_NOT_SUPPORTED;
    if (!app_sm_can_move(state_.load())) return ESP_ERR_INVALID_STATE;
    sm(APP_EV_HOLD);
    return cfg_.motion->go_home(move_ms);
}

esp_err_t App::play_file(const char *rel)
{
    char path[96], audio_name[ZACT_AUDIO_LEN + 1];
    if (!rel || !cfg_.motion) return ESP_ERR_INVALID_ARG;
    if (!cfg_.storage || !cfg_.storage->is_mounted()) return ESP_ERR_NOT_FOUND;
    if (!app_sm_can_move(state_.load())) return ESP_ERR_INVALID_STATE;
    if (rel[0] == '/')
        snprintf(path, sizeof(path), "%s", rel);
    else
        snprintf(path, sizeof(path), "%s/%s", Storage::ROOT, rel);
    uint32_t audio_at;
    esp_err_t err = cfg_.motion->play_file(path, audio_name, sizeof(audio_name), &audio_at);
    if (err != ESP_OK) return err;
    sm(APP_EV_PLAY_FILE);
    if (audio_name[0] && cfg_.audio)
    { // companion audio lives next to the .zact
        char *slash = strrchr(path, '/');
        int dir_len = slash ? (int)(slash - path) : 0;
        esp_timer_stop(audio_start_timer_);
        snprintf(pending_audio_, sizeof(pending_audio_), "%.*s/%s", dir_len, path, audio_name);
        int64_t delay_us = ((int64_t)audio_at - (int64_t)Motion::now_ms()) * 1000;
        esp_timer_start_once(audio_start_timer_, delay_us > 0 ? (uint64_t)delay_us : 1);
    }
    return ESP_OK;
}

esp_err_t App::do_cmd(const zlink_cmd_t *cmd, LinkVia via)
{
    esp_err_t media = media_cmd(cmd); // MIC_STREAM, CAMERA_STREAM, SET_VOLUME, SET_BRIGHTNESS, SNAPSHOT
    if (media != ESP_ERR_NOT_FOUND) return media;
    if (!cfg_.motion) return ESP_ERR_NOT_SUPPORTED;
    switch (cmd->cmd)
    {
    case ZLINK_CMD_HOLD:
        if (cfg_.audio) cfg_.audio->stop();
        if (!sm(APP_EV_HOLD)) return ESP_ERR_INVALID_STATE;
        return cfg_.motion->hold();
    case ZLINK_CMD_ESTOP:
        if (cfg_.audio) cfg_.audio->stop();
        sm(APP_EV_ESTOP);
        return cfg_.motion->estop();
    case ZLINK_CMD_TORQUE_ON:
    {
        if (!cfg_.board_ok) return ESP_ERR_INVALID_STATE;
        esp_err_t err = cfg_.motion->torque_on();
        if (err == ESP_OK) sm(APP_EV_TORQUE_ON);
        return err;
    }
    case ZLINK_CMD_GO_HOME:
    {
        uint16_t ms;
        if (zlink_cmd_go_home_ms(cmd, &ms) != ZLINK_OK) return ESP_ERR_INVALID_ARG;
        if (!app_sm_can_move(state_.load())) return ESP_ERR_INVALID_STATE;
        sm(APP_EV_HOLD);
        return cfg_.motion->go_home(ms);
    }
    case ZLINK_CMD_PLAY_FILE:
        return cmd_play_file(cmd);
    case ZLINK_CMD_SET_RATE:
    {
        uint8_t hz;
        if (zlink_cmd_set_rate_hz(cmd, &hz) != ZLINK_OK || hz == 0 || hz > 100) return ESP_ERR_INVALID_ARG;
        state_hz_ = hz;
        return ESP_OK;
    }
    case ZLINK_CMD_CALIB_SET:
    {
        zlink_calib_set_t c;
        if (zlink_cmd_calib_set(cmd, &c) != ZLINK_OK) return ESP_ERR_INVALID_ARG;
        return cfg_.motion->calib_set(c.index, c.zero_ticks, c.sign, c.has_ticks_per_rev ? c.ticks_per_rev : 0);
    }
    case ZLINK_CMD_CALIB_GET:
        send_calib_report(via); // CALIB_REPORT first, then the ACK
        return ESP_OK;
    case ZLINK_CMD_CALIB_SAVE:
        return cfg_.motion->calib_save();
    default:
        return ESP_ERR_NOT_SUPPORTED;
    }
}

// ------------------------------------------------------------------ ZLink dispatch

void App::on_frame(const zlink_frame_t &frame, LinkVia via)
{
    const zlink_frame_t *f = &frame;
    uint8_t out[64];
    uint16_t len;
    RxScratch &rx = rx_[static_cast<int>(via)];
    if (cfg_.motion) cfg_.motion->keepalive();
    int ext_ack = -1;
    if (cfg_.ext && cfg_.ext->on_frame(frame, &ext_ack))
    {
        zlink_ack_t ack = {.seq_acked = f->seq, .status = (uint8_t)ext_ack};
        if (ext_ack >= 0 && zlink_pack_ack(&ack, out, sizeof(out), &len) == ZLINK_OK) send(via, ZLINK_ACK, out, len);
        return;
    }
    switch (f->type)
    {
    case ZLINK_HELLO:
    {
        zlink_hello_ack_t ack = {.proto_ver = ZLINK_VERSION,
                                 .n_joints = ZLINK_N_JOINTS,
                                 .fw_ver = (uint16_t)((CONFIG_ZANG_FW_VERSION & 0x3FFF) | ZLINK_FW_V11_BIT |
                                                      (cfg_.ext ? cfg_.ext->hello_flags() : 0))};
        strlcpy(ack.name, ROBOT_NAME, sizeof(ack.name));
        if (zlink_pack_hello_ack(&ack, out, sizeof(out), &len) == ZLINK_OK) send(via, ZLINK_HELLO_ACK, out, len);
        break;
    }
    case ZLINK_PING:
    {
        zlink_ping_t p;
        if (zlink_unpack_ping(f->payload, f->len, &p) != ZLINK_OK) break;
        zlink_pong_t pong = {.host_us = p.host_us, .robot_us = (uint32_t)esp_timer_get_time()};
        if (zlink_pack_pong(&pong, out, sizeof(out), &len) == ZLINK_OK) send(via, ZLINK_PONG, out, len);
        break;
    }
    case ZLINK_JOINT_TARGETS:
    {
        zlink_joint_targets_t t;
        if (zlink_unpack_joint_targets(f->payload, f->len, &t) != ZLINK_OK || !cfg_.motion) break;
        if (!app_sm_can_move(state_.load()))
        {
            static uint32_t last_warn = 0; // JOINT_TARGETS has no ACK: say why it is ignored (at most every 2 s)
            const uint32_t now = (uint32_t)(esp_timer_get_time() / 1000);
            if (now - last_warn > 2000)
            {
                ESP_LOGW(TAG, "JOINT_TARGETS ignored: state %d cannot move (torque off or ESTOP: send TORQUE_ON)",
                         (int)state_.load());
                last_warn = now;
            }
            break;
        }
        float q[ZLINK_N_JOINTS];
        q_from_cdeg(t.q_cdeg, q);
        if (cfg_.motion->set_targets(t.t_robot_ms, t.mask, t.move_ms, q) == ESP_OK) sm(APP_EV_HOLD);
        break;
    }
    case ZLINK_TRAJ_CHUNK:
    {
        if (zlink_unpack_traj_chunk(f->payload, f->len, &rx.chunk) != ZLINK_OK || !cfg_.motion) break;
        for (int k = 0; k < rx.chunk.n_frames; k++)
        {
            rx.dt[k] = rx.chunk.frames[k].dt_ms;
            q_from_cdeg(rx.chunk.frames[k].q_cdeg, rx.q[k]);
        }
        cfg_.motion->stream_push(rx.chunk.stream_id, rx.chunk.t0_ms, (motion_interp_t)rx.chunk.interp, rx.dt,
                                 (const float (*)[MOTION_N])rx.q, rx.chunk.n_frames);
        break;
    }
    case ZLINK_STREAM_START:
    {
        zlink_stream_start_t st;
        if (zlink_unpack_stream_start(f->payload, f->len, &st) != ZLINK_OK || !cfg_.motion) break;
        if (!app_sm_can_move(state_.load())) break;
        if (cfg_.motion->stream_start(st.stream_id, st.clock == ZLINK_CLOCK_AUDIO) == ESP_OK)
        {
            audio_stream_open_ = false;
            sm(APP_EV_STREAM_START);
        }
        break;
    }
    case ZLINK_STREAM_END:
    {
        zlink_stream_end_t e;
        if (zlink_unpack_stream_end(f->payload, f->len, &e) != ZLINK_OK) break;
        if (cfg_.motion) cfg_.motion->stream_end(e.stream_id);
        if (cfg_.audio && audio_stream_open_) cfg_.audio->stream_end(e.stream_id);
        break;
    }
    case ZLINK_AUDIO_CHUNK:
    {
        zlink_audio_chunk_t a;
        if (zlink_unpack_audio_chunk(f->payload, f->len, &a) != ZLINK_OK || !cfg_.audio) break;
        if (a.codec == ZLINK_CODEC_OPUS)
        {
            if (!opus_warned_) ESP_LOGW(TAG, "Opus audio not supported yet: send PCM16");
            opus_warned_ = true;
            break;
        }
        uint32_t rate = a.codec == ZLINK_CODEC_PCM16_24K ? 24000 : 16000;
        if (!audio_stream_open_ || audio_stream_id_ != a.stream_id)
        {
            if (cfg_.audio->stream_begin(a.stream_id, rate) != ESP_OK) break;
            audio_stream_open_ = true;
            audio_stream_id_ = a.stream_id;
        }
        cfg_.audio->stream_write(a.stream_id, a.sample_offset, (const int16_t *)a.data, a.n_data / 2);
        break;
    }
    case ZLINK_CMD:
    {
        zlink_cmd_t cmd;
        if (zlink_unpack_cmd(f->payload, f->len, &cmd) != ZLINK_OK) break;
        esp_err_t err = do_cmd(&cmd, via);
        if (err != ESP_OK) ESP_LOGW(TAG, "CMD %u failed: %s", cmd.cmd, esp_err_to_name(err));
        zlink_ack_t ack = {.seq_acked = f->seq, .status = err_to_status(err)};
        if (zlink_pack_ack(&ack, out, sizeof(out), &len) == ZLINK_OK) send(via, ZLINK_ACK, out, len);
        break;
    }
    default:
        on_media_frame(f, via, static_cast<int>(via)); // FACE_*, DISPLAY_*
        break;
    }
}

// ------------------------------------------------------------------ STATE publisher

void App::state_task_entry(void *arg)
{
    static_cast<App *>(arg)->state_task();
}

void App::state_task()
{
    TickType_t wake = xTaskGetTickCount();
    for (;;)
    {
        uint8_t hz = state_hz_ ? state_hz_.load() : 50;
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(1000 / hz));
        if (!cfg_.link->has_peer()) continue;
        publish_state();
    }
}

void App::publish_state()
{
    zlink_state_t st = {.t_robot_ms = (uint32_t)(esp_timer_get_time() / 1000)};
    if (cfg_.motion)
    {
        MotionState ms;
        cfg_.motion->get_state(&ms);
        for (int i = 0; i < ZLINK_N_JOINTS; i++)
        {
            st.q_meas_cdeg[i] = std::isnan(ms.q_meas[i]) ? ZLINK_CDEG_NA : zang_rad_to_cdeg(ms.q_meas[i]);
            st.q_cmd_cdeg[i] = zang_rad_to_cdeg(ms.q_cmd[i]);
        }
        if (ms.torque_on) st.flags |= ZLINK_STATE_TORQUE_ON;
        if (ms.streaming) st.flags |= ZLINK_STATE_STREAMING;
        if (ms.calibrated) st.flags |= ZLINK_STATE_CALIBRATED;
        if (ms.fault_servo_id) st.flags |= ZLINK_STATE_FAULT;
        st.fault_servo_id = ms.fault_servo_id;
        st.stream_buffered_ms = (uint16_t)ms.stream_buffered_ms;
        st.stream_pos_ms = ms.stream_pos_ms;
    }
    else
    {
        for (int i = 0; i < ZLINK_N_JOINTS; i++)
            st.q_meas_cdeg[i] = st.q_cmd_cdeg[i] = ZLINK_CDEG_NA;
    }
    if (state_.load() == APP_ESTOP) st.flags |= ZLINK_STATE_ESTOP;
    ImuState im;
    if (cfg_.imu && cfg_.imu->get(&im) == ESP_OK && im.valid)
    {
        for (int i = 0; i < 3; i++)
        {
            st.rpy_cdeg[i] = zang_rad_to_cdeg(im.rpy_rad[i]);
            st.gyro_ddps[i] = (int16_t)lroundf(im.gyro_dps[i] * 10.0f);
            st.acc_mg[i] = (int16_t)lroundf(im.acc_g[i] * 1000.0f);
        }
    }
    else
    { // no IMU on board v0.0.1
        for (int i = 0; i < 3; i++)
            st.rpy_cdeg[i] = st.gyro_ddps[i] = st.acc_mg[i] = ZLINK_CDEG_NA;
    }
    st.vbat_mv = cfg_.board ? cfg_.board->vbat_mv() : 0;
    st.display_mode = display_mode();
    st.emotion = emotion();
    uint8_t p[ZLINK_STATE_PAYLOAD_LEN];
    uint16_t len;
    if (zlink_pack_state(&st, p, sizeof(p), &len) == ZLINK_OK) send(LinkVia::UDP, ZLINK_STATE, p, len);
}

esp_err_t App::local_cmd(uint8_t code)
{
    zlink_cmd_t c = {};
    c.cmd = code;
    return do_cmd(&c, LinkVia::UDP);
}

esp_err_t App::init()
{
    const esp_timer_create_args_t ta = {.callback = audio_start_entry, .arg = this, .name = "audio_start"};
    ESP_RETURN_ON_ERROR(esp_timer_create(&ta, &audio_start_timer_), TAG, "timer");

    bool link_up = false;
    if (cfg_.link)
    {
        esp_err_t err = cfg_.link->init(this);
        if (err != ESP_OK) ESP_LOGE(TAG, "ZLink server failed: %s", esp_err_to_name(err));
        link_up = err == ESP_OK;
    }
    if (link_up) ESP_RETURN_ON_ERROR(state_task_.start(state_task_entry, this), TAG, "state task");
    if (cfg_.motion) ESP_RETURN_ON_ERROR(event_task_.start(event_task_entry, this), TAG, "event task");
    if (cfg_.display) cfg_.display->set_stream_source(stream_source_entry, this);
    media_init();
    sm(cfg_.board_ok ? APP_EV_BOOT_DONE : APP_EV_ESTOP);
    show_state(state_.load());
    // stack high-water marks: once now, and again after the robot has been running for a while
    log_stack_marks();
    const esp_timer_create_args_t mt = {.callback = marks_entry, .arg = this, .name = "stack_marks"};
    if (esp_timer_create(&mt, &marks_timer_) == ESP_OK) esp_timer_start_once(marks_timer_, 30ULL * 1000 * 1000);
    return ESP_OK;
}
