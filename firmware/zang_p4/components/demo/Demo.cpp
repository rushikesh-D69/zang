/* Demo.cpp - see Demo.hpp. */
#include "Demo.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include "cockpit.h"
#include "esp_check.h"
#include "esp_log.h"
#include "nvs.h"
#include "sdkconfig.h"

static const char *TAG = "demo";
static const char *NVS_NS = "zang_demo";

#ifndef CONFIG_ZANG_DEMO_STYLE
#define CONFIG_ZANG_DEMO_STYLE 0
#endif
#ifndef CONFIG_ZANG_DEMO_VOICE_DIR
#define CONFIG_ZANG_DEMO_VOICE_DIR "/sdcard/zang/demo"
#endif
#ifndef CONFIG_ZANG_DEMO_SHOW_DIR
#define CONFIG_ZANG_DEMO_SHOW_DIR "/sdcard/zang/show"
#endif
#ifndef CONFIG_ZANG_DEMO_SHOW_GAP_MS
#define CONFIG_ZANG_DEMO_SHOW_GAP_MS 700
#endif
#ifndef CONFIG_ZANG_DEMO_SHOW_EASE_MS
#define CONFIG_ZANG_DEMO_SHOW_EASE_MS 2500
#endif
#ifndef CONFIG_ZANG_DEMO_SHOW_STYLE
#define CONFIG_ZANG_DEMO_SHOW_STYLE "anime"
#endif

static_assert(DEMO_TICK_MS > 0 && DEMO_LEAD_MS >= DEMO_TICK_MS, "demo.json timing");
static_assert(DEMO_N_LINES <= 32, "missing_voice_ is a 32-bit mask");

esp_err_t Demo::init(App *app)
{
    app_ = app;
    ESP_RETURN_ON_ERROR(cmds_.init(), TAG, "queue");
    for (int i = 0; i < ROBOT_N_JOINTS; i++)
        home_[i] = robot_joints[i].home_rad;
    demo_engine_init(&eng_);
    // demo-only servo calibration + position windows (ai_stack/config/demo.json "calibration"), RAM only
    static motion_profile_joint_t profile[ROBOT_N_JOINTS];
    for (int i = 0; i < ROBOT_N_JOINTS; i++)
        profile[i] = {demo_calib[i].zero_ticks, demo_calib[i].sign, DEMO_CALIB_TICKS_PER_REV, demo_calib[i].lower_rad,
                      demo_calib[i].upper_rad};
    if (d_.motion)
    {
        const esp_err_t perr = d_.motion->set_profile(profile);
        if (perr != ESP_OK) ESP_LOGE(TAG, "demo calibration profile not applied: %s", esp_err_to_name(perr));
    }
    uint8_t style = CONFIG_ZANG_DEMO_STYLE % DEMO_N_STYLES;
    nvs_handle_t h;
    if (nvs_open(NVS_NS, NVS_READONLY, &h) == ESP_OK)
    {
        uint8_t v;
        if (nvs_get_u8(h, "style", &v) == ESP_OK && v < DEMO_N_STYLES) style = v;
        nvs_close(h);
    }
    style_ = style;
    if (d_.display)
    {
        ESP_RETURN_ON_ERROR(d_.display->set_renderer(render_entry, this), TAG, "renderer");
        d_.display->set_mode(DisplayMode::COCKPIT, 0);
    }
    ESP_RETURN_ON_ERROR(task_.start(task_entry, this), TAG, "task");
    ESP_LOGI(TAG, "demo build: %d routines, %d cockpit styles (now \"%s\"), %d voice lines in %s", DEMO_N_ROUTINES,
             DEMO_N_STYLES, demo_styles[style].title, DEMO_N_LINES, CONFIG_ZANG_DEMO_VOICE_DIR);
    return ESP_OK;
}

void Demo::log_stack_marks() const
{
    ESP_LOGI(TAG, "stack free min: %s %lu / %lu", task_.name(), (unsigned long)task_.stack_free_min(),
             (unsigned long)task_.stack_size());
}

// ------------------------------------------------------------------ ZLink (link tasks: decode, post, never block)

bool Demo::on_frame(const zlink_frame_t &f, int *ack)
{
    switch (f.type)
    {
    case ZLINK_DEMO:
    {
        zlink_demo_t m;
        if (zlink_unpack_demo(f.payload, f.len, &m) != ZLINK_OK)
        {
            *ack = 2; // invalid argument
            return true;
        }
        bool ok = true;
        switch (m.op)
        {
        case ZLINK_DEMO_STOP:
            ok = post(Op::STOP);
            break;
        case ZLINK_DEMO_PLAY:
            if (m.a >= DEMO_N_ROUTINES)
            {
                *ack = 2;
                return true;
            }
            if (!app_ || !app_->can_move())
            {
                *ack = 1; // invalid state: torque off or ESTOP latched
                return true;
            }
            ok = post(Op::PLAY, m.a, m.b);
            break;
        case ZLINK_DEMO_STYLE:
            if (m.a >= DEMO_N_STYLES)
            {
                *ack = 2;
                return true;
            }
            ok = post(Op::STYLE, m.a);
            break;
        case ZLINK_DEMO_SAY:
            if (m.a >= DEMO_N_LINES)
            {
                *ack = 2;
                return true;
            }
            ok = post(Op::SAY, m.a);
            break;
        case ZLINK_DEMO_GAIN:
            ok = post(Op::GAIN, m.a > 100 ? 100 : m.a);
            break;
        case ZLINK_DEMO_SHOW:
            if (!app_ || !app_->can_move())
            {
                *ack = 1;
                return true;
            }
            ok = post(Op::SHOW, m.a, m.b);
            break;
        }
        *ack = ok ? 0 : 5;
        return true;
    }
    case ZLINK_DISPLAY_MODE:
    {
        zlink_display_mode_msg_t dm;
        if (zlink_unpack_display_mode_msg(f.payload, f.len, &dm) != ZLINK_OK || dm.mode != ZLINK_DISPLAY_COCKPIT)
            return false; // the App handles every other mode
        if (dm.image_id != ZLINK_COCKPIT_KEEP_STYLE && dm.image_id < DEMO_N_STYLES)
            post(Op::STYLE, (uint8_t)dm.image_id);
        else if (d_.display)
            d_.display->set_mode(DisplayMode::COCKPIT, 0);
        *ack = -1; // DISPLAY_MODE is not acknowledged
        return true;
    }
    // the host takes the motion over: drop our routine (the App still handles the frame)
    case ZLINK_JOINT_TARGETS:
    case ZLINK_STREAM_START:
        if (active_ || show_on_) post(Op::HOST);
        return false;
    case ZLINK_CMD:
    {
        zlink_cmd_t c;
        if ((active_ || show_on_) && zlink_unpack_cmd(f.payload, f.len, &c) == ZLINK_OK &&
            (c.cmd == ZLINK_CMD_HOLD || c.cmd == ZLINK_CMD_ESTOP || c.cmd == ZLINK_CMD_GO_HOME ||
             c.cmd == ZLINK_CMD_PLAY_FILE || c.cmd == ZLINK_CMD_TORQUE_ON))
        {
            if (c.cmd == ZLINK_CMD_ESTOP)
                cmds_.send_front(Cmd{Op::HOST, 0, 0});
            else
                post(Op::HOST);
        }
        return false;
    }
    default:
        return false;
    }
}

// ------------------------------------------------------------------ demo task

void Demo::task_entry(void *arg)
{
    static_cast<Demo *>(arg)->run();
}

void Demo::event(uint8_t what, uint8_t id)
{
    if (!app_) return;
    const uint8_t data[2] = {what, id};
    app_->emit_event(ZLINK_EV_DEMO, data, sizeof(data));
}

void Demo::say(uint8_t line)
{
    if (!d_.audio || line >= DEMO_N_LINES) return;
    char path[96];
    snprintf(path, sizeof(path), "%s/%s.wav", CONFIG_ZANG_DEMO_VOICE_DIR, demo_lines[line].name);
    esp_err_t err = d_.audio->play_wav(path);
    if (err == ESP_OK)
    {
        event(ZLINK_DEMO_EV_LINE, line);
    }
    else if (!(missing_voice_ & (1u << line)))
    {
        missing_voice_ |= 1u << line;
        ESP_LOGW(TAG, "voice line %s: %s (copy ai_stack out/sdcard/ to the SD card)", path, esp_err_to_name(err));
    }
}

void Demo::set_style(uint8_t style, bool persist)
{
    style_ = style;
    if (d_.display) d_.display->set_mode(DisplayMode::COCKPIT, 0);
    event(ZLINK_DEMO_EV_STYLE, style);
    if (!persist) return;
    nvs_handle_t h;
    if (nvs_open(NVS_NS, NVS_READWRITE, &h) == ESP_OK)
    {
        nvs_set_u8(h, "style", style);
        nvs_commit(h);
        nvs_close(h);
    }
}

bool Demo::stream_begin(uint32_t now)
{
    if (streaming_) return true;
    if (!d_.motion || !app_ || !app_->can_move()) return false;
    stream_id_ = 0xDE000000u | (++stream_seq_ & 0xFFFFFFu); // never collides with a studio stream id in practice
    stream_t0_ = now;
    if (d_.motion->stream_start(stream_id_, false) != ESP_OK) return false;
    app_->ext_stream_started();
    streaming_ = true;
    return true;
}

void Demo::stream_finish()
{
    if (streaming_ && d_.motion) d_.motion->stream_end(stream_id_); // plays out the queued keys, then HOLD
    streaming_ = false;
}

void Demo::push_key(uint32_t now)
{
    float q[1][MOTION_N];
    demo_channels_to_q(eng_.cur, home_, q[0], ROBOT_N_JOINTS);
    const uint16_t dt[1] = {DEMO_TICK_MS};
    const uint32_t t_key = (now - stream_t0_) + DEMO_LEAD_MS; // stream clock = robot ms since stream_begin
    if (d_.motion->stream_push(stream_id_, t_key - DEMO_TICK_MS, MOTION_INTERP_LINEAR, dt, q, 1) != ESP_OK)
    {
        streaming_ = false; // somebody else owns the motion now (ESTOP, host stream): stop quietly
        pl_on_ = false;
        demo_engine_init(&eng_);
        event(ZLINK_DEMO_EV_STOPPED, 0);
    }
}

void Demo::handle(const Cmd &c, uint32_t now)
{
    switch (c.op)
    {
    case Op::SHOW:
        pl_on_ = false;
        if (!show_start(c.a == ZLINK_DEMO_SHOW_FIRST ? 0 : c.a, (c.b & ZLINK_DEMO_ONCE) != 0, now))
            ESP_LOGW(TAG, "show: nothing to play (%s/show.txt on the SD card?)", CONFIG_ZANG_DEMO_SHOW_DIR);
        break;
    case Op::PLAY:
        show_stop(false);
        pl_on_ = false; // a host choice replaces the playlist
        mute_ = (c.b & ZLINK_DEMO_MUTE) != 0;
        play_routine(c.a, now);
        break;
    case Op::STOP:
        pl_on_ = false;
        show_stop(true);
        demo_engine_stop(&eng_, now);
        break;
    case Op::STYLE:
        set_style(c.a, true);
        break;
    case Op::SAY:
        say(c.a);
        break;
    case Op::GAIN:
        demo_engine_set_gain(&eng_, (float)c.a / 100.0f);
        break;
    case Op::HOST:
        pl_on_ = false;
        show_stop(false); // the host drives now: no ease home
        if (eng_.mode != DEMO_IDLE)
        {
            demo_engine_init(&eng_);
            event(ZLINK_DEMO_EV_STOPPED, 0);
        }
        streaming_ = false; // the host's command already replaced our stream
        break;
    }
}

// ------------------------------------------------------------------ playlist (demo task)

/** Start routine r (streams to Motion). False if the robot cannot move (torque off / ESTOP). */
bool Demo::play_routine(int r, uint32_t now)
{
    show_stop(false);
    if (!stream_begin(now))
    {
        ESP_LOGW(TAG, "play %s: torque is off (send TORQUE_ON first)", demo_routines[r].name);
        return false;
    }
    // first routine after rest: start the channels from the pose the robot actually holds
    if (eng_.mode == DEMO_IDLE && d_.motion)
    {
        MotionState ms;
        if (d_.motion->get_state(&ms) == ESP_OK) demo_q_to_channels(ms.q_cmd, home_, eng_.cur);
    }
    demo_engine_play(&eng_, r, now);
    event(ZLINK_DEMO_EV_STARTED, (uint8_t)r);
    ESP_LOGI(TAG, "routine %s", demo_routines[r].name);
    return true;
}

static int find_routine(const char *name)
{
    for (int i = 0; i < DEMO_N_ROUTINES; i++)
        if (strcmp(demo_routines[i].name, name) == 0) return i;
    return -1;
}

/** The starting sequence (sync_up), then the loop below forever. */
bool Demo::pl_start(uint32_t now)
{
    static const char *const LOOP[] = {"greet", "scan", "brace", "combat", "groove", "stand_down", "standby"};
    pl_n_ = 0;
    for (const char *n : LOOP)
    {
        const int r = find_routine(n);
        if (r >= 0 && pl_n_ < PL_MAX) pl_order_[pl_n_++] = (uint8_t)r;
    }
    const int first = find_routine("sync_up");
    if (first < 0 || pl_n_ == 0) return false;
    mute_ = false;
    pl_i_ = 0;
    pl_on_ = play_routine(first, now);
    return pl_on_;
}

/** The current routine is over (a one-shot finished, or a looping one played one pass): the next of the loop. */
void Demo::pl_next(uint32_t now)
{
    const int r = pl_order_[pl_i_];
    pl_i_ = (pl_i_ + 1) % pl_n_;
    if (!play_routine(r, now)) pl_on_ = false; // lost torque / ESTOP: the playlist ends, the host decides
}

// ------------------------------------------------------------------ show (demo task)

int Demo::show_load()
{
    char path[96];
    snprintf(path, sizeof(path), "%s/show.txt", CONFIG_ZANG_DEMO_SHOW_DIR);
    FILE *f = fopen(path, "r");
    show_n_ = 0;
    if (!f) return 0;
    char line[96];
    while (show_n_ < SHOW_MAX && fgets(line, sizeof(line), f))
    {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0] || line[0] == '#') continue;
        char *bar = strchr(line, '|');
        if (bar) *bar = 0;
        ShowItem &it = show_[show_n_];
        strlcpy(it.file, line, sizeof(it.file)); // longer names are cut (gen_show.py keeps them short)
        strlcpy(it.title, bar ? bar + 1 : line, sizeof(it.title));
        show_n_++;
    }
    fclose(f);
    ESP_LOGI(TAG, "show: %d movements in %s", show_n_, path);
    return show_n_;
}

bool Demo::show_start(int item, bool once, uint32_t now)
{
    if (show_load() == 0) return false;
    if (eng_.mode != DEMO_IDLE) // a built-in routine is running: drop it (the show starts from home anyway)
    {
        demo_engine_init(&eng_);
        stream_finish();
    }
    for (int i = 0; i < DEMO_N_STYLES; i++)
    {
        if (strcmp(demo_styles[i].name, CONFIG_ZANG_DEMO_SHOW_STYLE) == 0)
        {
            set_style((uint8_t)i, true);
            break;
        }
    }
    if (d_.display) d_.display->set_mode(DisplayMode::COCKPIT, 0);
    show_i_ = item % show_n_;
    show_once_ = once;
    show_playing_ = false;
    show_next_at_ = now;
    show_on_ = true;
    return true;
}

void Demo::show_stop(bool ease_home)
{
    if (!show_on_) return;
    show_on_ = false;
    show_item_ = -1;
    if (show_playing_ && ease_home && app_)
    {
        if (d_.audio) d_.audio->stop();
        app_->go_home(1200);
    }
    show_playing_ = false;
    event(ZLINK_DEMO_EV_STOPPED, 0);
}

void Demo::show_tick(uint32_t now)
{
    if (!show_on_) return;
    if (show_playing_)
    {
        MotionState ms;
        if (!d_.motion || d_.motion->get_state(&ms) != ESP_OK || ms.mode == MotionMode::PLAYBACK) return;
        // item finished (or ended by an ESTOP: the next start below then fails and stops the show)
        show_playing_ = false;
        show_item_ = -1;
        event(ZLINK_DEMO_EV_DONE, (uint8_t)show_i_);
        if (show_once_)
        {
            show_on_ = false;
            event(ZLINK_DEMO_EV_STOPPED, 0);
            return;
        }
        show_i_ = (show_i_ + 1) % show_n_;
        // slow ease home between two movements (a cubic-interpolated move), then the pause
        if (app_) app_->go_home(CONFIG_ZANG_DEMO_SHOW_EASE_MS);
        show_next_at_ = now + CONFIG_ZANG_DEMO_SHOW_EASE_MS + CONFIG_ZANG_DEMO_SHOW_GAP_MS;
        return;
    }
    if ((int32_t)(now - show_next_at_) < 0) return;
    char path[96];
    snprintf(path, sizeof(path), "%s/%s", CONFIG_ZANG_DEMO_SHOW_DIR, show_[show_i_].file);
    esp_err_t err = app_ ? app_->play_file(path) : ESP_ERR_INVALID_STATE;
    if (err != ESP_OK)
    {
        ESP_LOGW(TAG, "show: %s: %s (stopping the show)", path, esp_err_to_name(err));
        show_on_ = false;
        show_item_ = -1;
        event(ZLINK_DEMO_EV_STOPPED, 0);
        return;
    }
    show_playing_ = true;
    show_item_ = show_i_;
    if (d_.display && d_.display->mode() != DisplayMode::COCKPIT)
        d_.display->set_mode(DisplayMode::COCKPIT, 0);
    event(ZLINK_DEMO_EV_SHOW, (uint8_t)show_i_);
    ESP_LOGI(TAG, "show %d/%d: %s", show_i_ + 1, show_n_, show_[show_i_].title);
}

void Demo::run()
{
#if CONFIG_ZANG_DEMO_BOOT_GREETING
    vTaskDelay(pdMS_TO_TICKS(1500)); // let the SD card and the speaker settle
    say(DEMO_LINE_HELLO);
#endif
#if CONFIG_ZANG_DEMO_BOOT_CENTER
    boot_center();
#endif
#ifndef CONFIG_ZANG_DEMO_AUTOSTART_ROUTINE
#define CONFIG_ZANG_DEMO_AUTOSTART_ROUTINE 0
#endif
    // Autostart: always when asked for; also on virtual servos (no servo bus: nothing can move, so a living pilot at
    // power-up is safe and shows the display without a host).
    bool autostart = false;
#if CONFIG_ZANG_DEMO_AUTOSTART
    autostart = true;
#endif
#if CONFIG_ZANG_DEMO_AUTOSTART_VIRTUAL
    if (d_.motion && !d_.motion->has_servos()) autostart = true;
#endif
    if (autostart)
    {
        vTaskDelay(pdMS_TO_TICKS(CONFIG_ZANG_DEMO_AUTOSTART_DELAY_MS));
        if (app_ && app_->local_cmd(ZLINK_CMD_TORQUE_ON) == ESP_OK)
        {
            if (!show_start(0, false, Motion::now_ms())) // no show on the SD card: the built-in routines
            {
#if CONFIG_ZANG_DEMO_PLAYLIST
                if (!pl_start(Motion::now_ms()))
#endif
                    post(Op::PLAY, CONFIG_ZANG_DEMO_AUTOSTART_ROUTINE % DEMO_N_ROUTINES, 0);
            }
        }
        else
            ESP_LOGW(TAG, "autostart: torque on failed (ESTOP / servo bus?)");
    }
    TickType_t wake = xTaskGetTickCount();
    for (;;)
    {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(DEMO_TICK_MS));
        const uint32_t now = Motion::now_ms();
        Cmd c;
        while (cmds_.receive(c, 0))
            handle(c, now);
        uint8_t cues[DEMO_MAX_CUES_PER_TICK];
        int n = 0;
        const int routine = eng_.routine;
        const unsigned ev = demo_engine_tick(&eng_, now, cues, DEMO_MAX_CUES_PER_TICK, &n);
        if (!mute_)
            for (int i = 0; i < n; i++)
                say(cues[i]);
        if (ev & DEMO_EV_DONE)
        {
            event(ZLINK_DEMO_EV_DONE, (uint8_t)routine);
            if (pl_on_)
                pl_next(now); // blends from the current pose into the next routine
            else
                demo_engine_stop(&eng_, now); // one-shot finished: ease home
        }
        else if (pl_on_ && eng_.mode == DEMO_PLAY && routine >= 0 && demo_routines[routine].loop &&
                 (int32_t)(now - eng_.t0) >= (int32_t)demo_routines[routine].duration_ms)
        {
            event(ZLINK_DEMO_EV_DONE, (uint8_t)routine); // a looping routine: one pass is enough
            pl_next(now);
        }
        if (streaming_ && eng_.mode != DEMO_IDLE) push_key(now);
        if (ev & DEMO_EV_STOPPED)
        {
            if (streaming_) push_key(now); // the exact home pose as the last key
            stream_finish();
            event(ZLINK_DEMO_EV_STOPPED, 0);
        }
        show_tick(now);
        // (stream_push feeds the motion watchdog for our own stream only: a silent host stream still trips it)
        routine_ = eng_.routine;
        active_ = eng_.mode != DEMO_IDLE;
    }
}

// ------------------------------------------------------------------ boot centering (demo task, before the loop)

/** Torque on, then one slow move of every servo to the middle of its demo window (demo.json calibration). */
void Demo::boot_center()
{
#if CONFIG_ZANG_DEMO_BOOT_CENTER
    vTaskDelay(pdMS_TO_TICKS(CONFIG_ZANG_DEMO_BOOT_CENTER_DELAY_MS));
    if (!app_ || !d_.motion) return;
    const esp_err_t err = app_->local_cmd(ZLINK_CMD_TORQUE_ON);
    if (err != ESP_OK)
    {
        ESP_LOGW(TAG, "boot centering skipped: torque on failed (%s: a servo not answering? see above)", esp_err_to_name(err));
        return;
    }
    float mid[ROBOT_N_JOINTS];
    for (int i = 0; i < ROBOT_N_JOINTS; i++)
        mid[i] = 0.5f * (demo_calib[i].lower_rad + demo_calib[i].upper_rad);
    const esp_err_t m = app_->move_to(mid, CONFIG_ZANG_DEMO_BOOT_CENTER_MS);
    ESP_LOGI(TAG, "boot centering: every servo to the middle of its window over %d ms (%s)", CONFIG_ZANG_DEMO_BOOT_CENTER_MS,
             esp_err_to_name(m));
#endif
}

// ------------------------------------------------------------------ cockpit renderer (display task)

void Demo::render_entry(canvas_t *c, uint32_t now_ms, void *ctx)
{
    static_cast<Demo *>(ctx)->render(c, now_ms);
}

void Demo::render(canvas_t *c, uint32_t now_ms)
{
    cockpit_in_t in = {};
    MotionState ms;
    if (d_.motion && d_.motion->get_state(&ms) == ESP_OK)
    {
        float ch[DEMO_N_CH];
        demo_q_to_channels(ms.q_cmd, home_, ch);
        in.yaw = ch[DEMO_CH_YAW], in.sway = ch[DEMO_CH_SWAY], in.bob = ch[DEMO_CH_BOB];
        static const int ARM_J[6] = {ROBOT_J_LEFT_SHOULDER_PITCH,  ROBOT_J_LEFT_SHOULDER_ROLL,  ROBOT_J_LEFT_ELBOW,
                                     ROBOT_J_RIGHT_SHOULDER_PITCH, ROBOT_J_RIGHT_SHOULDER_ROLL, ROBOT_J_RIGHT_ELBOW};
        for (int k = 0; k < 6; k++)
            in.arm[k] = ms.q_cmd[ARM_J[k]] - home_[ARM_J[k]];
        if (ms.torque_on) in.flags |= COCKPIT_F_TORQUE;
    }
    if (d_.audio && d_.audio->is_playing()) in.voice = sqrtf((float)d_.audio->level() / 255.0f);
    in.t_ms = now_ms;
    if (app_ && app_->estopped()) in.flags |= COCKPIT_F_ESTOP;
    if (app_ && app_->host_linked()) in.flags |= COCKPIT_F_LINK;
    const int r = routine_.load(), si = show_item_.load();
    if (si >= 0 && si < show_n_)
    {
        in.flags |= COCKPIT_F_PLAYING;
        in.label = show_[si].title;
    }
    else if (r >= 0 && r < DEMO_N_ROUTINES)
    {
        in.flags |= COCKPIT_F_PLAYING;
        in.label = demo_routines[r].title;
    }
    else
    {
        in.label = "ZANG";
    }
    cockpit_render(c, &demo_styles[style_.load() % DEMO_N_STYLES], &in);
}
