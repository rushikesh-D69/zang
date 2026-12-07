/*
 * Motion.cpp - real-time motion runtime. See Motion.hpp for the concurrency design.
 *
 * Rules kept in this file: the motion task (cycle(), execute(), drain_commands()) never takes a mutex, never reads a
 * file, never logs and never sends on the network; everything it needs arrives through a queue or an atomic, and
 * everything it tells others leaves through events_ or the SeqLock snapshot.
 */
#include "Motion.hpp"

#include <cmath>
#include <cstring>
#include "esp_attr.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_task_wdt.h"
#include "nvs.h"
#include "sdkconfig.h"

static const char *TAG = "motion";

namespace
{
constexpr int PERIOD_MS = CONFIG_ZANG_MOTION_PERIOD_MS;
constexpr int READ_FAIL_FAULT = 5; // consecutive failed reads before a servo is reported as faulty
constexpr int FILE_BATCH = 16;     // .zact frames moved into the trajectory per cycle at most
constexpr uint32_t CALIB_VERSION = 1;
const char *CALIB_NS = "zang_calib";
const char *CALIB_KEY = "table";
#ifdef CONFIG_ZANG_MOTION_ALLOW_UNCALIBRATED
constexpr bool ALLOW_UNCALIBRATED = true;
#else
constexpr bool ALLOW_UNCALIBRATED = false;
#endif

struct CalibBlob
{
    uint16_t version;
    uint16_t n_joints;
    char robot_sha[16]; // first 16 hex chars of ROBOT_JOINTS_SOURCE_SHA256 when saved (informational)
    motion_calib_joint_t j[MOTION_N];
};
} // namespace

// ------------------------------------------------------------------ calibration storage (NVS)

esp_err_t Motion::calib_load(motion_calib_t *c)
{
    motion_calib_defaults(c);
    nvs_handle_t h;
    esp_err_t err = nvs_open(CALIB_NS, NVS_READONLY, &h);
    if (err != ESP_OK) return err; // ESP_ERR_NVS_NOT_FOUND on a fresh robot
    CalibBlob blob;
    size_t len = sizeof(blob);
    err = nvs_get_blob(h, CALIB_KEY, &blob, &len);
    nvs_close(h);
    if (err != ESP_OK) return err;
    if (len != sizeof(blob) || blob.version != CALIB_VERSION || blob.n_joints != MOTION_N)
    {
        ESP_LOGW(TAG, "stored calibration has another layout (v%u, %u joints): ignored", blob.version, blob.n_joints);
        return ESP_ERR_INVALID_VERSION;
    }
    memcpy(c->j, blob.j, sizeof(c->j));
    c->from_nvs = true;
    if (strncmp(blob.robot_sha, ROBOT_JOINTS_SOURCE_SHA256, sizeof(blob.robot_sha)) != 0)
    {
        ESP_LOGW(TAG, "calibration was saved with another robot.json; check joint order/limits");
    }
    return ESP_OK;
}

esp_err_t Motion::calib_store(const motion_calib_t *c)
{
    CalibBlob blob = {};
    blob.version = CALIB_VERSION;
    blob.n_joints = MOTION_N;
    memcpy(blob.robot_sha, ROBOT_JOINTS_SOURCE_SHA256, sizeof(blob.robot_sha));
    memcpy(blob.j, c->j, sizeof(blob.j));
    nvs_handle_t h;
    ESP_RETURN_ON_ERROR(nvs_open(CALIB_NS, NVS_READWRITE, &h), TAG, "open");
    esp_err_t err = nvs_set_blob(h, CALIB_KEY, &blob, sizeof(blob));
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err;
}

motion_calib_t Motion::calib_copy() const
{
    motion_calib_t c;
    portENTER_CRITICAL(&calib_mux_);
    c = calib_;
    portEXIT_CRITICAL(&calib_mux_);
    return c;
}

// ------------------------------------------------------------------ timer, tasks, init

bool IRAM_ATTR Motion::on_tick(gptimer_handle_t timer, const gptimer_alarm_event_data_t *e, void *ctx)
{
    BaseType_t woken = pdFALSE;
    xTaskNotifyFromISR(static_cast<Motion *>(ctx)->task_handle_, TICK_BIT, eSetBits, &woken);
    return woken == pdTRUE;
}

void Motion::tick_entry(void *arg) // esp_timer fallback (task context)
{
    xTaskNotify(static_cast<Motion *>(arg)->task_handle_, TICK_BIT, eSetBits);
}

void Motion::doorbell(void *ctx)
{
    Motion *self = static_cast<Motion *>(ctx);
    if (self->task_handle_) xTaskNotify(self->task_handle_, CMD_BIT, eSetBits);
}

esp_err_t Motion::start_timer()
{
    gptimer_config_t cfg = {};
    cfg.clk_src = GPTIMER_CLK_SRC_DEFAULT;
    cfg.direction = GPTIMER_COUNT_UP;
    cfg.resolution_hz = 1000000;
    esp_err_t err = gptimer_new_timer(&cfg, &timer_);
    if (err == ESP_OK)
    {
        gptimer_alarm_config_t alarm = {};
        alarm.alarm_count = (uint64_t)PERIOD_MS * 1000;
        alarm.flags.auto_reload_on_alarm = true;
        gptimer_event_callbacks_t cbs = {};
        cbs.on_alarm = on_tick;
        err = gptimer_set_alarm_action(timer_, &alarm);
        if (err == ESP_OK) err = gptimer_register_event_callbacks(timer_, &cbs, this);
        if (err == ESP_OK) err = gptimer_enable(timer_);
        if (err == ESP_OK) err = gptimer_start(timer_);
        if (err == ESP_OK)
        {
            ESP_LOGI(TAG, "control clock: gptimer %d ms", PERIOD_MS);
            return ESP_OK;
        }
        gptimer_del_timer(timer_);
        timer_ = nullptr;
    }
    ESP_LOGW(TAG, "gptimer unavailable (%s): using an esp_timer", esp_err_to_name(err));
    const esp_timer_create_args_t ta = {.callback = tick_entry, .arg = this, .name = "motion_tick"};
    ESP_RETURN_ON_ERROR(esp_timer_create(&ta, &fallback_timer_), TAG, "esp_timer");
    return esp_timer_start_periodic(fallback_timer_, (uint64_t)PERIOD_MS * 1000);
}

esp_err_t Motion::init()
{
    ESP_RETURN_ON_ERROR(commands_.init(), TAG, "command queue");
    ESP_RETURN_ON_ERROR(stream_q_.init(), TAG, "stream queue");
    ESP_RETURN_ON_ERROR(file_q_.init(), TAG, "file queue");
    ESP_RETURN_ON_ERROR(feeder_q_.init(), TAG, "feeder queue");
    ESP_RETURN_ON_ERROR(events_.init(), TAG, "event queue");
    commands_.set_doorbell(doorbell, this);

    esp_err_t err = calib_load(&calib_);
    if (err != ESP_OK)
        ESP_LOGW(TAG, "no stored calibration (%s): using defaults, robot UNCALIBRATED", esp_err_to_name(err));
    float home[MOTION_N];
    for (int i = 0; i < MOTION_N; i++)
    {
        home[i] = robot_joints[i].home_rad;
        q_meas_[i] = NAN;
    }
    memcpy(q_cmd_, home, sizeof(home));
    memcpy(q_hold_, home, sizeof(home));
    motion_limiter_reset(&lim_, home);
    motion_traj_reset(&traj_, 0, home, MOTION_INTERP_CUBIC);
    mode_ = MotionMode::OFF;
    keepalive();
    publish(now_ms64());

    ESP_RETURN_ON_ERROR(task_.start(task_entry, this), TAG, "motion task");
    task_handle_ = task_.handle();
    ESP_RETURN_ON_ERROR(feeder_task_.start(feeder_entry, this), TAG, "file task");
    ESP_RETURN_ON_ERROR(start_timer(), TAG, "timer");
    ESP_LOGI(TAG, "started: %d joints, %d ms period, bus %s, calibrated=%d", MOTION_N, PERIOD_MS,
             bus_ ? "yes" : "NONE (no hardware)", calib_.from_nvs);
    return ESP_OK;
}

void Motion::log_stack_marks() const
{
    ESP_LOGI(TAG, "stack free min: %s %u B of %u, %s %u B of %u", task_.name(), (unsigned)task_.stack_free_min(),
             (unsigned)task_.stack_size(), feeder_task_.name(), (unsigned)feeder_task_.stack_free_min(),
             (unsigned)feeder_task_.stack_size());
}

void Motion::task_entry(void *arg)
{
    static_cast<Motion *>(arg)->run();
}

void Motion::run()
{
    esp_task_wdt_add(nullptr); // a stalled control loop must reset the robot
    for (;;)
    {
        uint32_t bits = 0;
        xTaskNotifyWait(0, UINT32_MAX, &bits, pdMS_TO_TICKS(100));
        drain_commands();
        if (bits & TICK_BIT)
        {
            cycle();
            esp_task_wdt_reset(); // fed only by real control cycles: a dead timer trips the watchdog
        }
    }
}

// ------------------------------------------------------------------ the control cycle (motion task)

void Motion::emit(MotionEventKind kind, uint8_t arg)
{
    if (!events_.send({kind, arg}, 0)) dropped_events_.fetch_add(1, std::memory_order_relaxed);
}

int64_t Motion::robot_ms_from_u32(uint32_t t, int64_t now)
{ // expand a robot time (u32 ms since boot, as sent in ZLink) to the 64-bit robot clock near now
    int64_t base = now & ~(int64_t)0xFFFFFFFF;
    int64_t cand = base | t;
    if (cand - now > 0x80000000LL)
        cand -= 0x100000000LL;
    else if (now - cand > 0x80000000LL)
        cand += 0x100000000LL;
    return cand;
}

int64_t Motion::stream_now(int64_t now_wall) const
{
    uint32_t a;
    if (stream_audio_clock_ && clock_ && clock_(clock_ctx_, &a)) return (int64_t)a;
    return now_wall - stream_origin_ms_;
}

void Motion::stop_file()
{
    file_gen_.store(0); // the feeder task closes its file when it sees this
    cur_file_gen_ = 0;
    file_eof_ = false;
    file_q_.reset();
}

/** Enter HOLD at the current commanded pose (OFF if torque is off). */
void Motion::hold_now()
{
    stop_file();
    memcpy(q_hold_, q_cmd_, sizeof(q_hold_));
    mode_ = torque_on_ ? MotionMode::HOLD : MotionMode::OFF;
    stream_ending_ = false;
}

/** Move queued stream keys into the trajectory while it has room. */
void Motion::feed_stream(int64_t s_now)
{
    StreamItem it;
    while (motion_traj_room(&traj_) > 0 && stream_q_.receive(it, 0))
    {
        if (it.stream_id != stream_id_) continue; // a key of an older stream
        if (it.end)
        {
            stream_ending_ = true;
            continue;
        }
        traj_.interp = static_cast<motion_interp_t>(it.interp);
        if (s_now - (int64_t)it.t_ms > CONFIG_ZANG_MOTION_STALE_MS) continue; // stale key
        motion_traj_push(&traj_, it.t_ms, it.q);
    }
}

/** Move frames read by the feeder task into the trajectory (at most FILE_BATCH per cycle). */
void Motion::feed_file()
{
    FileItem it;
    for (int k = 0; k < FILE_BATCH && motion_traj_room(&traj_) > 0 && file_q_.receive(it, 0);)
    {
        if (it.gen != cur_file_gen_) continue; // frame of a file that was stopped
        if (it.eof)
        {
            file_eof_ = true;
            continue;
        }
        float q[MOTION_N];
        for (int i = 0; i < MOTION_N; i++)
            q[i] = (it.q_cdeg[i] == 0x7FFF) ? q_cmd_[i] : it.q_cdeg[i] * (3.14159265f / 18000.0f);
        motion_traj_push(&traj_, file_origin_ms_ + it.t_ms, q); // out-of-order frames are skipped by the codec
        k++;
    }
}

/** This cycle's target and mode transitions. Returns a bit mask of MotionEventKind to emit. */
uint32_t Motion::update_target(int64_t now, float target[MOTION_N])
{
    uint32_t events = 0;
    if (mode_ != MotionMode::STREAM && stream_q_.waiting()) stream_q_.reset(); // keys nobody wants
    switch (mode_)
    {
    case MotionMode::OFF:
    case MotionMode::HOLD:
        memcpy(target, q_hold_, sizeof(q_hold_));
        break;
    case MotionMode::TARGET:
        if (!motion_traj_sample(&traj_, now, target))
        {
            memcpy(q_hold_, target, sizeof(q_hold_));
            mode_ = MotionMode::HOLD;
            events |= 1u << static_cast<int>(MotionEventKind::TARGET_DONE);
        }
        break;
    case MotionMode::STREAM:
    {
        const int64_t s_now = stream_now(now);
        feed_stream(s_now);
        bool active = motion_traj_sample(&traj_, s_now, target);
        if ((uint32_t)(now_ms() - last_rx_ms_.load(std::memory_order_relaxed)) > CONFIG_ZANG_MOTION_WATCHDOG_MS)
        {
            hold_now();
            memcpy(q_hold_, target, sizeof(q_hold_));
            events |= 1u << static_cast<int>(MotionEventKind::WATCHDOG);
        }
        else if (!active && stream_ending_)
        {
            memcpy(q_hold_, target, sizeof(q_hold_));
            mode_ = MotionMode::HOLD;
            stream_ending_ = false;
            events |= 1u << static_cast<int>(MotionEventKind::STREAM_DONE);
        }
        break;
    }
    case MotionMode::PLAYBACK:
        feed_file();
        if (!motion_traj_sample(&traj_, now, target) && file_eof_)
        {
            memcpy(q_hold_, target, sizeof(q_hold_));
            stop_file();
            mode_ = MotionMode::HOLD;
            events |= 1u << static_cast<int>(MotionEventKind::FILE_DONE);
        }
        break;
    }
    return events;
}

void Motion::publish(int64_t now)
{
    MotionState s = {};
    s.mode = mode_;
    s.torque_on = torque_on_;
    portENTER_CRITICAL(&calib_mux_);
    s.calibrated = calib_.from_nvs;
    portEXIT_CRITICAL(&calib_mux_);
    s.streaming = mode_ == MotionMode::STREAM;
    s.stream_id = stream_id_;
    if (s.streaming)
    {
        int64_t pos = stream_now(now);
        int64_t ahead = motion_traj_end_ms(&traj_) - pos;
        s.stream_pos_ms = pos < 0 ? 0 : (uint32_t)pos;
        s.stream_buffered_ms = ahead < 0 ? 0 : (ahead > 65535 ? 65535 : (uint32_t)ahead);
    }
    memcpy(s.q_cmd, q_cmd_, sizeof(s.q_cmd));
    memcpy(s.q_meas, q_meas_, sizeof(s.q_meas));
    s.fault_servo_id = fault_servo_id_;
    s.limit_hits = limit_hits_;
    state_.write(s);
}

void Motion::cycle()
{
    const int64_t now = now_ms64();
    float target[MOTION_N], q[MOTION_N];
    uint16_t ticks[MOTION_N];
    uint8_t ids[MOTION_N];

    const uint32_t events = update_target(now, target);
    const bool torque = torque_on_;
    if (motion_limiter_step(&lim_, target, PERIOD_MS / 1000.0f, q)) limit_hits_++;
    memcpy(q_cmd_, q, sizeof(q));
    const motion_calib_t calib = calib_copy();
    for (int i = 0; i < MOTION_N; i++)
    {
        ticks[i] = motion_calib_to_ticks(&calib.j[i], q[i], nullptr);
        ids[i] = robot_joints[i].servo_id;
    }
    for (int ev = 0; ev < 8; ev++)
    {
        if (events & (1u << ev)) emit(static_cast<MotionEventKind>(ev));
    }
    publish(now);
    if (!bus_) return;

    if (torque && board_.estop_pressed())
    {
        torque_on_ = false;
        hold_now();
        bus_->torque(0xFE, false);
        board_.servo_power(false);
        emit(MotionEventKind::ESTOP);
        publish(now);
        return;
    }
    if (torque) bus_->set_goals(ids, ticks, PERIOD_MS, MOTION_N);

    for (int k = 0; k < CONFIG_ZANG_MOTION_READS_PER_CYCLE; k++)
    {
        const int i = read_idx_;
        read_idx_ = (read_idx_ + 1) % MOTION_N;
        // a servo that keeps failing (unwired / unpowered) is probed only 1 visit in 64: every failed read blocks
        // the control cycle for the whole reply timeout
        if (read_fail_[i] >= READ_FAIL_FAULT && (++read_skip_[i] & 0x3F)) continue;
        uint16_t pos;
        if (bus_->read_position(ids[i], &pos) == ESP_OK)
        {
            q_meas_[i] = motion_calib_to_rad(&calib.j[i], pos);
            read_fail_[i] = 0;
        }
        else if (read_fail_[i] < 255 && ++read_fail_[i] == READ_FAIL_FAULT)
        {
            q_meas_[i] = NAN;
            if (!fault_servo_id_)
            {
                fault_servo_id_ = ids[i];
                emit(MotionEventKind::FAULT, ids[i]);
            }
        }
    }
    publish(now_ms64());
}

// ------------------------------------------------------------------ commands (motion task)

void Motion::drain_commands()
{
    RpcQueue<Command, 16>::Item it;
    bool any = false;
    while (commands_.poll(it, 0))
    {
        commands_.reply(it, execute(it.cmd));
        any = true;
    }
    if (any) publish(now_ms64()); // callers that waited see the new state at once
}

esp_err_t Motion::execute(const Command &c)
{
    const int64_t now = now_ms64();
    switch (c.op)
    {
    case Op::HOLD:
        hold_now();
        return ESP_OK;
    case Op::ESTOP:
    {
        torque_on_ = false;
        hold_now(); // -> OFF
        esp_err_t err = bus_ ? bus_->torque(0xFE, false) : ESP_OK;
        board_.servo_power(false);
        return err;
    }
    case Op::TORQUE_ON:
        stop_file();
        memcpy(q_cmd_, c.q, sizeof(q_cmd_));
        memcpy(q_hold_, c.q, sizeof(q_hold_));
        memcpy(q_meas_, c.q, sizeof(q_meas_));
        motion_limiter_reset(&lim_, c.q); // start exactly where the robot is: no jump
        torque_on_ = true;
        mode_ = MotionMode::HOLD;
        fault_servo_id_ = 0;
        return bus_ ? bus_->torque(0xFE, true) : ESP_OK;
    case Op::SET_TARGETS:
    {
        int64_t t_start = c.t_robot_ms ? robot_ms_from_u32(c.t_robot_ms, now) : now;
        if (now - t_start > CONFIG_ZANG_MOTION_STALE_MS) return ESP_ERR_INVALID_STATE; // stale
        if (t_start < now) t_start = now;
        if (!torque_on_) return ESP_ERR_INVALID_STATE;
        stop_file();
        float goal[MOTION_N];
        memcpy(goal, q_cmd_, sizeof(goal));
        for (int i = 0; i < MOTION_N; i++)
        {
            if (c.mask & (1u << i)) goal[i] = c.q[i];
        }
        motion_traj_reset(&traj_, now, q_cmd_, MOTION_INTERP_CUBIC);
        if (t_start > now) motion_traj_push(&traj_, t_start, q_cmd_); // wait, then move
        motion_traj_push(&traj_, t_start + (c.move_ms ? c.move_ms : 1), goal);
        mode_ = MotionMode::TARGET;
        return ESP_OK;
    }
    case Op::STREAM_START:
        if (!torque_on_) return ESP_ERR_INVALID_STATE;
        stop_file();
        stream_q_.reset();
        stream_id_ = c.t_robot_ms;
        stream_audio_clock_ = c.audio_clock;
        stream_origin_ms_ = now;
        keepalive();
        stream_ending_ = false;
        motion_traj_reset(&traj_, stream_now(now), q_cmd_, MOTION_INTERP_CUBIC);
        mode_ = MotionMode::STREAM;
        return ESP_OK;
    case Op::SET_PROFILE:
    {
        if (torque_on_ || !c.profile) return ESP_ERR_INVALID_STATE;
        portENTER_CRITICAL(&calib_mux_);
        for (int i = 0; i < MOTION_N; i++)
        {
            calib_.j[i].zero_ticks = c.profile[i].zero_ticks;
            calib_.j[i].sign = c.profile[i].sign;
            calib_.j[i].ticks_per_rev = c.profile[i].ticks_per_rev;
        }
        calib_.from_nvs = true; // the profile is the calibration of this build
        portEXIT_CRITICAL(&calib_mux_);
        for (int i = 0; i < MOTION_N; i++)
        {
            lim_.lower[i] = c.profile[i].lower_rad;
            lim_.upper[i] = c.profile[i].upper_rad;
        }
        lim_.has_limits = true;
        profile_.store(c.profile);
        return ESP_OK;
    }
    case Op::FILE_START:
        if (!torque_on_) return ESP_ERR_INVALID_STATE;
        file_q_.reset();
        cur_file_gen_ = c.t_robot_ms;
        file_gen_.store(c.t_robot_ms);
        file_eof_ = false;
        file_origin_ms_ = c.origin_ms;
        motion_traj_reset(&traj_, now, q_cmd_, MOTION_INTERP_CUBIC);
        mode_ = MotionMode::PLAYBACK;
        return ESP_OK;
    }
    return ESP_ERR_NOT_SUPPORTED;
}

// ------------------------------------------------------------------ the .zact feeder (core 0, reads the SD card)

void Motion::feeder_entry(void *arg)
{
    static_cast<Motion *>(arg)->feeder_run();
}

void Motion::feeder_run()
{
    for (;;)
    {
        FeederJob job;
        if (feeder_q_.receive(job, portMAX_DELAY)) play_job(job);
    }
}

/** Read frames and queue them for the motion task; it blocks here (not in the motion task) when the SD is slow. */
void Motion::play_job(const FeederJob &job)
{
    uint8_t buf[ZACT_FRAME_SIZE(MOTION_N)];
    uint32_t left = job.header.n_frames;
    while (left > 0 && file_gen_.load() == job.gen)
    {
        if (fread(buf, 1, sizeof(buf), job.file) != sizeof(buf))
        {
            ESP_LOGW(TAG, "file truncated, %lu frames missing", (unsigned long)left);
            break;
        }
        FileItem it = {};
        it.gen = job.gen;
        zact_parse_frame(buf, sizeof(buf), &job.header, &it.t_ms, it.q_cdeg);
        while (file_gen_.load() == job.gen && !file_q_.send(it, pdMS_TO_TICKS(20)))
        {
        } // queue full: wait for room
        left--;
    }
    if (file_gen_.load() == job.gen)
    {
        FileItem eof = {};
        eof.gen = job.gen;
        eof.eof = true;
        while (file_gen_.load() == job.gen && !file_q_.send(eof, pdMS_TO_TICKS(20)))
        {
        }
    }
    fclose(job.file);
}

// ------------------------------------------------------------------ API (any task)

esp_err_t Motion::torque_on()
{
    if (!bus_)
    { // virtual servos: the loop runs and publishes the commanded pose, nothing is driven, so there is nothing to
      // calibrate
        ESP_LOGW(TAG, "torque on without a servo bus: virtual servos (commanded pose and display only, no motion)");
    }
    else if (!calib_copy().from_nvs && !ALLOW_UNCALIBRATED)
    {
        ESP_LOGE(TAG, "refusing torque: robot is not calibrated (CALIB_SET + CALIB_SAVE first)");
        return ESP_ERR_INVALID_STATE;
    }
    Command c = {};
    c.op = Op::TORQUE_ON;
    for (int i = 0; i < MOTION_N; i++)
        c.q[i] = robot_joints[i].home_rad;
    if (bus_)
    { // the servos are read here, on the caller's task: power up, wait for them to boot, read every pose
        const motion_calib_t calib = calib_copy();
        int unread = 0; // with a build profile (demo) an unread servo is an unknown pose: refuse below
        ESP_RETURN_ON_ERROR(board_.servo_power(true), TAG, "servo power");
        vTaskDelay(pdMS_TO_TICKS(50));
        for (int i = 0; i < MOTION_N; i++)
        {
            uint16_t pos;
            esp_err_t err = bus_->read_position(robot_joints[i].servo_id, &pos);
            if (err != ESP_OK)
            {
                if (ALLOW_UNCALIBRATED)
                {
                    ESP_LOGW(TAG, "cannot read %s (id %u): %s, using home pose (uncalibrated/bench mode)",
                             robot_joints[i].name, robot_joints[i].servo_id, esp_err_to_name(err));
                    c.q[i] = robot_joints[i].home_rad;
                    unread++;
                    continue;
                }
                ESP_LOGE(TAG, "torque on aborted: cannot read %s (id %u): %s", robot_joints[i].name,
                         robot_joints[i].servo_id, esp_err_to_name(err));
                board_.servo_power(false);
                return ESP_ERR_INVALID_RESPONSE;
            }
            c.q[i] = motion_calib_to_rad(&calib.j[i], pos);
        }
        // No range checks (demo, home-relative calibration): a servo that did not answer is told to hold home.
        if (unread) ESP_LOGW(TAG, "%d servo(s) did not answer: they are commanded to the home pose", unread);
    }
    return commands_.call(c);
}

esp_err_t Motion::set_profile(const motion_profile_joint_t p[MOTION_N])
{
    ESP_RETURN_ON_FALSE(p, ESP_ERR_INVALID_ARG, TAG, "null");
    Command c = {};
    c.op = Op::SET_PROFILE;
    c.profile = p;
    return commands_.call(c);
}

esp_err_t Motion::estop()
{
    esp_err_t perr = board_.servo_power(false); // cut the servo supply now, from this task
    Command c = {};
    c.op = Op::ESTOP;
    esp_err_t err = commands_.post(c, true); // the motion task turns torque off next (front of the queue)
    ESP_LOGW(TAG, "ESTOP: servo power off, torque off");
    return err != ESP_OK ? err : perr;
}

esp_err_t Motion::hold()
{
    Command c = {};
    c.op = Op::HOLD;
    return commands_.call(c);
}

esp_err_t Motion::set_targets(uint32_t t_robot_ms, uint16_t mask, uint16_t move_ms, const float q[MOTION_N])
{
    ESP_RETURN_ON_FALSE(q, ESP_ERR_INVALID_ARG, TAG, "null");
    Command c = {};
    c.op = Op::SET_TARGETS;
    c.t_robot_ms = t_robot_ms;
    c.mask = mask;
    c.move_ms = move_ms;
    memcpy(c.q, q, sizeof(c.q));
    return commands_.call(c);
}

esp_err_t Motion::go_home(uint16_t move_ms)
{
    float home[MOTION_N];
    for (int i = 0; i < MOTION_N; i++)
        home[i] = robot_joints[i].home_rad;
    return set_targets(0, (uint16_t)((1u << MOTION_N) - 1), move_ms, home);
}

esp_err_t Motion::stream_start(uint32_t stream_id, bool audio_clock)
{
    Command c = {};
    c.op = Op::STREAM_START;
    c.t_robot_ms = stream_id;
    c.audio_clock = audio_clock;
    return commands_.call(c);
}

esp_err_t Motion::stream_push(uint32_t stream_id, uint32_t t0_ms, motion_interp_t interp, const uint16_t *dt_ms,
                              const float (*q)[MOTION_N], size_t n)
{
    ESP_RETURN_ON_FALSE(dt_ms && q, ESP_ERR_INVALID_ARG, TAG, "null");
    MotionState s;
    state_.read(s);
    if (s.mode != MotionMode::STREAM || s.stream_id != stream_id) return ESP_ERR_INVALID_STATE;
    keepalive();
    StreamItem it = {};
    it.stream_id = stream_id;
    it.interp = static_cast<uint8_t>(interp);
    uint32_t t = t0_ms;
    for (size_t k = 0; k < n; k++)
    {
        t += dt_ms[k];
        it.t_ms = t;
        memcpy(it.q, q[k], sizeof(it.q));
        if (!stream_q_.send(it, 0)) return ESP_ERR_NO_MEM; // the host is sending faster than the robot plays
    }
    return ESP_OK;
}

esp_err_t Motion::stream_end(uint32_t stream_id)
{
    MotionState s;
    state_.read(s);
    if (s.mode != MotionMode::STREAM || s.stream_id != stream_id) return ESP_ERR_INVALID_STATE;
    StreamItem it = {};
    it.stream_id = stream_id;
    it.end = true; // goes through the key queue so it cannot overtake keys that were sent before it
    return stream_q_.send(it, 0) ? ESP_OK : ESP_ERR_NO_MEM;
}

esp_err_t Motion::play_file(const char *path, char *audio_name, size_t audio_cap, uint32_t *audio_start_ms)
{
    ESP_RETURN_ON_FALSE(path, ESP_ERR_INVALID_ARG, TAG, "null");
    FILE *f = fopen(path, "rb");
    ESP_RETURN_ON_FALSE(f, ESP_ERR_NOT_FOUND, TAG, "cannot open %s", path);
    uint8_t hb[ZACT_HEADER_SIZE];
    zact_header_t hdr;
    zact_status_t zs =
        fread(hb, 1, sizeof(hb), f) == sizeof(hb) ? zact_parse_header(hb, sizeof(hb), &hdr) : ZACT_ERR_SHORT;
    if (zs != ZACT_OK)
    {
        fclose(f);
        ESP_LOGE(TAG, "%s: bad .zact header (%d)", path, zs);
        return ESP_ERR_INVALID_ARG;
    }
    uint32_t gen = ++next_gen_; // tag of this file; the motion task makes it the current one
    if (gen == 0) gen = ++next_gen_;
    const int64_t now = now_ms64();
    Command c = {};
    c.op = Op::FILE_START;
    c.t_robot_ms = gen;
    c.origin_ms = now + CONFIG_ZANG_MOTION_FILE_LEAD_MS;
    esp_err_t err = commands_.call(c);
    if (err != ESP_OK)
    {
        fclose(f);
        return err;
    }
    if (!feeder_q_.send({f, hdr, gen}, 0))
    {
        fclose(f);
        hold();
        return ESP_ERR_NO_MEM;
    }
    if (audio_name && audio_cap) snprintf(audio_name, audio_cap, "%s", (hdr.flags & ZACT_FLAG_AUDIO) ? hdr.audio : "");
    if (audio_start_ms) *audio_start_ms = (uint32_t)(now + CONFIG_ZANG_MOTION_FILE_LEAD_MS);
    ESP_LOGI(TAG, "playing %s: %lu frames%s%s", path, (unsigned long)hdr.n_frames,
             (hdr.flags & ZACT_FLAG_AUDIO) ? ", audio " : "", (hdr.flags & ZACT_FLAG_AUDIO) ? hdr.audio : "");
    return ESP_OK;
}

esp_err_t Motion::get_state(MotionState *out) const
{
    ESP_RETURN_ON_FALSE(out, ESP_ERR_INVALID_ARG, TAG, "null");
    state_.read(*out);
    return ESP_OK;
}

esp_err_t Motion::calib_get(motion_calib_t *out) const
{
    ESP_RETURN_ON_FALSE(out, ESP_ERR_INVALID_ARG, TAG, "null");
    *out = calib_copy();
    return ESP_OK;
}

esp_err_t Motion::calib_set(uint8_t index, int16_t zero_ticks, int8_t sign, uint16_t ticks_per_rev)
{
    ESP_RETURN_ON_FALSE(index < MOTION_N && (sign == 1 || sign == -1), ESP_ERR_INVALID_ARG, TAG, "bad arg");
    MotionState s;
    state_.read(s);
    if (s.torque_on) return ESP_ERR_INVALID_STATE; // changing the mapping under torque would make the joint jump
    portENTER_CRITICAL(&calib_mux_);
    calib_.j[index].zero_ticks = zero_ticks;
    calib_.j[index].sign = sign;
    if (ticks_per_rev) calib_.j[index].ticks_per_rev = ticks_per_rev;
    portEXIT_CRITICAL(&calib_mux_);
    return ESP_OK;
}

esp_err_t Motion::calib_save()
{
    const motion_calib_t c = calib_copy();
    esp_err_t err = calib_store(&c); // a flash write: it stalls code running from flash for a few ms
    if (err == ESP_OK)
    {
        portENTER_CRITICAL(&calib_mux_);
        calib_.from_nvs = true;
        portEXIT_CRITICAL(&calib_mux_);
    }
    return err;
}
