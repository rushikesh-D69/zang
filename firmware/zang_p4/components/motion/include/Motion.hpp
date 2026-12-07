/*
 * Motion.hpp - the real-time motion runtime: one task on core 1, clocked by a hardware timer.
 *
 * Every cycle (CONFIG_ZANG_MOTION_PERIOD_MS): pick the target from the active mode (HOLD / TARGET / STREAM / FILE),
 * pass it through the last-line limiter (robot_joints.h limits), convert to servo ticks with the NVS calibration and
 * write the servo bus. All angles are MODEL joint angles in radians (ai_stack/config/robot.json frame).
 *
 * Concurrency (the motion task never waits for network, SD, display or a lock held by one of them):
 *   - a gptimer ISR notifies the task at the control rate (esp_timer periodic is the fallback)
 *   - control calls (torque, hold, targets, stream start, file start) go through a command queue and wait for the
 *     motion task to execute them (the caller waits, never the motion task)
 *   - stream keys and file frames arrive through queues the motion task only polls
 *   - the state for readers is a SeqLock snapshot, the audio clock is lock-free, events leave through a queue
 *   - .zact files are read by the "motion_file" task on core 0 and fed through a queue
 * The calibration table is configuration, not real-time data: it is guarded by a short spinlock.
 * The class holds task stacks and big buffers, so it must be a static object (internal RAM).
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include "RpcQueue.hpp"
#include "SeqLock.hpp"
#include "StaticQueue.hpp"
#include "driver/gptimer.h"
#include "esp_err.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "motion_math.h"
#include "Board.hpp"
#include "ServoBus.hpp"
#include "zang_tasks.h"

enum class MotionMode : uint8_t
{
    OFF = 0, // torque off (boot default, ESTOP)
    HOLD,
    TARGET,   // JOINT_TARGETS / GO_HOME
    STREAM,   // TRAJ_CHUNK stream
    PLAYBACK, // .zact playback
};

enum class MotionEventKind : uint8_t
{
    TARGET_DONE,
    STREAM_DONE, // STREAM_END received and all keys played
    FILE_DONE,
    WATCHDOG, // no host frame for CONFIG_ZANG_MOTION_WATCHDOG_MS while streaming -> HOLD
    FAULT,    // a servo stopped answering (MotionEvent::arg = its id)
    ESTOP,    // hardware ESTOP input pressed: torque already off
};

struct MotionEvent
{
    MotionEventKind kind;
    uint8_t arg;
};

struct MotionState
{
    MotionMode mode;
    bool torque_on;
    bool calibrated;
    bool streaming;
    uint32_t stream_id;
    uint32_t stream_pos_ms;      // playhead on the stream clock (0 if no stream)
    uint32_t stream_buffered_ms; // trajectory queued ahead of the playhead
    float q_cmd[MOTION_N];       // after the limiter
    float q_meas[MOTION_N];      // NAN = not read yet
    uint8_t fault_servo_id;      // 0 = none
    uint32_t limit_hits;         // targets clamped to position limits since boot
};

class Motion
{
public:
    /** Optional audio clock for ZLINK clock = 1 streams. Return false if no audio is playing. Must not block. */
    using AudioClock = bool (*)(void *ctx, uint32_t *ms);

    /** bus == nullptr runs the loop without hardware (twin-only / bring-up). */
    Motion(Board &board, ServoBus *bus, AudioClock clock, void *clock_ctx)
        : board_(board), bus_(bus), clock_(clock), clock_ctx_(clock_ctx)
    {
    }
    ~Motion() = default;
    Motion(const Motion &) = delete;
    Motion &operator=(const Motion &) = delete;

    /** Loads the calibration, creates the queues and the control timer, starts both tasks. */
    esp_err_t init();

    /** False = virtual servos (no bus): the loop and the commanded pose work, nothing is driven. */
    bool has_servos() const { return bus_ != nullptr; }

    /** Robot clock used by ZLink t_robot_ms (ms since boot, wraps after 49 days). */
    static uint32_t now_ms() { return (uint32_t)(esp_timer_get_time() / 1000); }

    esp_err_t torque_on(); // reads the pose, holds it, enables torque + servo power
    esp_err_t estop();     // servo power off now, torque off, latch OFF
    esp_err_t hold();      // stop any stream/file, hold the commanded pose
    esp_err_t go_home(uint16_t move_ms);
    /** Direct target: joints in mask move to q over move_ms, starting at t_robot_ms (0 = now). Unmasked hold. */
    esp_err_t set_targets(uint32_t t_robot_ms, uint16_t mask, uint16_t move_ms, const float q[MOTION_N]);

    esp_err_t stream_start(uint32_t stream_id, bool audio_clock);
    /** Keys at stream times t0_ms + cumulative dt_ms. Stale keys (older than STALE_MS) are dropped. Never blocks. */
    esp_err_t stream_push(uint32_t stream_id, uint32_t t0_ms, motion_interp_t interp, const uint16_t *dt_ms,
                          const float (*q)[MOTION_N], size_t n);
    esp_err_t stream_end(uint32_t stream_id);
    /** Any frame from the host feeds the watchdog. */
    void keepalive() { last_rx_ms_.store(now_ms(), std::memory_order_relaxed); }

    /**
     * Play a .zact file. *audio_name (optional) receives the companion audio file name ("" if none) and
     * *audio_start_ms the robot time at which frame 0 plays, so the app can start the audio in sync.
     */
    esp_err_t play_file(const char *path, char *audio_name, size_t audio_cap, uint32_t *audio_start_ms);

    /** Consistent snapshot of the last cycle. Safe from any task, never blocks the motion task. */
    esp_err_t get_state(MotionState *out) const;

    /** ticks_per_rev 0 = leave unchanged (ZLink CALIB_SET's optional trailing u16). Refused while torque is on. */
    esp_err_t calib_set(uint8_t index, int16_t zero_ticks, int8_t sign, uint16_t ticks_per_rev);
    esp_err_t calib_get(motion_calib_t *out) const;
    esp_err_t calib_save();
    /** Build-specific calibration + position windows (the demo's), RAM only, nothing is stored in NVS. Counts as
     *  calibrated. ESP_ERR_INVALID_STATE while torque is on. */
    esp_err_t set_profile(const motion_profile_joint_t p[MOTION_N]);

    /** Events for the app (blocking receive is fine there). Items are dropped, not blocked on, when it is full. */
    StaticQueue<MotionEvent, 16> &events() { return events_; }
    void log_stack_marks() const;

private:
    static constexpr uint32_t TICK_BIT = 1u << 0;
    static constexpr uint32_t CMD_BIT = 1u << 1;

    enum class Op : uint8_t
    {
        HOLD,
        ESTOP,
        TORQUE_ON,
        SET_TARGETS,
        STREAM_START,
        FILE_START,
        SET_PROFILE
    };
    struct Command
    {
        Op op;
        bool audio_clock;
        uint16_t mask, move_ms;
        uint32_t t_robot_ms; // SET_TARGETS: start time; STREAM_START: stream id; FILE_START: generation
        int64_t origin_ms;   // FILE_START: robot time of frame 0
        float q[MOTION_N];   // TORQUE_ON: measured pose; SET_TARGETS: goal
        const motion_profile_joint_t *profile; // SET_PROFILE (must outlive the call)
    };
    struct StreamItem
    {
        uint32_t stream_id, t_ms;
        bool end; // STREAM_END marker instead of a key
        uint8_t interp;
        float q[MOTION_N];
    };
    struct FileItem
    {
        uint32_t gen, t_ms;
        bool eof; // end of file marker (also sent after a truncated file)
        int16_t q_cdeg[MOTION_N];
    };
    struct FeederJob
    {
        FILE *file;
        zact_header_t header;
        uint32_t gen;
    };

    static bool on_tick(gptimer_handle_t timer, const gptimer_alarm_event_data_t *e, void *ctx);
    static void tick_entry(void *arg);
    static void task_entry(void *arg);
    static void feeder_entry(void *arg);
    static void doorbell(void *ctx);
    void run();
    void feeder_run();
    void play_job(const FeederJob &job);
    esp_err_t start_timer();

    // ---- motion task only
    void drain_commands();
    esp_err_t execute(const Command &c);
    void cycle();
    uint32_t update_target(int64_t now, float target[MOTION_N]);
    void feed_stream(int64_t s_now);
    void feed_file();
    void hold_now();
    void stop_file();
    int64_t stream_now(int64_t now_wall) const;
    void publish(int64_t now);
    void emit(MotionEventKind kind, uint8_t arg = 0);
    static int64_t robot_ms_from_u32(uint32_t t, int64_t now);
    static int64_t now_ms64() { return esp_timer_get_time() / 1000; }

    // ---- calibration (NVS + spinlock-guarded table)
    static esp_err_t calib_load(motion_calib_t *c);
    static esp_err_t calib_store(const motion_calib_t *c);
    motion_calib_t calib_copy() const;

    Board &board_;
    ServoBus *bus_;
    AudioClock clock_;
    void *clock_ctx_;
    TaskHandle_t task_handle_ = nullptr;
    gptimer_handle_t timer_ = nullptr;
    esp_timer_handle_t fallback_timer_ = nullptr;

    // owned by the motion task
    MotionMode mode_ = MotionMode::OFF;
    bool torque_on_ = false;
    motion_traj_t traj_ = {};
    motion_limiter_t lim_ = {};
    std::atomic<const motion_profile_joint_t *> profile_{nullptr}; // build profile (demo), static data
    float q_hold_[MOTION_N] = {};
    float q_cmd_[MOTION_N] = {};
    float q_meas_[MOTION_N] = {};
    uint8_t read_fail_[MOTION_N] = {};
    uint8_t read_skip_[MOTION_N] = {}; // visits since the last probe of a faulty servo
    uint8_t fault_servo_id_ = 0;
    uint32_t limit_hits_ = 0;
    int read_idx_ = 0;
    uint32_t stream_id_ = 0;
    bool stream_ending_ = false, stream_audio_clock_ = false;
    int64_t stream_origin_ms_ = 0;
    uint32_t cur_file_gen_ = 0;
    bool file_eof_ = false;
    int64_t file_origin_ms_ = 0;

    // shared
    RpcQueue<Command, 16> commands_;
    StaticQueue<StreamItem, 128> stream_q_;
    StaticQueue<FileItem, 64> file_q_;
    StaticQueue<FeederJob, 2> feeder_q_;
    StaticQueue<MotionEvent, 16> events_;
    SeqLock<MotionState> state_;
    std::atomic<uint32_t> last_rx_ms_{0};
    std::atomic<uint32_t> file_gen_{0}; // newest requested file generation; the feeder stops when it changes
    std::atomic<uint32_t> dropped_events_{0};
    std::atomic<uint32_t> next_gen_{0}; // generation tag of the next .zact file
    mutable portMUX_TYPE calib_mux_ = portMUX_INITIALIZER_UNLOCKED;
    motion_calib_t calib_ = {};

    StaticTask<ZANG_TASK_MOTION> task_;
    StaticTask<ZANG_TASK_MOTION_FILE> feeder_task_;
};
