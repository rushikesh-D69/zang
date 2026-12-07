/*
 * Demo.hpp - the demo build (CONFIG_ZANG_DEMO): the SD-card show (whole-body movements + voice lines, looped), the
 * built-in torso + pelvis routines, the cockpit display.
 *
 * The show (firmware/docs/ZLINK.md "Demo show on the SD card", made by ai_stack/tools/gen_show.py)
 *   - CONFIG_ZANG_DEMO_SHOW_DIR/show.txt lists <file>.zact|<title>; each item is played like CMD PLAY_FILE (motion +
 *     its .wav on the same clock), then the next one after CONFIG_ZANG_DEMO_SHOW_GAP_MS, in a loop. Every item starts
 *     and ends at home. Started at boot (autostart) and by ZLink DEMO SHOW; DEMO STOP or any host motion ends it.
 *   - The display shows the anime pilot (CONFIG_ZANG_DEMO_SHOW_STYLE), arms following the robot's arms, and the
 *     item title. Without show.txt the built-in routines below are used instead.
 *
 * The playlist (CONFIG_ZANG_DEMO_PLAYLIST, autostart): the starting sequence (sync_up: "neural link", torso and pelvis
 *   wake up), then greet, scan, brace, combat, groove, stand_down and standby, one pass each, forever. A looping routine
 *   plays one pass. Any ZLink DEMO PLAY / STOP / SHOW or host motion ends the playlist.
 *
 * What it does (built-in routines)
 *   - Runs the demo engine (demo_engine.c, routines from ai_stack/config/demo.json) and streams its pose to Motion
 *     LEAD ms ahead on the robot clock, exactly like a host stream (so the last-line limiter and the stream watchdog
 *     still apply). Only waist_yaw and the leg joints of the pelvis channels move; the arms hold home.
 *   - Speaks the routine's voice cues from the SD card (CONFIG_ZANG_DEMO_VOICE_DIR/<line>.wav, made by
 *     ai_stack/tools/gen_demo_voices.py) and on ZLink DEMO SAY.
 *   - Draws the cockpit (cockpit.c) as display mode 5. The pilot follows the COMMANDED pose, whoever commands it
 *     (a routine, a studio stream, the pose sliders), and the speaker envelope.
 *   - Claims ZLink DEMO (0x78) and DISPLAY_MODE 5 through App's extension hook; stops its routine as soon as the host
 *     sends motion of its own (targets, stream, file, hold, home, estop).
 *
 * Tasks: "demo" (core 0, 50 Hz). Frames arrive on the link tasks and are posted to it through a queue; the display
 * task calls the renderer, which only reads lock-free snapshots (Motion SeqLock, atomics here, Audio::level()).
 * Must be a static object (task stack).
 */
#pragma once

#include <atomic>
#include <cstdint>
#include "App.hpp"
#include "Audio.hpp"
#include "Display.hpp"
#include "Motion.hpp"
#include "StaticQueue.hpp"
#include "demo_engine.h"
#include "robot_joints.h"
#include "zang_tasks.h"

class Demo : public AppExtension
{
public:
    struct Deps
    {
        Motion *motion = nullptr;
        Audio *audio = nullptr;
        Display *display = nullptr;
    };

    explicit Demo(const Deps &d) : d_(d) {}
    Demo(const Demo &) = delete;
    Demo &operator=(const Demo &) = delete;

    /** Registers the cockpit renderer, restores the last style (NVS), starts the task. Call after App::init(). */
    esp_err_t init(App *app);
    void log_stack_marks() const;

    // AppExtension
    bool on_frame(const zlink_frame_t &f, int *ack) override;
    uint16_t hello_flags() const override { return ZLINK_FW_DEMO_BIT; }

private:
    enum class Op : uint8_t
    {
        PLAY,
        STOP,
        STYLE,
        SAY,
        GAIN,
        HOST, // the host took over the motion: drop the routine at once (no ease home: the host drives now)
        SHOW, // a = first item (ZLINK_DEMO_SHOW_FIRST = 0), b = flags (ZLINK_DEMO_ONCE)
    };
    static constexpr int SHOW_MAX = 32;
    struct ShowItem
    {
        char file[40];
        char title[24];
    };
    struct Cmd
    {
        Op op;
        uint8_t a, b;
    };

    static void task_entry(void *arg);
    static void render_entry(canvas_t *c, uint32_t now_ms, void *ctx);
    void run();
    void boot_center();
    void render(canvas_t *c, uint32_t now_ms);
    void handle(const Cmd &c, uint32_t now);
    void say(uint8_t line);
    void set_style(uint8_t style, bool persist);
    void event(uint8_t what, uint8_t id);
    bool stream_begin(uint32_t now);
    void stream_finish();
    void push_key(uint32_t now);
    bool post(Op op, uint8_t a = 0, uint8_t b = 0) { return cmds_.send(Cmd{op, a, b}); }
    // playlist (demo task): the starting sequence, then every routine in a loop
    bool play_routine(int r, uint32_t now);
    bool pl_start(uint32_t now);
    void pl_next(uint32_t now);
    // show (demo task)
    int show_load();
    bool show_start(int item, bool once, uint32_t now);
    void show_stop(bool ease_home);
    void show_tick(uint32_t now);

    Deps d_;
    App *app_ = nullptr;
    StaticQueue<Cmd, 16> cmds_;
    float home_[ROBOT_N_JOINTS] = {};

    // demo task only
    demo_engine_t eng_ = {};
    bool streaming_ = false, mute_ = false;
    uint32_t stream_id_ = 0, stream_t0_ = 0, stream_seq_ = 0;
    uint32_t missing_voice_ = 0; // bit per line already reported missing
    static constexpr int PL_MAX = 16;
    bool pl_on_ = false;
    int pl_i_ = 0, pl_n_ = 0;
    uint8_t pl_order_[PL_MAX] = {}; // routine ids of the loop (after the starting sequence)
    ShowItem show_[SHOW_MAX] = {};
    int show_n_ = 0, show_i_ = 0;
    bool show_once_ = false, show_playing_ = false;
    uint32_t show_next_at_ = 0;
    std::atomic<bool> show_on_{false};
    std::atomic<int> show_item_{-1}; // published for the renderer

    // published (renderer, link tasks)
    std::atomic<uint8_t> style_{0};
    std::atomic<int> routine_{-1};
    std::atomic<bool> active_{false};

    StaticTask<ZANG_TASK_DEMO> task_;
};
