# Zang firmware

Two ESP-IDF projects for **Zang board v0.0.1** (`docs/Zang v0.0.1 Schmeatics.pdf`):

| Project | Chip | Role |
|---|---|---|
| `zang_p4/` | ESP32-P4 | Main controller: 15 DS serial servos, TFT face, DVP camera, speaker + 2 PDM mics, SD card, ZLink to the AI stack |
| `zang_c2_hosted/` | ESP32-C2 (ESP8684) | Wi-Fi co-processor: ESP-Hosted slave over UART. The P4 sees normal `esp_wifi` and lwIP sockets |

Read these first:
- [docs/HARDWARE_REVIEW.md](docs/HARDWARE_REVIEW.md): schematic findings. **The servo bus needs a rework wire on
  v0.0.1.**
- [docs/PINOUT.md](docs/PINOUT.md): net → GPIO table and free pins.
- [docs/ZLINK.md](docs/ZLINK.md): the host ↔ robot protocol (canonical).
- [docs/CODING_STYLE.md](docs/CODING_STYLE.md): classes for modules, C for cores, FreeRTOS and DMA rules.
- [docs/ACCELERATORS.md](docs/ACCELERATORS.md): which P4 block does which job.
- [docs/datasheets/INDEX.md](docs/datasheets/INDEX.md): datasheets.

## Build, flash, test

ESP-IDF **v5.5.6** (installed under `~/.espressif`). Run one build at a time with `-j2`; the laptop has 15 GB of RAM.
`firmware/Makefile` sources the IDF environment itself. Run `make help` for every target.

```bash
cd firmware
make build               # P4 app + C2 co-processor (JOBS=2)
make p4-flash-monitor    # flash + serial monitor over USB-Serial-JTAG (PORT=/dev/ttyACM0)
make c2-flash            # see zang_c2_hosted/README.md
make test                # gen-check, then every host test (ZLink vectors, servo, limiter, faces, engine, media, PPA plan, MLP)
make format              # clang-format our sources (make format-check in CI); generated files are skipped
make gen                 # regenerate robot_joints / board pins / faces_lib from ai_stack/config
make stop                # free the serial ports (kills monitor / esptool / openocd)
```

Manual equivalent:

```bash
source ~/.espressif/tools/activate_idf_v5.5.6.sh

# P4 main firmware
cd firmware/zang_p4
idf.py set-target esp32p4          # first time only
idf.py build -- -j2
idf.py -p /dev/ttyACM0 flash monitor   # USB-Serial-JTAG on GPIO24/25

# C2 co-processor (see zang_c2_hosted/README.md for flashing)
cd ../zang_c2_hosted
idf.py set-target esp32c2
idf.py build -- -j2

# Host unit tests (plain gcc + ASan/UBSan, no IDF)
cd ../zang_p4/test_host
cmake -S . -B build && cmake --build build -j2 && ctest --test-dir build --output-on-failure
```

Wi-Fi credentials: `idf.py menuconfig` → *Zang network*. They can also be set at runtime in NVS (`Net::set_credentials`).
The robot advertises itself as `zang.local` with `_zlink._udp` on port 4210 and `_zlink._tcp` on port 4211.

## Demo build (`make demo`)

A separate image for shows, built from the same sources into its own build dirs (own sdkconfig), for **both chips**. The
default board is the **Quad Robot Front v0.0.1** ([docs/QUAD_FRONT.md](docs/QUAD_FRONT.md): schematic review, what differs
from the Zang board, JP1 header, bring-up); `BOARD=zang` builds for the humanoid main board instead.

```bash
make demo                                  # = demo-p4-build + demo-c2-build  (P4 into zang_p4/build_demo_quad/)
make demo-p4-flash-monitor PORT=/dev/ttyACM0
make demo BOARD=zang                       # the humanoid main board (build_demo_zang/)
make demo P4REV=3                          # for rev v3.x P4 chips; the default P4REV=1 is for rev v1.x (the Quad front's chip is v1.3)

# the C2 on the Quad front: its only pads (JP2) have no boot / reset lines, so the P4 holds it in download mode
make demo-p4-c2dl-flash                    # 1. P4 image that puts the C2 in ROM download mode
make demo-c2-flash C2_PORT=/dev/ttyUSB0    # 2. USB-UART adapter on JP2 (TX, RX, GND)
make demo-p4-flash                         # 3. the demo again
```

One build dir per board and chip revision: an sdkconfig keeps the values it was created with (pin table, chip revision, SD long
file names), so changing an overlay has no effect on an existing directory. The demo targets print a warning when a build dir
differs from its overlays (`tools/sdkconfig_stale.py`); `make demo-clean` removes the directories.

| | P4 demo (`zang_p4/sdkconfig.demo`) | C2 demo (`zang_c2_hosted/sdkconfig.defaults.zang_demo`) |
|---|---|---|
| What changes | `CONFIG_ZANG_DEMO` and the board overlay (`sdkconfig.board.quad` / `.zang`): the `demo` component runs, boots into the **pilot** display (mode 5), accepts ZLink **DEMO** (v1.3); soft-AP **ZANG-DEMO** / `zangdemo` (robot at 192.168.4.1, also joins a configured station SSID); hostname `zang-demo`; no LCD self-test | pins the soft-AP radio features the demo network needs; BT sharing off |

- **Motion: torso and pelvis only.** `waist_yaw` (yaw), hip roll against ankle roll (pelvis sway, feet stay flat) and
  hip + knee pitch from the leg IK table (pelvis bob). Arms hold home. The `demo` task streams the routine to
  `Motion` 120 ms ahead like a host stream, so the limiter and the stream watchdog still apply. Any host motion
  (targets, stream, hold, home, e-stop) ends the routine at once. PLAY needs torque on.
- **Display: 12 pilot styles, no overlays.** The chest TFT is a window that the audience looks *into*: `cockpit.c`
  draws the pilot seated inside, facing out (robot's left = viewer's right), following the *commanded* pose. Yaw turns
  the shoulders and the visor or eyes, sway leans the pilot, bob drops them in the seat, and the voice moves the mouth
  or chest light. Five sci-fi cockpit looks plus realistic, anime, comic, 8-bit, pencil sketch, portrait and clay toon.
  There are no gauges, weather or text; only the human, a calm background and a riveted bezel. E-STOP is the one
  overlay. About 1.3 ms per frame on a host with sanitizers. The style is kept in NVS.
- **Control over the USB cable.** The studio can connect to the robot over the same USB port that is used for flashing
  (`/dev/ttyACM0`), no Wi-Fi and no C2 needed: Device or Demo tab, **USB connect**. Same ZLink frames (ZLINK.md, "USB serial
  transport"). Close `idf.py monitor` first: only one program can hold the port.
- **Voice:** `/sdcard/zang/demo/<line>.wav` (16 kHz PCM16) from `ai_stack` `make demo-voices`; copy `ai_stack/out/sdcard/`
  to the SD card root. The robot says "hello" at boot (`CONFIG_ZANG_DEMO_BOOT_GREETING`).
- **Contract:** `ai_stack/config/demo.json` (routines, lines, styles; generated into `components/demo/demo_lib.c` by
  `tools/gen_demo.py`, part of `make gen` / `gen-check`) and ZLINK.md **v1.3**. The studio's **Demo** tab drives it.
- **Virtual servos.** With no servo bus (the Quad front has none) `Motion` runs without hardware: torque-on needs no
  calibration, the commanded pose and the display follow, nothing is driven. In that case the demo starts the standby
  routine at power-up (`CONFIG_ZANG_DEMO_AUTOSTART_VIRTUAL`), so the pilot is alive right after flashing; a studio
  connection takes over at once.
- `CONFIG_ZANG_DEMO_AUTOSTART` (off) makes a robot **with** servos torque on and start a routine at power-up without a
  host. Use it only on a stand.
- Tests: `test_host/demo_test.c` checks the engine against goldens from `ai_stack/zang_ai/demo.py`
  (`make demo-goldens` in ai_stack) and renders every style under ASan. PPM previews land in `test_host/build/`.

## Layout (`zang_p4/components/`)

One ESP-IDF component per module (`REQUIRES` lists what it really uses). **Modules** own hardware, tasks and state and
are **C++ classes** (Zing pattern: non-copyable, `init()` returns `esp_err_t`, static task entries call `run()`).
**Cores** are plain C with no IDF, compiled by `test_host/` and shared with the Python golden files. `app_main`
(`main/main.cpp`) builds every module as a function-local static and injects them; there are no file-scope mutable
globals. See [docs/CODING_STYLE.md](docs/CODING_STYLE.md).

| Component | Class (module) | Pure C cores (host-tested) | What it does |
|---|---|---|---|
| `zang_common` | | `zang_units.h` | `zang_tasks.h`: the **one** table of task names, stacks, priorities, cores, and `StaticTask<>`. `StaticQueue`, `RpcQueue` (command queue with a synchronous reply), `SeqLock` (snapshot for readers), `DmaBuffer` (cache-aligned buffer + `esp_cache_msync`). |
| `board` | `Board` | `board.h`, generated `board_pin_table.c` / `board_pins.h` | Pin table (Kconfig, defaults from the schematic, `tools/gen_board_pins.py`), validation and report, shared I2C bus, servo power switch, ESTOP input, battery ADC. |
| `robot_def` | | generated `robot_joints.c/.h` | Joint table from `ai_stack/config/robot.json` (`tools/gen_robot_joints.py`). |
| `servo_bus` | `ServoBus` | `ds_proto.c` (packet codec) | DS servo protocol over a half-duplex UART (open-drain TX, echo skipping, optional SYNC WRITE). |
| `zlink` | | `zlink.c` (ZLink v1.1 codec: frames, CRC, stream resync, every message) | Pure codec only. |
| `link_server` | `LinkServer` | | ZLink over UDP 4210 / TCP 4211 (lwIP) and the USB serial port (USB-Serial-JTAG, no Wi-Fi needed). Frames go to a `LinkListener` (the `App`). |
| `motion` | `Motion` | `motion_math.c` (calibration, limiter, interpolation, `.zact`), `policy_mlp.c` | Core-1 control loop clocked by a gptimer, command/stream/file queues, `.zact` feeder task, calibration in NVS. |
| `display` | `Display`, `FaceEngine`, `Ppa`, `JpegDecoder` | `face_sdf.c`, `face_engine.c`, `canvas.c`, `img_asm.c`, `ppa_plan.c`, generated `faces_lib.c` | SPI TFT (ST7789 / GC9A01 / ILI9341): framebuffer, face / image / text / camera preview / status modes. |
| `camera` | `Camera` | | OV2640 on the P4 DVP controller (XCLK 20 MHz from GPIO13, SCCB soft reset). Sensor JPEG, or YUV422 + hardware JPEG encoder (`ZANG_CAMERA_YUV_MODE`). |
| `audio` | `Audio` | `wav.c` | NS4168 on I2S + 2 PDM mics (PDM2PCM); WAV playback, host PCM streams, lock-free playback clock. |
| `storage` | `Storage` | | SD card on SDMMC slot 1 through the GPIO matrix, FAT at `/sdcard`. |
| `imu` | `Imu` | | Optional QMI8658 + complementary filter. **Off**: no IMU on v0.0.1. |
| `net` | `Net` | | Wi-Fi STA through ESP-Hosted (UART, 3 Mbaud), mDNS, `Net::c2_reset()`. Compile-time check that the Hosted pins match the board table. |
| `app` | `App` (`App.cpp`, `AppMedia.cpp`) | `app_sm.c` (state machine) | ZLink dispatcher, STATE publisher, motion events, face / display / image / camera / microphone messages. `AppExtension` hook for build profiles. |
| `demo` | `Demo` (demo build only) | `demo_engine.c` (routines, blend, cues, channel ↔ joint), `cockpit.c` (10 styles), generated `demo_lib.c` | Torso + pelvis routines streamed to `Motion`, voice cues from SD, cockpit display (mode 5), ZLink DEMO. |

## Tasks

Declared in `components/zang_common/include/zang_tasks.h`, created with `StaticTask<>` (TCB and stack are members of
the owning module, so the heap never fragments). Core 1 runs the motion loop only.

| Task | Module | Core | Prio | Stack | Clock / wake-up | Watchdog |
|---|---|---|---|---|---|---|
| `motion` | Motion | 1 | 22 | 6144 | gptimer ISR -> task notification, 20 ms (esp_timer if the gptimer fails); commands wake it too | subscribed |
| `imu` | Imu | 0 | 21 | 4096 | `vTaskDelayUntil`, `ZANG_IMU_RATE_HZ` (task exists only if the IMU is enabled) | |
| `audio_out` | Audio | 0 | 19 | 6144 | blocks on the I2S TX DMA | |
| `audio_in` | Audio | 0 | 18 | 4096 | blocks on the I2S RX DMA | |
| `zlink_udp` | LinkServer | 0 | 16 | 6144 | socket receive, 500 ms timeout | subscribed |
| `state_tx` | App | 0 | 14 | 4096 | `vTaskDelayUntil`, STATE rate (CMD SET_RATE) | |
| `demo` | Demo (demo build) | 0 | 13 | 4096 | `vTaskDelayUntil`, 20 ms (demo.json `timing.tick_ms`) | |
| `zlink_usb` | LinkServer | 0 | 15 | 6144 | USB-Serial-JTAG receive, 50 ms timeout | subscribed |
| `zlink_tcp` | LinkServer | 0 | 12 | 6144 | accept / receive | |
| `app_evt` | App | 0 | 10 | 4096 | blocks on the motion event queue | |
| `camera` | Camera | 0 | 8 | 6144 | DVP frame queue (ISR), commands polled every 20 ms | |
| `display` | Display | 0 | 6 | 6144 | command queue with a timeout up to the next frame (`ZANG_LCD_FPS`) | |
| `motion_file` | Motion | 0 | 5 | 4096 | blocks on the file job queue; reads `.zact` from the SD card | |

How tasks talk (no shared state behind a mutex where a queue or snapshot does the job):

| From -> to | Mechanism |
|---|---|
| any task -> motion | `RpcQueue` of commands (the caller waits for the result, never the motion task); stream keys through a queue the motion task polls |
| motion -> everybody | `SeqLock` snapshot (`get_state()`), `StaticQueue` of events to `app_evt`; the audio clock is read lock-free |
| any task -> display | `RpcQueue`: face and text messages are fire-and-forget; images and camera frames wait until the display task has used the caller's buffer |
| any task -> audio | `RpcQueue` for commands, a stream buffer for PCM, atomics for volume and clock |
| camera ISR -> camera task | queue of finished frames; configure / start / stop are commands executed on the camera task |
| SPI / PPA ISR -> display task | counting semaphore (line buffers), task notification (PPA done) |

The motion task never takes a mutex, reads a file, logs, or sends on the network. Boot logs the stack high-water mark
of every task, again 30 s later. Remaining mutexes are I/O resource locks (`ServoBus`, the link's socket writes, the
camera control state in `App`) and none of them is taken by the motion task.

## Accelerators

See [docs/ACCELERATORS.md](docs/ACCELERATORS.md) for the table of jobs and blocks. What the code does with them
(every block has a CPU fallback and is checked at boot; `Ppa::init` runs fill, copy, byte-swap and blend on a 32 x 32
picture and switches a block off with a warning if the result is wrong):

| Block | Used in | For |
|---|---|---|
| PPA SRM | `Display` | camera preview crop + scale + byte swap straight into the framebuffer; image fit (when the 1/16 scale step loses less than 10%, else the CPU scaler); framebuffer -> DMA line buffer copy of each dirty rectangle (2D-DMA); raw RGB565 byte swap |
| PPA FILL | `Display` | clears (background, bars) |
| PPA BLEND | `Display` | text / status overlay: glyphs as ARGB8888 over the filled background, then a byte-swapping SRM copy into the framebuffer |
| JPEG decoder | `JpegDecoder` | DISPLAY_IMAGE, camera preview |
| JPEG encoder | `Camera` | YUV422 frames -> JPEG (`ZANG_CAMERA_YUV_MODE`, default off) |
| esp-dsp (PIE SIMD) | `policy_mlp.c` | `dspm_mult_f32` matrix-vector product for a future policy (`ZANG_MOTION_POLICY_MLP`, default off; no policy ships yet) |
| gptimer | `Motion` | the 50 Hz control clock |
| SPI GDMA, I2S GDMA, PDM2PCM, DVP GDMA | `Display`, `Audio`, `Camera` | as before |
| ISP | | not used: the OV2640 is not a RAW sensor |
| H.264 | | `espressif/esp_h264` is in the dependency list and builds (P4 library), but no encoder is written: `ZANG_CAMERA_H264` is a stub |

`Display::self_test` (Kconfig `ZANG_LCD_SELF_TEST`, on) logs per frame: PPA fill (and the CPU loop), PPA copy, SPI,
CPU face render, hardware JPEG decode, PPA crop+scale (and the CPU scaler). The PPA and JPEG codec calls this IDF
version offers for the JPEG codec are blocking; PPA operations are non-blocking with a completion callback.

## Data path and message handling

```
PC / studio --Wi-Fi (UDP 4210 real-time, TCP 4211 bulk)--> ESP32-C2 --UART 3 Mbaud (ESP-Hosted)--> ESP32-P4 (lwIP)
                                                                                                        |
  servos  <-- UART half-duplex GPIO47/48 (DS protocol) <-- motion (limiter, 50 Hz) <-- JOINT_TARGETS / TRAJ_CHUNK
  TFT     <-- SPI GPIO19-23 <-- display (face_sdf renderer, framebuffer) <-- FACE_* / DISPLAY_*
  speaker <-- I2S GPIO30/31/33 (NS4168) <-- audio <-- AUDIO_CHUNK / PLAY_FILE
  mics    --> PDM2PCM GPIO45/46 --> audio --> MIC_CHUNK                      (CMD MIC_STREAM)
  camera  --> DVP GPIO5-16 --> camera (JPEG) --> CAMERA_FRAME chunks          (CMD CAMERA_STREAM / SNAPSHOT)
  SD      <-> storage: .zact actions, audio, /img/<id>.jpg
```

Everything enters through `LinkServer` (UDP task, TCP task), which calls `App::on_frame()`. The dispatcher hands each
message to one module:

| Message | Handled by |
|---|---|
| HELLO / PING (reply HELLO_ACK with `fw_ver` bit 15, PONG) | `App.cpp` |
| JOINT_TARGETS, TRAJ_CHUNK, STREAM_START / STREAM_END | `App` -> `Motion` |
| AUDIO_CHUNK (PCM16 16/24 kHz; Opus is ignored) | `App.cpp` -> `audio` |
| CMD 0-7 HOLD, ESTOP, TORQUE_ON, GO_HOME, PLAY_FILE, SET_RATE, CALIB_SET (+ optional `ticks_per_rev`), CALIB_SAVE | `App` -> `Motion` / `audio` / `storage` |
| CMD 8 CALIB_GET -> CALIB_REPORT (sent before the ACK) | `App.cpp` -> `Motion::calib_get` |
| CMD 9 MIC_STREAM (PCM16 16 kHz only) -> MIC_CHUNK over UDP | `AppMedia.cpp` -> `audio` |
| CMD 10 CAMERA_STREAM, 13 SNAPSHOT -> CAMERA_FRAME chunks (<= 1360 B) over UDP | `AppMedia.cpp` -> `camera` |
| CMD 11 SET_VOLUME / 12 SET_BRIGHTNESS | `AppMedia.cpp` -> `audio` / `display` (backlight PWM) |
| FACE_SET, FACE_PARAMS, FACE_TRACK | `AppMedia.cpp` -> `display` (`face_engine` + `face_sdf`) |
| DISPLAY_IMAGE (TCP) -> `img_asm` -> `JpegDecoder` hardware decode -> PPA fit -> show and/or SD `/img/<id>.jpg`; then EVENT IMAGE_DONE + ACK | `AppMedia.cpp` -> `Display` |
| DISPLAY_TEXT, DISPLAY_MODE | `AppMedia.cpp` -> `Display` |
| STATE (50 Hz, 96 B: tail = `stream_buffered_ms`, `stream_pos_ms` from `motion`; `display_mode`, `emotion` from `display`) | `App.cpp` |
| EVENT (state, stream/file done, watchdog, fault, estop, IMAGE_DONE) | `App.cpp` / `AppMedia.cpp` |

Face behaviour (`display/face_engine.c`, driven by `FaceEngine`, same as `FaceAnimator` in the studio): FACE_SET blends from the current
parameters to neutral->emotion at `intensity/255` over `blend_ms` (hue the short way round, symbol and wink switch at
the midpoint; the `gaze` bytes are added to the emotion's own gaze, in px). FACE_PARAMS edits the target (sticky until
the next FACE_SET). FACE_TRACK keys play on the motion stream clock while the stream with that `stream_id` runs; the
face blends back to the last explicit face when it ends. Idle: blink every 2.5-5.5 s for 140 ms and a small gaze drift
(off with the hold flag); the talking flag drives `mouth_open`. The renderer redraws only the union of the old and
new bounding box.

`main/main.cpp` only wires things together. A driver whose pins are `-1` or whose hardware is missing is skipped,
and the robot still boots.

## Safety model

1. The AI stack's safety stage (joint limits, collisions, balance) checks everything before it is sent.
2. Firmware is the last line. Every target passes the limiter (position clamp to `robot.json` limits, velocity and
   acceleration limits with a braking curve, no overshoot). Stale targets older than 200 ms are dropped. With no host
   frame for 500 ms during a stream, the robot goes to HOLD. Servo read failures are reported as FAULT.
3. Torque is off at boot (state IDLE) and turns on only with `CMD TORQUE_ON`. That requires a **saved calibration**
   (Kconfig `ZANG_MOTION_ALLOW_UNCALIBRATED` overrides this for bench bring-up). `CMD ESTOP` turns torque off and latches.

## Calibration (first bring-up)

1. Flash, connect, and send `HELLO`. Servos are limp and STATE shows `q_meas` computed with the default calibration
   (zero = 2048, sign +1), so the host can recover the raw ticks.
2. Pose the robot in the model's home pose (`robot.json` `home`). For each joint, send `CMD CALIB_SET index, zero_ticks, sign`.
   Check the sign by moving one joint by hand and watching `q_meas`.
3. `CMD CALIB_SAVE` → NVS. From then on `TORQUE_ON` is allowed.

## What is stubbed or unverified

- **Servo**: no DS-R003G datasheet. The resolution (4096 ticks / 270°), baud rate and SYNC WRITE are unverified;
  SYNC WRITE is off by default. With per-servo writes at 115200 baud, the motion loop runs at 50 Hz.
- **LVGL**: not integrated. The face is drawn by our own canvas, which is lighter. Add `esp_lvgl_port` if menus are needed.
- **Audio**: WAV/PCM only. No MP3 decoder yet (`esp_audio_codec` would add one). Opus `AUDIO_CHUNK` is ignored with a
  warning. `MIC_STREAM` supports 16 kHz PCM16 mono only (codec 1/2 and the stereo option answer NOT_SUPPORTED);
  `ZANG_STREAM_MIC` starts the stream at boot for bench work.
- **Camera / images**: the JPEG hardware decoder (`JpegDecoder`), the camera size switch (rebuilds the DVP controller),
  the SD image store and the PPA scaling are written against the IDF headers and compile, but nothing has run on
  hardware. Baseline JPEG only (no progressive). The PPA scales in 1/16 steps: a 320x240 or 640x480 camera frame and a
  1280x720 image are exact, others (800x600) fall back to the CPU nearest-neighbour scaler. DISPLAY_IMAGE with raw
  RGB565 must be 240x240 and cannot be stored.
- **PPA / JPEG encoder / H.264**: the PPA register semantics (raw fill word, byte swap, blend alpha) were read from the
  driver source and are verified at boot by `Ppa::init` (a failing block turns itself off). The camera YUV + hardware
  JPEG encoder path (`ZANG_CAMERA_YUV_MODE`) is unverified: the UYVY pixel order is a Kconfig switch. H.264 is a stub.
- **Faces**: the renderer matches the Python goldens (host tests). Frame time on the P4 is an estimate (`make test` prints the host
  time from `test_host/face_bench`), not a measurement.
- **IMU**: absent on v0.0.1. STATE sends `0x7FFF` for rpy/gyro/acc.
- **C2 flashing through the P4** (esp-serial-flasher): documented as a later option. Only `net_c2_reset(true)` exists.
- Nothing has run on hardware yet. Everything above compiles (default config and two alternative Kconfig variants), and
  the pure cores pass the host tests. The task and queue design, the watchdog subscriptions, the gptimer clock and the
  cache hand-offs are reviewed, not measured.
- Flash writes (CMD CALIB_SAVE) stall every task that runs from flash for the duration of the write, including the
  motion task. Calibrate with torque off.
- ZLink FACE_TRACK: up to 100 keys per message (`ZLINK_FACE_MAX_KEYS`, as `ai_stack` sends); the player keeps 256 keys.
