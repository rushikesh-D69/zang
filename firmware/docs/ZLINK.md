# ZLink v1.1 (+ v1.2, v1.3, v1.4 additions): host ↔ robot protocol

ZLink is the **only** contract between `ai_stack/` (PC/cloud brain, studio, RL policy runner) and `firmware/zang_p4/`.
The C implementation is `firmware/zang_p4/components/zlink/`. The Python implementation is `ai_stack/zang_ai/link/zlink.py`.
Both must pass the golden vectors in `firmware/zang_p4/components/zlink/test/zlink_vectors.json`. That file is generated
by `ai_stack/tools/gen_zlink_vectors.py`, and the firmware host test checks it byte for byte.

## Transports

| Transport | Use | Notes |
|---|---|---|
| UDP, robot port **4210** | real-time: targets, trajectory chunks, state, ping | one frame per datagram, payload ≤ 1400 B |
| TCP, robot port **4211** | bulk: file upload/download, audio streams | frames back to back; resync on magic |
| **USB serial** (P4 USB-Serial-JTAG, `/dev/ttyACM0`, ZLink v1.3) | bench and shows, no Wi-Fi, no C2 | one byte stream carries every message (including DISPLAY_IMAGE and the camera); frames found by magic + CRC |

Wi-Fi itself is provided by the ESP32-C2 co-processor (ESP-Hosted). The P4 application only sees normal lwIP sockets.

### USB serial transport (v1.3)

The robot's USB port (GPIO24/25, the cable used for flashing and logs) is a CDC-ACM serial port, `/dev/ttyACM0`. The baud rate
is irrelevant. Firmware: `CONFIG_ZANG_LINK_USB` (default on, `components/link_server`).

- **Same frames, one stream.** The host writes frames to the port; the robot answers on the same stream. There is no separate
  TCP channel: DISPLAY_IMAGE chunks go inline, and every reply (ACK, HELLO_ACK, PONG) goes back over USB.
- **The console shares the port.** ESP-IDF log lines appear between frames (a frame is written whole, as one item; the log
  characters are separate items). Hosts **must resynchronise on the magic + CRC** and ignore everything else; log text may even
  contain the magic ("ZLink …"), which the length / version / CRC checks reject.
- **"USB active".** The robot only sends asynchronous traffic (STATE, EVENT, camera, mic) over USB while a valid frame has
  arrived within the last **3 s** and the port is still enumerated. A host that only listens must therefore send something at
  least every 3 s: the studio sends a PING every second. A plain `idf.py monitor` session never makes the port active.
  Any frame also feeds the motion stream watchdog, like any other transport.
- **Exclusive.** Only one program can hold the port: close `idf.py monitor` before connecting the studio (the studio opens it
  exclusively, so it says so if another program holds it). While the studio is connected the logs are not visible; a LOG
  forwarding message is possible later (type 0x50 exists).
- **DTR/RTS.** Leave both lines exactly as the kernel sets them on open (both high = run). Changing one alone looks like a
  reset request to the USB-Serial-JTAG (that is how esptool resets the chip).
- Host: `RobotLink("serial:/dev/ttyACM0")` (`zang_ai/link/client.py`); the emulator has `--pty` (a pseudo-terminal with
  interleaved log lines) for testing without hardware.

## Frame (all fields little-endian)

```
off  size  field
0    2     magic        0x5A 0x4C  ("ZL")
2    1     version      1
3    1     type         message type (below)
4    2     seq          sender's sequence counter (wraps)
6    2     len          payload length N, 0..1400
8    N     payload
8+N  2     crc16        CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflect, xorout 0) over bytes 2 .. 8+N-1
```

## Units

- Joint angle: `int16` **centidegrees**, model joint frame (MJCF/URDF), ordered by `index` in `ai_stack/config/robot.json`
  (15 joints). The firmware converts to servo ticks with its calibration table. The host never sends ticks.
- Time: `uint32` milliseconds. `t_robot_ms` is the robot's monotonic clock. Stream-relative times count from the
  stream's start (see STREAM_START).
- Joint mask: `uint16`, bit i = joint index i is commanded. Unmasked joints hold.

## Messages

| type | name | dir | payload |
|---|---|---|---|
| 0x01 | HELLO | H→R | `u32 host_ms` |
| 0x02 | HELLO_ACK | R→H | `u8 proto_ver, u8 n_joints, u16 fw_ver, char name[16]` |
| 0x03 | PING | H→R | `u32 host_us` |
| 0x04 | PONG | R→H | `u32 host_us (echo), u32 robot_us` |
| 0x10 | JOINT_TARGETS | H→R | `u32 t_robot_ms (0 = now), u16 mask, u16 move_ms, i16 q[15]` |
| 0x11 | TRAJ_CHUNK | H→R | `u32 stream_id, u32 t0_ms, u8 interp, u8 n_frames, n_frames × { u16 dt_ms, i16 q[15] }` |
| 0x12 | STREAM_START | H→R | `u32 stream_id, u8 clock (0 = robot timer, 1 = audio clock), u8 flags` |
| 0x13 | STREAM_END | H→R | `u32 stream_id` |
| 0x20 | AUDIO_CHUNK | H→R | `u32 stream_id, u32 sample_offset, u8 codec, u8 rsv, data…` |
| 0x21 | MIC_CHUNK | R→H | `u32 robot_ms, u8 codec, u8 rsv, data…` |
| 0x30 | STATE | R→H | see below |
| 0x40 | CMD | H→R | `u8 cmd, data…` |
| 0x41 | ACK | R→H | `u16 seq_acked, u8 status` |
| 0x50 | LOG | R→H | `u8 level, char text[]` |
| 0x60 | EVENT | R→H | `u8 kind, data…` (wake word, face seen, touch, fall, button) |

`interp`: 0 = linear (ramp over dt), 1 = cubic Hermite (velocities estimated from neighbours).
TRAJ_CHUNK frames: frame k is reached at `t0_ms + Σ dt_ms[0..k]` on the stream clock. With max 40 frames per chunk,
the payload is 10 + 40 × 32 = 1290 B.
`codec`: 0 = PCM s16le 16 kHz mono, 1 = PCM s16le 24 kHz mono, 2 = Opus.

### STATE (R→H, 50 Hz default)

```
u32 t_robot_ms
u16 flags            bit0 torque_on, bit1 estop, bit2 streaming, bit3 fault, bit4 fallen, bit5 calibrated
i16 q_meas[15]       measured joint angles (centideg), 0x7FFF = not read this cycle
i16 q_cmd[15]        last commanded (after the firmware limiter)
i16 rpy[3]           IMU roll pitch yaw, centideg (0x7FFF if no IMU)
i16 gyro[3]          0.1 deg/s
i16 acc[3]           mg
u16 vbat_mv
u8  temp_max_c
u8  fault_servo_id   0 = none
```

### CMD codes

| code | name | data |
|---|---|---|
| 0 | HOLD | stop streams, hold current pose |
| 1 | ESTOP | torque off immediately (latched until TORQUE_ON) |
| 2 | TORQUE_ON | — |
| 3 | GO_HOME | `u16 move_ms` |
| 4 | PLAY_FILE | `char path[]` (SD card, `.zact`) |
| 5 | SET_RATE | `u8 state_hz` |
| 6 | CALIB_SET | `u8 index, i16 zero_ticks, i8 sign` |
| 7 | CALIB_SAVE | — |

## Safety rule

The host's safety stage (ai_stack `safety/`) is the primary check. The firmware is the **last line**. It clamps every
target to the per-joint limits and rate limits in `robot_joints.h`, drops stale frames (`t` more than 200 ms in the
past), and goes to HOLD if no frame arrives for 500 ms while streaming.

## v1.1 additions (2026-11-17)

These additions are backward compatible: the frame format and version byte are unchanged, receivers ignore unknown
`type`s, and STATE only grows at its tail (receivers accept ≥ 88 bytes). Firmware reports `proto_ver = 1` in HELLO_ACK
and `fw_ver` bit 15 = "v1.1 messages supported".

### Data path through the ICs

```
 PC / studio ──Wi-Fi (UDP 4210 realtime, TCP 4211 bulk)──► ESP32-C2 ──UART 3 Mbaud (ESP-Hosted, lwIP on the P4)──► ESP32-P4
                                                                                                                     │
   servos   ◄── UART half-duplex (GPIO47/48, DS protocol) ── motion player, limiter ◄── TRAJ_CHUNK / JOINT_TARGETS ───┤
   TFT      ◄── SPI 40 MHz (GPIO19-23), face renderer + framebuffer ◄── FACE_SET / FACE_PARAMS / FACE_TRACK / DISPLAY_* ┤
   speaker  ◄── I2S (GPIO30/31/33, NS4168) ◄── AUDIO_CHUNK (stream clock) / PLAY_FILE (SD) ─────────────────────────┤
   mics     ──► PDM2PCM (GPIO45/46) ──► MIC_CHUNK (CMD MIC_STREAM) ──────────────────────────────────────────────────►┤
   camera   ──► DVP 8-bit (GPIO5-16), SCCB I2C (17/18) ──► JPEG ──► CAMERA_FRAME (CMD CAMERA_STREAM) ───────────────►┤
   SD card  ◄─► SDMMC slot 1 (GPIO39-44): .zact actions, audio, stored images
```
Bandwidth budget (UART link ≈ 250–300 kB/s): STATE 50 Hz ≈ 5 kB/s; TRAJ 50 Hz ≈ 1.6 kB/s; speaker PCM 16 kHz
32 kB/s; mic PCM 16 kHz 32 kB/s; a face change is ~10 B. A full 240×240 image is 115 kB as RGB565, so images go as
**JPEG** (≈ 8–15 kB). Camera QVGA JPEG at 10 fps ≈ 100 kB/s, so the camera is the one stream that must be rationed.

### New messages

| type | name | dir | transport | payload |
|---|---|---|---|---|
| 0x22 | CAMERA_FRAME | R→H | UDP | `u32 frame_id, u32 robot_ms, u16 w, u16 h, u8 format (1 = JPEG), u8 rsv, u32 total_len, u32 offset, data…` (chunks ≤ 1360 B; a frame with a missing chunk is dropped) |
| 0x42 | CALIB_REPORT | R→H | UDP | `15 × { i16 zero_ticks, i8 sign, u16 ticks_per_rev }` (answer to CMD CALIB_GET) |
| 0x70 | FACE_SET | H→R | UDP | `u8 emotion, u8 intensity (0–255), u16 blend_ms, i8 gaze_x, i8 gaze_y, u8 flags` (bit0 talking, bit1 blink now, bit2 hold, i.e. no idle animation) |
| 0x71 | FACE_PARAMS | H→R | UDP | `u16 blend_ms, u8 n, n × { u8 param_id, f32 value }` (IEEE-754 little-endian, the parameter's own units; ids from `faces.json`) |
| 0x72 | FACE_TRACK | H→R | UDP | `u32 stream_id, u8 n, n × { u32 t_ms, u8 emotion, u8 intensity, u16 blend_ms }` (face keys on the motion stream's clock) |
| 0x73 | DISPLAY_IMAGE | H→R | TCP | `u16 image_id, u8 format (0 RGB565 LE, 1 JPEG), u8 flags, u32 total_len, u32 offset, data…` (flags: bit0 show when complete, bit1 store on SD as `/img/<id>.jpg`); ACK when complete |
| 0x74 | DISPLAY_TEXT | H→R | UDP | `u8 size (1–4), u16 fg_rgb565, u16 bg_rgb565, u16 duration_ms (0 = until changed), char text[]` (UTF-8, ASCII rendered) |
| 0x75 | DISPLAY_MODE | H→R | UDP | `u8 mode (0 face, 1 image, 2 text, 3 camera preview, 4 status), u16 image_id (mode 1)` |

`faces.json` (in `ai_stack/config/`) is the canonical face library. Emotion ids are list indices; never reorder them,
only append. The P4 renders faces itself with the same SDF algorithm as `ai_stack/zang_ai/face/render.py`, so faces
cost bytes on the link, not pixels. `intensity` blends from neutral (0) to the full emotion (255).
Talking: the host sets flag bit0 while audio plays, or sends a FACE_TRACK; the robot animates the mouth itself.

### New CMD codes

| code | name | data |
|---|---|---|
| 8 | CALIB_GET | — (→ CALIB_REPORT) |
| 9 | MIC_STREAM | `u8 on, u8 codec` |
| 10 | CAMERA_STREAM | `u8 on, u8 size (0 QVGA, 1 VGA), u8 fps, u8 jpeg_quality` |
| 11 | SET_VOLUME | `u8 percent` |
| 12 | SET_BRIGHTNESS | `u8 percent` |
| 13 | SNAPSHOT | — (one CAMERA_FRAME even when streaming is off) |

CALIB_SET (6) gains an optional trailing `u16 ticks_per_rev` (absent = unchanged).

### STATE tail (v1.1)

```
… (88 bytes as above)
u16 stream_buffered_ms   trajectory still queued ahead of the playhead (flow control: the host keeps it at 300–800 ms)
u32 stream_pos_ms        playhead position on the current stream clock (0 if none)
u8  display_mode         as DISPLAY_MODE
u8  emotion              current face emotion id
```
STATE grows to 96 bytes.

### EVENT kinds

| kind | name | data |
|---|---|---|
| 0x01 | STATE_CHANGED | `u8 app_state` |
| 0x02 | STREAM_DONE | — |
| 0x03 | FILE_DONE | — |
| 0x04 | WATCHDOG | — (stream starved → HOLD) |
| 0x05 | SERVO_FAULT | `u8 servo_id` |
| 0x06 | ESTOP | — |
| 0x07 | TARGET_DONE | — |
| 0x10 | BUTTON | `u8 id, u8 pressed` |
| 0x11 | LOW_BATTERY | `u16 mv` |
| 0x12 | WAKE_WORD | `u8 id` (on-device wake word, later) |
| 0x13 | FACE_SEEN | `u8 n, n × { i16 x, i16 y, u16 w, u16 h }` (on-device vision, later) |
| 0x14 | IMAGE_DONE | `u16 image_id, u8 status` |

### v1.2 additions: face style v2, gaze track, system events (2026-11-19)

- **Face style v2 (anime eyes):** `faces.json` now has 37 parameters (ids 23–36 are new: iris, pupil, glint, lash,
  line_w, ring_mode, ring_level, ring_phase, status, battery, wifi, screen, progress, clock_min). FACE_PARAMS can set any
  of them. The reference renderer is `ai_stack/zang_ai/face/render.py` (`render_anime`, `render_screen`).
- **Indicator ring, set mostly by the robot itself:** `ring_mode` 1 (listening) while the mic stream or wake listening
  is active, with `ring_level` = mic envelope; 3 (speaking) while the speaker plays, with `ring_level` = output envelope
  and the mouth driven by the same envelope. The host sets 2 (thinking) through FACE_PARAMS while the LLM works and
  clears it with 0.
- **Status icons:** the robot fills `battery` (from BATT ADC) and `wifi` (RSSI bars) itself. `status` = 1 shows them.

| type | name | dir | transport | payload |
|---|---|---|---|---|
| 0x76 | GAZE_TRACK | H→R | UDP | `u32 stream_id, u8 n, n × { u32 t_ms, i8 gaze_x, i8 gaze_y, u8 flags }` (px on the 240 panel; flags bit0 = blink at this key). Eyes follow the body (waist turn, pointing arm), on the motion stream clock; ≤ 100 keys per message |
| 0x77 | SYS_EVENT | H→R | UDP | `u8 event_id, u8 flags` (bit0 silent = screen only, bit1 = also run then_face). Plays a system event from `ai_stack/config/system_events.json` (screen + voice + face); used by the studio for previews and tests |

EVENT kind **0x15 SYS_EVENT** (R→H): `u8 event_id`, sent when the robot runs a system event on its own (boot steps,
low battery, charging, Wi-Fi). System voices live on the SD card at `/zang/sys/<voice>/<event>.wav` (16 kHz mono PCM16,
from `ai_stack/tools/gen_system_voices.py`). The voice key is chosen in NVS/Kconfig (`en` default).

### v1.3 additions: demo build (2026-11-20)

A separate firmware profile for shows: `firmware/Makefile` `make demo` builds the P4 and C2 into `build_demo/`
(`sdkconfig.demo`, `sdkconfig.defaults.zang_demo`). The canonical routines, voice lines and cockpit styles are in
`ai_stack/config/demo.json` (ids = list indices, append only); the firmware tables are generated from it
(`firmware/tools/gen_demo.py`). Only **torso and pelvis** move: `waist_yaw` (yaw), hip roll against ankle roll
(sway, feet stay flat) and hip + knee pitch from the leg IK table (bob, crouch). Arms hold home.

- **HELLO_ACK** `fw_ver` bit 14 = demo build (the rest of `fw_ver` is the version, bits 0–13).
- **DISPLAY_MODE** mode **5 = cockpit**: `image_id` = cockpit style id (`0xFFFF` = keep the current one). The scene is
  drawn by the robot every frame: the pilot follows the *commanded* pose (whoever commands it) and the speaker
  envelope. Firmware without the demo profile ignores mode 5 (it has no renderer).
- STATE `display_mode` reports 5 while the cockpit is shown.

| type | name | dir | transport | payload |
|---|---|---|---|---|
| 0x78 | DEMO | H→R | UDP | `u8 op, u8 a, u8 b` (exactly 3 bytes; ACKed: 0 ok, 1 torque off / ESTOP, 2 bad id) |

| op | name | a | b |
|---|---|---|---|
| 0 | STOP | — | — (ease back home over `timing.stop_ms`) |
| 1 | PLAY | routine id | flags: bit0 mute (skip the routine's voice cues) |
| 2 | STYLE | cockpit style id (also shows mode 5; kept in NVS) | — |
| 3 | SAY | voice line id (`/sdcard/zang/demo/<line>.wav`) | — |
| 4 | GAIN | motion amplitude, percent 0–100 | — |
| 5 | SHOW (v1.4) | show item to start at (`0xFF` = from the first) | flags: bit1 once (stop after this item instead of looping) |

PLAY needs torque on (CMD TORQUE_ON first). The robot cross-fades from its current pose into the routine
(`timing.blend_in_ms`), streams its own keys to the motion loop `timing.lead_ms` ahead (so the firmware limiter and
the stream watchdog apply as for a host stream), and eases home when a one-shot routine ends or on STOP. Any motion
from the host (JOINT_TARGETS, STREAM_START, CMD HOLD / ESTOP / GO_HOME / PLAY_FILE / TORQUE_ON) ends the routine at
once and the host keeps control.

EVENT kind **0x16 DEMO** (R→H): `u8 what, u8 id`: 0 routine started (id), 1 one-shot routine done (id), 2 stopped
(back home or taken over), 3 voice line started (id), 4 cockpit style shown (id), 5 show item started (id, v1.4).

### Demo show on the SD card (v1.4)

The demo build plays a **show**: a playlist of `.zact` actions (format below), each with its own voice line, in a loop.
Every item starts and ends at home, so the items chain without a jump. Made by `ai_stack/tools/gen_show.py` (movements
in `ai_stack/zang_ai/show.py`, written with the studio's `.zact` exporter) into `out/sdcard/zang/show/`:

```
/sdcard/zang/show/show.txt        one item per line: <file>.zact|<title>   ('#' = comment); played top to bottom
/sdcard/zang/show/NN_name.zact    the movement (50 fps, all 15 joints); header audio = NN_name.wav
/sdcard/zang/show/NN_name.wav     its voice line, 16 kHz mono PCM16; starts on the first frame (same clock)
```

The robot autostarts the show at boot (demo build, virtual servos or `CONFIG_ZANG_DEMO_AUTOSTART`) and on DEMO SHOW.
Each item goes through the same path as CMD PLAY_FILE (the audio is started from the motion clock), then the next one
follows `CONFIG_ZANG_DEMO_SHOW_GAP_MS` after the previous ended. The chest display shows the pilot (style
`CONFIG_ZANG_DEMO_SHOW_STYLE`, anime by default) whose arms follow the robot's arm joints, and the item title. Without
a `show.txt` the robot falls back to the built-in routines. DEMO STOP, or any host motion, ends the show.

Voice lines are rendered offline by `ai_stack/tools/gen_demo_voices.py` (Piper + cockpit radio / mech-AI effect) into
`out/sdcard/zang/demo/<line>.wav` (16 kHz mono PCM16); copy `out/sdcard/` to the SD card root.

### Byte order

Everything in ZLink and in `.zact` is **little-endian**. This includes `.zact` header fields and frames.

## Action files on SD (`.zact`)

```
char  magic[4] = "ZACT"
u8    version = 1
u8    n_joints = 15
u16   flags            bit0 has_audio
u32   n_frames         (no 200-frame limit)
char  audio[32]        mp3/wav file name in the same folder, NUL-padded
n_frames × { u32 t_ms (absolute from start), i16 q[15] }
```
