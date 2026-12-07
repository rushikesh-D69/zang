# Zang firmware coding style

This style follows the **Zing firmware conventions** (`zing3.0`: `Zae`, `AiModule`, `serial_servo`), so code reads the
same across both robots. It keeps Zing's structure and adds the practices Zing lacked: no globals, one task table,
explicit ownership, and host-testable cores. When code and this file disagree, fix the code.

## 1. Two kinds of code

| Kind | Language | Example | Why |
|---|---|---|---|
| **Module**: owns hardware, tasks and state | **C++ class** (Zing: `Zae`, `AiModule`) | `Display`, `Motion`, `Camera`, `Audio`, `LinkServer`, `App` | lifecycle, ownership, no globals |
| **Core**: pure logic, no ESP-IDF, no RTOS | **C** (Zing: `serial_servo`) | ZLink codec, servo packets, face SDF, limiter, generated tables | host unit tests with gcc, golden vectors shared with Python |

A module may use cores. A core never includes `freertos/` or `esp_*` headers. Cores are what `test_host/` compiles.

## 2. Layout (one ESP-IDF component per module)

```
components/<module>/
  include/<Module>.hpp      public class, doc comments on every public method
  <Module>.cpp              implementation
  <core>.c / <core>.h       pure C core(s) used by the module (optional)
  Kconfig                   module options (pins come from the board component)
  CMakeLists.txt            REQUIRES only what it really uses
```
Zing put everything under one `components/modules/` component. Zang keeps Zing's naming but gives **each module its
own component**, so `REQUIRES` documents and enforces the dependencies.

## 3. Naming (as in Zing)

| Thing | Style | Example |
|---|---|---|
| Classes, structs, enums (types) | `PascalCase` | `Display`, `FaceEngine`, `enum class DisplayMode` |
| Methods and functions | `snake_case` | `set_face()`, `play_stream()` |
| Private members | `snake_case_` with trailing underscore | `task_handle_`, `panel_` |
| Constants, macros, enum values | `UPPER_SNAKE` | `ZLINK_MAX_PAYLOAD`, `DisplayMode::FACE` |
| C core API | `module_verb_noun()` | `zlink_encode_state()`, `servo_pkt_build_move()` |
| Files | class files `PascalCase.hpp/.cpp`; C cores `snake_case.c/.h` | `Display.hpp`, `face_sdf.c` |
| Log tag | one per file | `static const char *TAG = "display";` |

## 4. Format

- `.clang-format` in `firmware/` is the authority: **4 spaces, Allman braces** (opening brace on its own line, as in
  `Zae`), 120 columns. Run `clang-format -i` before committing.
- `#pragma once` in every header (Zing).
- Include order: own header, C/C++ std, ESP-IDF, other components, local.

## 5. Classes (Zing pattern, made strict)

```cpp
class Display
{
public:
    explicit Display(const DisplayConfig &cfg);
    ~Display();
    Display(const Display &) = delete;             // modules own hardware: never copied (Zing: Zae)
    Display &operator=(const Display &) = delete;

    esp_err_t init();                              // everything that can fail is in init(), never in the constructor
    esp_err_t set_face(uint8_t emotion, uint8_t intensity, uint16_t blend_ms);

private:
    static void task_entry(void *arg);             // FreeRTOS entry: casts arg to Display* and calls run()
    void run();

    TaskHandle_t task_handle_ = nullptr;
    esp_lcd_panel_handle_t panel_ = nullptr;
};
```
- **No globals.** `app_main` builds the modules and passes references or pointers (dependency injection). Zing's
  file-scope state (`nvs_data`, `zing_components.cpp`) is exactly what to avoid.
- Errors are returned as **`esp_err_t`**. Use `ESP_RETURN_ON_ERROR` / `ESP_GOTO_ON_ERROR` (`esp_check.h`).
  `ESP_ERROR_CHECK` (abort) is allowed only in `app_main` for things the robot cannot run without.
- C++ features: classes, `enum class`, `constexpr`, references, `std::array`, RAII guards (e.g. a mutex lock guard).
  **Not used:** exceptions and RTTI (ESP-IDF defaults), `std::string`, `std::vector` or heap allocation in real-time
  paths, iostreams.
- Allocate at `init()`. **No heap allocation in loops** that run at frame or control rate.

## 6. FreeRTOS rules

1. **Every task is declared in `zang_common/include/zang_tasks.h`**: name, stack, priority, core. No literal numbers at
   `xTaskCreate*` call sites. Long-lived tasks use **static allocation** (`xTaskCreateStaticPinnedToCore`), so the
   heap cannot fragment.
2. **Core 1 is for motion only** (servo loop). Wi-Fi/ESP-Hosted, lwIP, audio, camera and display run on core 0.
3. **Periodic loops** are clocked by a **gptimer or esp_timer callback that notifies the task**
   (`xTaskNotifyGive` / `ulTaskNotifyTake`), or by `vTaskDelayUntil`. Never use `vTaskDelay` for timing.
4. **Communication between tasks:** queues (commands), stream buffers (audio, bytes), task notifications (wake-ups),
   event groups (states). Shared mutable state behind a mutex is the last resort, and the critical section must be
   short.
5. **Never block the motion task** on network, SD card, display or logging. It only reads a lock-free or queue-fed
   target buffer.
6. **ISRs:** `IRAM_ATTR`, `*FromISR` APIs only, no logging, and the minimum work: hand off to a task.
7. Critical tasks (motion, link) are subscribed to the **task watchdog**. Stack high-water marks are logged at boot
   (`uxTaskGetStackHighWaterMark`).

## 7. Memory and DMA

- Large buffers (framebuffers, JPEG, camera frames, audio) go in **PSRAM** (`MALLOC_CAP_SPIRAM`). DMA line buffers,
  ISR data and the motion state stay in **internal RAM**.
- Any buffer touched by both the CPU and DMA (PSRAM or L2) is allocated **cache-line aligned**
  (`heap_caps_aligned_calloc(esp_cache_get_alignment(...), ...)`) and synchronised with **`esp_cache_msync()`**:
  C2M after the CPU writes and before DMA reads it, M2C after DMA writes and before the CPU reads it.
- Size buffers from `Kconfig`, never from magic numbers in code.

## 8. Comments and docs

- A file-header block says **what the file does and which hardware/accelerator it drives**.
- Public methods get a one-line doc comment: units, ranges, thread-safety ("safe from any task" / "display task only").
- Comment **why**, not what. Datasheet facts carry the reference (`// GC9A01 datasheet §8.2: tSCYCW >= 16 ns`).
- Every component has a short section in `firmware/README.md`: its role, its tasks, the ZLink messages it handles.

## 9. Tests

- Cores are tested on the host (`make test`) with the shared golden files (`zlink_vectors.json`, face goldens).
- New core logic comes with a host test. Hardware-dependent code is kept thin around a testable core.
