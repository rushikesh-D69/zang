# Quad Robot Front v0.0.1: schematic review (firmware view)

Source: `Quad Robot Front v0.0.1.pdf` in the repo root (EAGLE 9.7, 3 sheets: power / camera / audio / mics / display,
ESP32-P4, ESP8684). The GPIO map was extracted from the PDF's word coordinates (each net label sits on its pin row), as
for the Zang board, and every connector (JP1, FPC1, camera, JP2, JP3) was checked on the rendered drawing. Items marked
**VERIFY** cannot be settled from the drawing. The board is the demo's hardware: `make demo` targets it by default.

## What the board is

The **front board of a stacked robot**: ESP32-P4T with the same 16 MB flash (W25Q128JVSIQ, so the partition table
fits), an ESP8684 (C2) for Wi-Fi, a DVP camera connector with its own 2.8 V and 1.2 V LDOs, a 12-pin SPI TFT FPC, an
NS4168 class-D amp, two PDM mics, a microSD slot, a USB pad header and the **stack-up header JP1** to a base board. It has
no servo bus and no IMU. The base board owns servos, power and the battery.

## What changed from the Zang v0.0.1 table

| Item | Zang v0.0.1 | Quad Robot Front | Firmware |
|---|---|---|---|
| Servo bus `SS_P` / `SS_N` | not on any P4 pin (rework to GPIO47/48) | **dual serial bus on JP1** | `PWM_3` (GPIO51, UART1) for the arms only, `PWM_7` (GPIO1, UART3) for waist, pelvis & legs |
| GPIO47, 48 | free (servo rework) | **`PWM_1`, `PWM_2`** to JP1 | both held low |
| GPIO51, 4, 3, 2, 1, 0 | free / pad JTAG / 32 kHz pads | **`PWM_3`, `PWM_4` … `PWM_8`** to JP1 | `PWM_7` is the serial servo bus for waist, pelvis & legs (IDs 1..9), `PWM_3` the one for the arms only (IDs 10..15); others held low |
| Camera, display, SD, I2S, PDM, C2 link | see PINOUT.md | **same GPIOs** (only net names differ) | unchanged |
| Power input | 2S pack through PTCs | **+5 V from JP1 pin 1** into three ETA3485 bucks (below) | none |
| `BATT%` (GPIO52) | divider on the board (20k/10k) | **input from JP1 pin 10**, divider on the base board | divider defaults to ×1.000, see below |
| TFT RESET (FPC pin 11) | floating | **R21 2.2 kΩ to 3V3** (R22 not fitted) | fixed on the board |
| PDM mic L/R straps | VERIFY | **IC5 L/R = VDD, IC6 L/R = GND**: one left, one right | fixed on the board |
| NS4168 `CTRL` | VERIFY | **tied to +5 V**: always on, left channel | fixed on the board; no software mute |
| Camera PWDN (connector pin 17) | floats | **still floats** | unused. The module on this board is an **OV3660** (SCCB 0x3C, chip ID 0x3660; sensor JPEG 320x240 / 640x480), verified streaming to the chest display |
| Status LED | none | LED1 is a power LED (10 kΩ to 3V3), not on a GPIO | none |
| C2 programming | pads not exposed | **JP2: 3V3, TX, RX, GND** (C2 UART0) | `make demo-p4-c2dl-flash`, see below |

Everything else on the P4 matches `PINOUT.md`: DVP on 5-16, SCCB on 17/18, TFT SPI on 19-23, USB on 24/25,
C2 UART 26/27 (names are the C2's), BOOT_C2/EN_C2 28/29, I2S 30/31/33, SD 39-44 on slot 1 through the GPIO matrix,
PDM 45/46, strap pins 34-38 untouched.

## Stack-up header JP1 (2 × 7)

| Pin | Net | | Pin | Net |
|---|---|---|---|---|
| 1 | +5V | | 2 | PWM_1 (GPIO47) |
| 3 | PWM_2 (GPIO48) | | 4 | PWM_3 (GPIO51) |
| 5 | PWM_4 (GPIO4) | | 6 | PWM_5 (GPIO3) |
| 7 | PWM_6 (GPIO2) | | 8 | PWM_7 (GPIO1) |
| 9 | PWM_8 (GPIO0) | | 10 | BATT% (GPIO52) |
| 11 | GND | | 12 | D1_N (P4 `USB_DM`, the high-speed USB port) |
| 13 | D1_P (P4 `USB_DP`) | | 14 | GND |

The PWM outputs are 3.3 V logic straight from the P4. Pin 1 (+5 V) is the only 5 V source drawn on this board.

## Power and USB: read before connecting

- **USB header JP3 carries GND, D+ and D- only (no VBUS).** A USB cable alone does not power the board. +5 V has to come in
  through JP1 pin 1 (from the base board or a bench supply, with a common ground). USB-Serial-JTAG is GPIO24 (D-) and
  GPIO25 (D+) as before: `/dev/ttyACM0`, no driver or adapter needed.
- Three ETA3485 buck converters: `+5V` to **`+3.3V`** (P4, C2, buttons, LED), `+5V` to **`+3V3`** (camera connector, mics,
  SCCB pull-ups) and `+3.3V` to `+1V2` (enabled by `EN_DCDC`; the sheet caption says "5V to 1.2V" but U2's input is the
  `+3.3V` rail). The two 3.3 V rails are separate nets as drawn. The camera and display already ran on the bench, so both
  are up. The camera module has two more LDOs (2.8 V analog, 1.2 V core). The speaker amp (NS4168) runs from +5 V.
- `BATT%` is an ADC input with an unknown scale. Until it is measured, STATE `vbat_mv` reports the **pin voltage**
  (`CONFIG_ZANG_VBAT_DIVIDER_X1000 = 1000`, 0 to 3300 mV). Nothing in the firmware acts on it.

## Firmware status (what was changed for this board)

| Area | Change |
|---|---|
| Pin table | `tools/gen_board_pins.py` now has a second column. `CONFIG_ZANG_BOARD_QUAD_FRONT` (menuconfig → Zang board pins → Board) selects the defaults; every pin can still be overridden. `PINOUT.md` lists both boards. Duplicate-pin checks run for both. |
| Build | `make demo` builds for this board by default into `build_demo_quad/` (`make demo BOARD=zang` for the humanoid main board, `build_demo_zang/`). One directory per board, because an sdkconfig keeps the pin defaults it was created with. |
| Servo bus | Dual serial UART bus on JP1: arms on `PWM_3` (GPIO51, JP1 pin 4, UART1), waist, pelvis and legs on `PWM_7` (GPIO1, JP1 pin 8, UART3). Both single-wire half-duplex open-drain with internal pull-up. |
| PWM header | `PWM_3` and `PWM_7` are serial servo UART buses (verified on the robot: the boot pin hunt found IDs 10..15 on PWM_3 and IDs 1..9 on PWM_7, 115200 baud); the remaining unused lines (PWM_1, 2, 4, 5, 6, 8) are driven low at boot. GPIO1 is a 32 kHz XTAL pad (no crystal fitted), so it is free for the UART. |
| Demo | with virtual servos the demo starts the standby routine at power-up (`CONFIG_ZANG_DEMO_AUTOSTART_VIRTUAL`), so the pilot on the display is alive right after flashing, with no host. A studio connection takes over at once. |
| C2 flashing | `CONFIG_ZANG_C2_DOWNLOAD_MODE` + `make demo-p4-c2dl-flash`, see below. |

## Chip revision: this board's P4 is rev v1.3

`esptool` on the first flash attempt: `Chip is ESP32-P4 (revision v1.3)`, and it refused the image
(`bootloader.bin requires chip revision in range v3.1 - v3.99`). ESP-IDF 5.5 builds for rev < v3.0 and for rev >= v3.0 are
**mutually exclusive** (`CONFIG_ESP32P4_SELECTS_REV_LESS_V3`), and the IDF default is v3.1+. The demo targets therefore default to
`P4REV=1` (`sdkconfig.p4rev1`: rev v1.0 to v1.99). For rev v3.x chips use `make demo P4REV=3` (builds into `build_demo_quad_v3/`).
Check an image with the header bytes or `esptool image_info`; both bootloader and app must say v1.0 .. v1.99. The normal
`make p4-build` (Zang board, `zang_p4/build/`) still targets rev v3.x: build it with `-D ZANG_P4_REV=1` into a fresh directory if
that board also carries a v1.x chip.

### IDF 5.5.6 clock-init crash (fixed in `zang_p4/CMakeLists.txt`)

First boot on the v1.3 chip: bootloader and PSRAM (32 MB, 200 MHz) came up, then `Guru Meditation Error: Core 0 panic'ed (Cache
error)` in `esp_clk_init`, in a boot loop. `esp_clk_cpu_freq_set_config_isolated()` (esp_system, esp32p4/clk.c) must live in IRAM
because it runs with the external-memory cache suspended, but it is not `noinline`: at `-O2` and `-Os` GCC inlines it into
`esp_clk_init()` in flash, and the CPU fetches from flash with the cache off. Only `-Og` keeps it out of line. The firmware keeps
`-O2` (the face renderer needs it) and compiles that one IDF file with `-fno-inline-small-functions
-fno-inline-functions-called-once`. Check: `riscv32-esp-elf-nm zang_p4.elf | grep esp_clk_cpu_freq_set_config_isolated` must show a
symbol at `0x4ff...` (IRAM). The "core dump flash config is corrupted" lines after the crash only mean the coredump partition had never
been written; they appear after any crash and are not a separate fault.

## Bring-up on this board

```bash
cd firmware
make demo                              # P4 (Quad Robot Front) + C2 demo images
make demo-p4-flash-monitor             # USB: PORT=/dev/ttyACM0 (if it will not enter download mode: hold BOOT and short the EN pads)
```

Expected boot log: `board: Quad Robot Front v0.0.1`, `servo bus: ESP_ERR_NOT_SUPPORTED` (a warning, correct here), the pin
report with PWM_1..8 on 47/48/51/4/3/2/1/0, `display`, `camera`, `audio`, `demo: demo build: 8 routines, 12 ...`, then the
pilot appears on the display. Three seconds later `torque on without a servo bus: virtual servos` and `routine standby`.

**Control without Wi-Fi: USB.** The studio talks ZLink over the same USB cable you flash with: Demo tab, pick `/dev/ttyACM0`, **USB
connect** (details in ZLINK.md). It works without the C2, so the C2 flash below is only needed for Wi-Fi. The port is held by
one program at a time: close `idf.py monitor` first. The USB header (JP3) has no VBUS, so JP1 still has to supply +5 V.

**Until the C2 runs the ESP-Hosted image, the P4 log fills with `H_UART_DRV: invalid offset in header`.** That is expected: the P4
is reading whatever the C2 currently prints, not ESP-Hosted frames. The cockpit, voice and everything that is not Wi-Fi still work.
It stops once the C2 is flashed. (ESP-Hosted's UART framing has no resync marker, so a stray byte on the line can also cause this
later; the C2 demo image therefore keeps its 2nd-stage bootloader silent.)

**Flashing the C2** (needed once; the stock slave image works too): BOOT_C2 and EN_C2
are only reachable from the P4, and JP2 has only the UART. So:

1. `make demo-p4-c2dl-flash` puts a P4 image on the board that holds the C2 in ROM download mode (no Wi-Fi).
2. USB-UART adapter on JP2 (pin 1 = 3V3, pin 2 = `TX`, pin 3 = `RX`, pin 4 = GND, as drawn): adapter RX to pin 2, adapter TX to
   pin 3, GND to pin 4. **Do not connect the adapter's 3V3 to pin 1** (the board is already powered through JP1). Then
   `make demo-c2-flash C2_PORT=/dev/ttyUSB0`.
3. `make demo-p4-flash` restores the demo. The robot then opens Wi-Fi **ZANG-DEMO** (password `zangdemo`), robot at
   192.168.4.1, and the studio's Demo tab connects to it.

## Open items

- **Display panel (VERIFY).** The drawing shows a 12-pin SPI TFT FPC with `LEDA/LEDK` backlight, D/C, CS, SCL, SDA, RESET: the
  GC9A01 / ST7789 module pinout. The default is the 240 × 240 round GC9A01 (`CONFIG_ZANG_LCD_GC9A01`). If the panel on the
  bench is another controller (ST7789, ILI9341, or a real OLED with its own driver), pick it in
  `make demo-p4-menuconfig` → Zang display; colour inversion and BGR are options there too.
- **PWM channels.** Nothing says which servo is on which `PWM_n`, their pulse range, or what the base board does with them.
  The demo's torso and pelvis routines are for the humanoid's joints and do not map onto them yet.
- **`BATT%` scale** (above).
- **LCD_CS.** `LCD_CS` reaches FPC pin 8 through a net label next to R13 (10 kΩ to GND). Same drawing as Zang v0.0.1; check
  continuity if the display stays blank.
- Both TFT RESET and the camera PWDN are drawn without a GPIO, so a stuck panel or a blank sensor cannot be fixed in
  software on this revision.
