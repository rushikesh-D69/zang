# Zang P4 pinout: Zang v0.0.1 and Quad Robot Front v0.0.1

Two boards share this firmware. The **Zang v0.0.1** column is the humanoid main board (`Zang v0.0.1 Schmeatics.pdf`); its
findings, strapping table, camera timing and display frame-rate maths are in **[HARDWARE_REVIEW.md](HARDWARE_REVIEW.md)**.
The **Quad front** column is the Quad Robot Front v0.0.1 (`Quad Robot Front v0.0.1.pdf`), the demo's hardware; what differs
and why is in **[QUAD_FRONT.md](QUAD_FRONT.md)**. Pick the board in menuconfig (**Zang board pins → Board**) or with
`BOARD=quad|zang` in `firmware/Makefile`. The rework wires below apply to the **Zang** board only.

Every pin is a Kconfig option (`idf.py menuconfig` → **Zang board pins**). The defaults equal the schematic of the selected
board, and you can override any of them. A driver whose required pins are `-1` is skipped at boot; that is not an error. At boot,
`board_init()` prints the table and rejects duplicate or out-of-range pins. The table below and the Kconfig entries are
generated from one list in `tools/gen_board_pins.py` (with the Quad differences in its `QUAD` dict). Edit that list, then run
`python3 tools/gen_board_pins.py`.

## ⚠ v0.0.1 rework wires (the board won't move without the first one)

| # | Rework | Why |
|---|---|---|
| 1 | **`SS_P` → GPIO47, `SS_N` → GPIO48** | The servo bus nets reach no P4 pin (HARDWARE_REVIEW finding 1). Firmware drives GPIO47 as an open-drain UART TX and reads GPIO48 as RX. |
| 2 | Camera PWDN (connector pin 17) → GND | It floats; on an OV2640 a high PWDN powers the sensor down (finding 4). |
| 3 | TFT RESET (FPC pin 11) → 10 kΩ to 3V3 + 1 µF to GND, or a free GPIO | It seems unconnected (finding 6, VERIFY). Firmware sends SWRESET either way. |

## Net → GPIO table

<!-- GENERATED:PINS:BEGIN -->
| Group | Kconfig `CONFIG_ZANG_PIN_…` | Zang v0.0.1 net | Zang | Quad front net | Quad | Notes (Zang v0.0.1; Quad differences in docs/QUAD_FRONT.md) |
|---|---|---|---|---|---|---|
| servo | `SERVO_TX` | SS_P (rework) | **47** | - | — | v0.0.1 REWORK WIRE: SS_P -> GPIO47, UART TX driven open-drain (bus pulled up 1k on the board). **Quad:** Not wired on the Quad front: GPIO47 is PWM_1 here, so a serial bus on it would drive a servo line. |
| servo | `SERVO_RX` | SS_N (rework) | **48** | - | — | v0.0.1 REWORK WIRE: SS_N -> GPIO48, UART RX. **Quad:** Not wired on the Quad front: GPIO48 is PWM_2 here. |
| servo | `SERVO_DIR` | - | — | - | — | Half-duplex buffer direction (UART RTS). -1 = single wire with echo (v0.0.1). |
| servo | `SERVO_PWR_EN` | - | — | - | — | Servo power switch. -1 = none (v0.0.1: servos on the raw 2S pack through PTCs). |
| pwm | `PWM_1` | - | — | PWM_1 | **47** | Hobby-servo PWM output 1 (stack header JP1): only on the Quad front board. **Quad:** Stack header JP1 to the base board's servo driver. Driven low (no pulses) until a driver owns it (JP1 pin 2). |
| pwm | `PWM_2` | - | — | PWM_2 | **48** | PWM output 2 (JP1). **Quad:** Stack header JP1 to the base board's servo driver. Driven low (no pulses) until a driver owns it (JP1 pin 3). |
| pwm | `PWM_3` | - | — | PWM_3 | **51** | PWM output 3 (JP1). **Quad:** Serial servo bus: arms only (IDs 10..15), half-duplex UART on JP1 pin 4. |
| pwm | `PWM_4` | - | — | PWM_4 | **4** | PWM output 4 (JP1). **Quad:** Stack header JP1 to the base board's servo driver. Driven low (no pulses) until a driver owns it (JP1 pin 5); GPIO4 is the pad-JTAG MTMS pin, unused (USB-JTAG is the debug port). |
| pwm | `PWM_5` | - | — | PWM_5 | **3** | PWM output 5 (JP1). **Quad:** Stack header JP1 to the base board's servo driver. Driven low (no pulses) until a driver owns it (JP1 pin 6); pad-JTAG MTDI pin, unused. |
| pwm | `PWM_6` | - | — | PWM_6 | **2** | PWM output 6 (JP1). **Quad:** Stack header JP1 to the base board's servo driver. Driven low (no pulses) until a driver owns it (JP1 pin 7); pad-JTAG MTCK pin, unused. |
| pwm | `PWM_7` | - | — | PWM_7 | **1** | PWM output 7 (JP1). **Quad:** Serial servo bus: waist, pelvis and legs (IDs 1..9), half-duplex UART on JP1 pin 8; 32 kHz XTAL pad, no crystal fitted. |
| pwm | `PWM_8` | - | — | PWM_8 | **0** | PWM output 8 (JP1). **Quad:** Stack header JP1 to the base board's servo driver. Driven low (no pulses) until a driver owns it (JP1 pin 9); 32 kHz XTAL pad, no crystal fitted. |
| display | `LCD_MOSI` | LCD_SDA | **19** | LCD_SDA | **19** | TFT SPI data. |
| display | `LCD_SCLK` | LCD_SCLK | **20** | LCD_SCLK | **20** | TFT SPI clock. |
| display | `LCD_CS` | LCD_CS | **21** | LCD_CS | **21** | TFT chip select (VERIFY it reaches FPC pin 8). **Quad:** TFT chip select (FPC pin 8; R13 10k pulls it to GND at reset). |
| display | `LCD_DC` | LCD_DC | **22** | LCD_DC | **22** | TFT data/command. |
| display | `LCD_RST` | - | — | - | — | TFT reset: not wired on v0.0.1 (firmware sends SWRESET). **Quad:** TFT reset (FPC pin 11) has R21 2.2k to 3V3 and no GPIO: firmware sends SWRESET. |
| display | `LCD_BL` | LCD_BKL | **23** | LCD_BKL | **23** | Backlight, AO3401A P-MOSFET gate: ACTIVE LOW, LEDC PWM. |
| camera | `CAM_D0` | CAM_D0 | **8** | CAM_D0 | **8** | DVP data 0 (sensor Y2). |
| camera | `CAM_D1` | CAM_D1 | **6** | CAM_D1 | **6** | DVP data 1 (Y3). |
| camera | `CAM_D2` | CAM_D2 | **5** | CAM_D2 | **5** | DVP data 2 (Y4). |
| camera | `CAM_D3` | CAM_D3 | **7** | CAM_D3 | **7** | DVP data 3 (Y5). |
| camera | `CAM_D4` | CAM_D4 | **9** | CAM_D4 | **9** | DVP data 4 (Y6). |
| camera | `CAM_D5` | CAM_D5 | **11** | CAM_D5 | **11** | DVP data 5 (Y7). |
| camera | `CAM_D6` | CAM_D6 | **12** | CAM_D6 | **12** | DVP data 6 (Y8). |
| camera | `CAM_D7` | CAM_D7 | **14** | CAM_D7 | **14** | DVP data 7 (Y9). |
| camera | `CAM_PCLK` | CAM_PCLK | **10** | CAM_PCLK | **10** | DVP pixel clock (input). |
| camera | `CAM_XCLK` | CAM_XCLK | **13** | CAM_XCLK | **13** | Sensor master clock, generated by the P4 (20 MHz). |
| camera | `CAM_HREF` | CAM_DE | **15** | CAM_DE_IO | **15** | DVP HREF / data enable, active high. **Quad:** DVP HREF / data enable, active high. |
| camera | `CAM_VSYNC` | CAM_VSYNC | **16** | CAM_VSYNC | **16** | DVP VSYNC, active high. |
| camera | `CAM_PWDN` | - | — | - | — | Sensor power-down: FLOATING on v0.0.1 (rework: tie to GND). **Quad:** Sensor power-down (connector pin 17) has no net and floats; unused (OV2640 has an internal pull-down). |
| camera | `CAM_RESET` | - | — | - | — | Sensor reset: pulled up only (firmware uses SCCB soft reset). |
| i2c | `I2C_SCL` | I2C_SCL | **17** | I2C_SCK_CAM | **17** | I2C clock (camera SCCB; future IMU). 4.7k pull-up. **Quad:** I2C clock (camera SCCB). 4.7k pull-up. |
| i2c | `I2C_SDA` | I2C_SDA | **18** | I2C_SDA_CAM | **18** | I2C data. 4.7k pull-up. **Quad:** I2C data. 4.7k pull-up. |
| audio | `I2S_DOUT` | I2S_SDO | **30** | I2S_SDO_SPK | **30** | I2S data to the NS4168 class-D amp. **Quad:** I2S data to the NS4168 class-D amp (amp runs on +5V). |
| audio | `I2S_BCLK` | I2S_BCLK | **31** | I2S_SCK_SPK | **31** | I2S bit clock. **Quad:** I2S bit clock. |
| audio | `I2S_WS` | I2S_WS | **33** | I2S_WS_SPK | **33** | I2S word select (LRCK). **Quad:** I2S word select (LRCK). |
| audio | `I2S_MCLK` | - | — | - | — | I2S MCLK (codec option only; NS4168 needs none). |
| audio | `I2S_DIN` | - | — | - | — | I2S data in (codec option only). |
| audio | `AMP_EN` | - | — | - | — | Amp enable / mute (NS4168 CTRL is hard-wired on v0.0.1). **Quad:** Amp enable: NS4168 CTRL (pin 1) is tied to +5V, always on. |
| audio | `PDM_CLK` | MIC_CLK | **45** | I2S_SCK_MIC | **45** | PDM microphone clock (two mics share it, L/R straps). **Quad:** PDM microphone clock (two mics, L/R strapped VDD and GND). |
| audio | `PDM_DATA` | MIC_DATA | **46** | I2S_SDI_MIC | **46** | PDM microphone data. **Quad:** PDM microphone data. |
| sd | `SD_CLK` | SD_CLK | **42** | SD_HOST_CLK | **42** | SD clock (slot 1 via GPIO matrix: board is NOT on slot-0 IOMUX pins). **Quad:** SD clock (slot 1 via GPIO matrix: board is NOT on slot-0 IOMUX pins). |
| sd | `SD_CMD` | SD_CMD | **41** | SD_HOST_CMD | **41** | SD command. **Quad:** SD command. |
| sd | `SD_D0` | SD_D0 | **43** | SD_HOST_D0 | **43** | SD data 0. **Quad:** SD data 0. |
| sd | `SD_D1` | SD_D1 | **44** | SD_HOST_D1 | **44** | SD data 1. **Quad:** SD data 1. |
| sd | `SD_D2` | SD_D2 | **39** | SD_HOST_D2 | **39** | SD data 2. **Quad:** SD data 2. |
| sd | `SD_D3` | SD_D3 | **40** | SD_HOST_D3 | **40** | SD data 3. **Quad:** SD data 3. |
| sd | `SD_DET` | - | — | - | — | Card detect: not wired. |
| c2 | `C2_UART_RX` | TX (C2 U0TXD) | **26** | TX (C2 U0TXD) | **26** | P4 RX <- C2 U0TXD (GPIO20). Net is named from the C2 side. |
| c2 | `C2_UART_TX` | RX (C2 U0RXD) | **27** | RX (C2 U0RXD) | **27** | P4 TX -> C2 U0RXD (GPIO19). Net is named from the C2 side. |
| c2 | `C2_BOOT` | BOOT_C2 | **28** | BOOT_C2 | **28** | C2 GPIO9 boot strap (low at reset = download mode). |
| c2 | `C2_EN` | EN_C2 | **29** | EN_C2 | **29** | C2 CHIP_EN (low = reset); ESP-Hosted reset line. |
| imu | `IMU_INT` | - | — | - | — | IMU interrupt: no IMU on v0.0.1. |
| ui | `STATUS_LED` | - | — | - | — | Status LED: none. **Quad:** Status LED: none (LED1 is a power LED, 10k to 3V3, always on). |
| ui | `BTN_USER` | - | — | - | — | User button: none (BOOT button is the GPIO35 strap). |
| ui | `BTN_ESTOP` | - | — | - | — | Emergency-stop input, active low: none. |
| power | `VBAT_ADC` | BATT% | **52** | BATT% (JP1 pin 10) | **52** | Battery divider 20k/10k (x3) on ADC2_CH3. **Quad:** Battery sense comes from the base board; its divider is unknown (CONFIG_ZANG_VBAT_DIVIDER_X1000). |

Fixed by both boards (not configurable): GPIO24 = USB D- (USB-Serial-JTAG), GPIO25 = USB D+, GPIO35 = BOOT_P4 strap (10k up + button), GPIO36 = strap, 10k pull-up R24.

**Free GPIOs on Zang v0.0.1:** 0 (32 kHz XTAL pads), 1 (32 kHz XTAL pads), 2 (pad JTAG), 3 (pad JTAG), 4 (pad JTAG), 32, 34 (strap: leave free), 37 (strap: leave free), 38 (strap: leave free), 49, 50, 51, 53, 54.

**Free GPIOs on the Quad front:** 32, 34 (strap: leave free), 37 (strap: leave free), 38 (strap: leave free), 49, 50, 53, 54.
<!-- GENERATED:PINS:END -->

## Co-processor link (ESP-Hosted over UART)

The ESP-Hosted component owns its pin options, so `sdkconfig.defaults` sets them to the same GPIOs as the
`C2_*` entries above, and `components/net` stops the build with `#error` if they ever differ.

| Signal | P4 | ESP-Hosted option | C2 (ESP8684) |
|---|---|---|---|
| P4 RX ← C2 TX | GPIO26 | `ESP_HOSTED_UART_PIN_RX` | U0TXD = GPIO20 |
| P4 TX → C2 RX | GPIO27 | `ESP_HOSTED_UART_PIN_TX` | U0RXD = GPIO19 |
| C2 reset | GPIO29 | `ESP_HOSTED_UART_GPIO_RESET_SLAVE` | CHIP_EN |
| C2 boot mode | GPIO28 | (firmware `net_c2_reset()`) | GPIO9 strap |

The C2 uses UART0, its ROM download UART, for ESP-Hosted. Because the P4 also controls the C2's EN and BOOT pins, it can
later flash the C2 over this same link with `esp-serial-flasher`.

## ESP32-P4 rules worth remembering on v0.0.2

| Pins | Rule |
|---|---|
| GPIO34–38 | Straps (GPIO35 boot, GPIO36 must read 1 for download, 37/38 UART0). Never drive them during reset. Firmware never uses them. |
| GPIO24/25 | USB-Serial-JTAG: flashing and console. Keep them. |
| GPIO39–44 | SDMMC slot-0 IOMUX pins: CLK 43, CMD 44, D0 39, D1 40, D2 41, D3 42. The board uses another order, so it runs on slot 1 through the GPIO matrix (≤ 40 MHz). Re-order them on v0.0.2 only if UHS-I is needed. |
| MIPI DSI/CSI, flash | Dedicated pins, not GPIOs. |
| GPIO0/1 | 32 kHz crystal pads. GPIO2–5 = pad JTAG. |
