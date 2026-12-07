# ESP32-P4 accelerators: what Zang uses, where, and why

Checked against ESP-IDF v5.5.6 `soc/esp32p4/include/soc/soc_caps.h` (SOC_PPA, SOC_DMA2D, SOC_ISP, SOC_LP_CORE,
SOC_CPU_HAS_FPU, SOC_I2S_SUPPORTS_PDM2PCM, AHB/AXI GDMA with PSRAM) and the drivers `esp_driver_ppa`, `esp_driver_jpeg`,
`esp_driver_cam`, `esp_driver_isp`. Rule: **pixel work goes to PPA / JPEG / DMA, never to CPU loops**. The CPU (FPU)
does only what no block can (face SDF, control math).

| Job | Block | Driver / API | Module | Status |
|---|---|---|---|---|
| Camera capture (OV2640 DVP) | LCD_CAM (CAM) + GDMA | `esp_cam_ctlr_dvp` | Camera | in use |
| Decode JPEG (DISPLAY_IMAGE, camera preview) | **JPEG codec** (decoder) | `jpeg_new_decoder_engine`, `jpeg_decoder_process` | Display / Media | in use (decoder) |
| Scale / crop / rotate camera frame to the 240×240 round panel; RGB565 ↔ YUV | **PPA SRM** (via 2D-DMA) | `ppa_do_scale_rotate_mirror` | Display | **to add** (replaces CPU nearest-neighbour) |
| Fit uploaded images to the panel | **PPA SRM** | same | Display / Media | **to add** |
| Clear background, draw solid blocks | **PPA Fill** | `ppa_do_fill` | Display | **to add** |
| Overlay status / text layer over the face or camera | **PPA Blend** | `ppa_do_blend` | Display | **to add** |
| Copy a dirty rectangle from the PSRAM framebuffer to DMA line buffers | **2D-DMA** (through PPA SRM at scale 1, or `esp_async_memcpy`) | PPA / async memcpy | Display | **to add** (replaces CPU memcpy) |
| SPI transfer to the TFT | GPSPI + GDMA | `esp_lcd_panel_draw_bitmap` | Display | in use |
| Encode JPEG (camera YUV mode, screen capture) | **JPEG codec** (encoder) | `jpeg_new_encoder_engine` | Camera | **to add**, used only in YUV mode |
| Low-bandwidth video over the 3 Mbaud C2 link | **H.264 encoder** | `espressif/esp_h264` (HW on P4) | Camera | **optional**, verify the component on build. About 3× smaller than JPEG at QVGA; the host needs a decoder |
| Mics PDM → PCM | **I2S PDM2PCM filter** | `i2s_pdm_rx` (PCM format) | Audio | in use |
| Speaker | I2S + GDMA | `i2s_std` | Audio | in use |
| Face SDF render | **FPU** (single precision), bounding-box culling | C core `face_sdf.c` | Display | in use (float, culled) |
| Future policy MLP (≈25k MAC per 20 ms) | **PIE SIMD** | `espressif/esp-dsp` `dspm_mult_f32` / `dsps_dotprod_f32` (or `esp-dl` int8) | Motion | **to add** when a policy ships |
| Audio resampling / filters | PIE SIMD | esp-dsp | Audio | **to add** if resampling is needed |
| Battery monitor, button wake while the HP cores sleep | **LP core** (RISC-V ULP) | `ulp_lp_core` | Power | future |
| Raw-sensor image pipeline (demosaic, AWB, …) | ISP | `esp_driver_isp` | — | **not applicable**: OV2640 outputs JPEG/YUV, not RAW. Applies only to a future MIPI-CSI RAW sensor |

## Rules for using them

1. **Buffers:** PPA, JPEG and 2D-DMA read and write memory through DMA. Allocate their buffers with the driver's
   allocator (`jpeg_alloc_decoder_mem`, …) or `heap_caps_aligned_calloc` at the cache line size (see CODING_STYLE §7),
   in PSRAM for frames. Call `esp_cache_msync` around CPU access.
2. **Ownership:** one PPA client per operation type, registered once at `init()` (`ppa_register_client`). Each
   module owns its clients.
3. **Async where it helps:** PPA and JPEG run in non-blocking mode with a completion callback that notifies the owning
   task. The display task overlaps the next face render (CPU) with the previous frame's transfer (DMA).
4. **Measure:** the display self-test logs PPA, JPEG and SPI times per frame at boot, so regressions are visible.
5. **Fallback:** if a block fails to initialise, log it once and use the simple CPU path, so the robot still runs.
