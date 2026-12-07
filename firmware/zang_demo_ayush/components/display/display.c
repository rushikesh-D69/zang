/* display.c - GC9A01 panel + GIF player. See display.h. */
#include "display.h"

#include <stdio.h>
#include <string.h>
#include "driver/ledc.h"
#include "driver/spi_master.h"
#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_lcd_gc9a01.h"
#include "esp_lcd_panel_io.h"
#include "esp_lcd_panel_ops.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "gif_dec.h"
#include "sdkconfig.h"

static const char *TAG = "display";

#define LCD_W 240
#define LCD_H 240
#define LINES 40 /* rows per SPI transfer */
#define LCD_HOST SPI2_HOST
#define BL_TIMER LEDC_TIMER_1
#define BL_CHAN LEDC_CHANNEL_1

typedef enum { REQ_GIF, REQ_CLEAR } req_type_t;
typedef struct
{
    req_type_t type;
    uint16_t colour;
    char path[96];
} req_t;

typedef struct
{
    uint8_t *file;
    gif_t *dec;
    uint16_t *canvas, *backup;
} gif_play_t;

static esp_lcd_panel_handle_t s_panel;
static QueueHandle_t s_q;
static SemaphoreHandle_t s_inflight; /* free line buffers (2) */
static SemaphoreHandle_t s_loaded;   /* given when a GIF request has been handled (loaded or failed) */
static uint16_t *s_line[2];
static int s_next_line;

static bool on_trans_done(esp_lcd_panel_io_handle_t io, esp_lcd_panel_io_event_data_t *e, void *ctx)
{
    BaseType_t woken = pdFALSE;
    xSemaphoreGiveFromISR(s_inflight, &woken);
    return woken == pdTRUE;
}

/* Send a 240x240 RGB565 picture (native byte order) to the panel, swapping bytes into the DMA line buffers. */
static void blit(const uint16_t *px)
{
    for (int y = 0; y < LCD_H; y += LINES)
    {
        xSemaphoreTake(s_inflight, portMAX_DELAY);
        uint16_t *line = s_line[s_next_line];
        s_next_line ^= 1;
        const uint16_t *src = px + y * LCD_W;
        for (int i = 0; i < LCD_W * LINES; i++)
            line[i] = (uint16_t)((src[i] << 8) | (src[i] >> 8)); /* the panel takes RGB565 big-endian */
        esp_lcd_panel_draw_bitmap(s_panel, 0, y, LCD_W, y + LINES, line);
    }
}

static void fill(uint16_t colour)
{
    const uint16_t c = (uint16_t)((colour << 8) | (colour >> 8));
    for (int y = 0; y < LCD_H; y += LINES)
    {
        xSemaphoreTake(s_inflight, portMAX_DELAY);
        uint16_t *line = s_line[s_next_line];
        s_next_line ^= 1;
        for (int i = 0; i < LCD_W * LINES; i++)
            line[i] = c;
        esp_lcd_panel_draw_bitmap(s_panel, 0, y, LCD_W, y + LINES, line);
    }
}

static void gif_close(gif_play_t *g)
{
    heap_caps_free(g->dec);
    heap_caps_free(g->file);
    heap_caps_free(g->canvas);
    heap_caps_free(g->backup);
    memset(g, 0, sizeof(*g));
}

static esp_err_t gif_load(const char *path, gif_play_t *g)
{
    FILE *f = fopen(path, "rb");
    if (!f) return ESP_ERR_NOT_FOUND;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    esp_err_t err = ESP_OK;
    if (len < 32 || len > (long)CONFIG_AYUSH_GIF_MAX_KB * 1024) err = ESP_ERR_INVALID_SIZE;
    if (err == ESP_OK)
    {
        g->file = heap_caps_malloc((size_t)len, MALLOC_CAP_SPIRAM);
        g->dec = heap_caps_malloc(sizeof(gif_t), MALLOC_CAP_8BIT);
        if (!g->file || !g->dec) err = ESP_ERR_NO_MEM;
    }
    if (err == ESP_OK && fread(g->file, 1, (size_t)len, f) != (size_t)len) err = ESP_FAIL;
    fclose(f);
    if (err == ESP_OK && gif_open(g->dec, g->file, (size_t)len) != GIF_OK) err = ESP_ERR_INVALID_RESPONSE;
    if (err == ESP_OK && (g->dec->width != LCD_W || g->dec->height != LCD_H))
    {
        ESP_LOGW(TAG, "%s is %dx%d, need %dx%d", path, g->dec->width, g->dec->height, LCD_W, LCD_H);
        err = ESP_ERR_INVALID_SIZE;
    }
    if (err == ESP_OK)
    {
        g->canvas = heap_caps_malloc(gif_canvas_bytes(g->dec), MALLOC_CAP_SPIRAM);
        g->backup = heap_caps_malloc(gif_canvas_bytes(g->dec), MALLOC_CAP_SPIRAM); /* optional: disposal 3 */
        if (!g->canvas) err = ESP_ERR_NO_MEM;
    }
    if (err == ESP_OK)
        gif_attach(g->dec, g->canvas, g->backup);
    else
        gif_close(g);
    return err;
}

/* Next frame into the canvas, looping at the end. False if the file is broken. */
static bool gif_step(gif_play_t *g, int *delay_ms)
{
    int r = gif_next_frame(g->dec, delay_ms);
    if (r == GIF_END)
    {
        gif_rewind(g->dec);
        r = gif_next_frame(g->dec, delay_ms);
    }
    return r == GIF_FRAME;
}

static void display_task(void *arg)
{
    gif_play_t gif = {0};
    int64_t due_us = 0;
    for (;;)
    {
        TickType_t wait = portMAX_DELAY;
        if (gif.dec)
        {
            int64_t left_us = due_us - esp_timer_get_time();
            wait = left_us > 0 ? pdMS_TO_TICKS(left_us / 1000) : 0;
        }
        req_t r;
        if (xQueueReceive(s_q, &r, wait) == pdTRUE)
        {
            gif_close(&gif);
            if (r.type == REQ_CLEAR)
            {
                fill(r.colour);
                continue;
            }
            esp_err_t err = gif_load(r.path, &gif);
            if (err != ESP_OK)
            {
                ESP_LOGW(TAG, "%s: %s", r.path, esp_err_to_name(err));
                fill(0);
                xSemaphoreGive(s_loaded);
                continue;
            }
            ESP_LOGI(TAG, "playing %s", r.path);
            xSemaphoreGive(s_loaded); /* the caller starts audio + action now: the first frame follows at once */
            due_us = esp_timer_get_time();
        }
        if (!gif.dec || esp_timer_get_time() < due_us) continue;
        int delay_ms = 100;
        if (!gif_step(&gif, &delay_ms))
        {
            ESP_LOGW(TAG, "GIF decode error: animation stopped");
            gif_close(&gif);
            continue;
        }
        blit(gif.canvas);
        due_us += (int64_t)delay_ms * 1000;
        int64_t now = esp_timer_get_time();
        if (now - due_us > (int64_t)delay_ms * 1000) due_us = now; /* fell behind: do not burst to catch up */
    }
}

static esp_err_t backlight_init(void)
{
    ledc_timer_config_t t = {
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .duty_resolution = LEDC_TIMER_10_BIT,
        .timer_num = BL_TIMER,
        .freq_hz = 20000,
        .clk_cfg = LEDC_AUTO_CLK,
    };
    ESP_RETURN_ON_ERROR(ledc_timer_config(&t), TAG, "ledc timer");
    ledc_channel_config_t ch = {
        .gpio_num = CONFIG_AYUSH_LCD_BL,
        .speed_mode = LEDC_LOW_SPEED_MODE,
        .channel = BL_CHAN,
        .timer_sel = BL_TIMER,
        .duty = 0,
#if !CONFIG_AYUSH_LCD_BL_ACTIVE_HIGH
        .flags.output_invert = 1, /* P-MOSFET gate: LOW = on */
#endif
    };
    return ledc_channel_config(&ch);
}

esp_err_t display_backlight(uint8_t percent)
{
    if (percent > 100) percent = 100;
    ESP_RETURN_ON_ERROR(ledc_set_duty(LEDC_LOW_SPEED_MODE, BL_CHAN, 1023u * percent / 100u), TAG, "duty");
    return ledc_update_duty(LEDC_LOW_SPEED_MODE, BL_CHAN);
}

static esp_err_t panel_init(void)
{
    spi_bus_config_t bus = {
        .sclk_io_num = CONFIG_AYUSH_LCD_SCLK,
        .mosi_io_num = CONFIG_AYUSH_LCD_MOSI,
        .miso_io_num = -1,
        .quadwp_io_num = -1,
        .quadhd_io_num = -1,
        .max_transfer_sz = LCD_W * LINES * 2,
    };
    ESP_RETURN_ON_ERROR(spi_bus_initialize(LCD_HOST, &bus, SPI_DMA_CH_AUTO), TAG, "spi bus");
    esp_lcd_panel_io_handle_t io;
    esp_lcd_panel_io_spi_config_t io_cfg = {
        .dc_gpio_num = CONFIG_AYUSH_LCD_DC,
        .cs_gpio_num = CONFIG_AYUSH_LCD_CS,
        .pclk_hz = CONFIG_AYUSH_LCD_PCLK_MHZ * 1000 * 1000,
        .lcd_cmd_bits = 8,
        .lcd_param_bits = 8,
        .spi_mode = 0,
        .trans_queue_depth = 4,
        .on_color_trans_done = on_trans_done,
    };
    ESP_RETURN_ON_ERROR(esp_lcd_new_panel_io_spi((esp_lcd_spi_bus_handle_t)LCD_HOST, &io_cfg, &io), TAG, "io");
    esp_lcd_panel_dev_config_t pcfg = {
        .reset_gpio_num = CONFIG_AYUSH_LCD_RST, /* -1: software reset (no reset line on the board) */
        .rgb_ele_order = LCD_RGB_ELEMENT_ORDER_BGR,
        .bits_per_pixel = 16,
    };
    ESP_RETURN_ON_ERROR(esp_lcd_new_panel_gc9a01(io, &pcfg, &s_panel), TAG, "gc9a01");
    ESP_RETURN_ON_ERROR(esp_lcd_panel_reset(s_panel), TAG, "reset");
    ESP_RETURN_ON_ERROR(esp_lcd_panel_init(s_panel), TAG, "init");
    esp_lcd_panel_invert_color(s_panel, true); /* IPS GC9A01 modules */
    /* Orientation through the controller (MADCTL): transpose + mirror_y = 90 deg, + mirror_x = 270 deg */
    bool swap = false, mx = false, my = false;
#if CONFIG_AYUSH_LCD_ROT_90
    swap = true, my = true;
#elif CONFIG_AYUSH_LCD_ROT_180
    mx = true, my = true;
#elif CONFIG_AYUSH_LCD_ROT_270
    swap = true, mx = true;
#endif
#if CONFIG_AYUSH_LCD_MIRROR_H
    mx = !mx;
#endif
    esp_lcd_panel_swap_xy(s_panel, swap);
    esp_lcd_panel_mirror(s_panel, mx, my);
    esp_lcd_panel_disp_on_off(s_panel, true);
    return ESP_OK;
}

esp_err_t display_init(void)
{
    for (int i = 0; i < 2; i++)
    {
        s_line[i] = heap_caps_aligned_alloc(64, LCD_W * LINES * 2, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);
        ESP_RETURN_ON_FALSE(s_line[i], ESP_ERR_NO_MEM, TAG, "line buffer");
    }
    s_inflight = xSemaphoreCreateCounting(2, 2);
    s_q = xQueueCreate(2, sizeof(req_t));
    s_loaded = xSemaphoreCreateBinary();
    ESP_RETURN_ON_FALSE(s_inflight && s_q && s_loaded, ESP_ERR_NO_MEM, TAG, "rtos objects");
    ESP_RETURN_ON_ERROR(backlight_init(), TAG, "backlight");
    ESP_RETURN_ON_ERROR(panel_init(), TAG, "panel");
    fill(0);
    display_backlight(CONFIG_AYUSH_LCD_BRIGHTNESS);
    BaseType_t ok = xTaskCreatePinnedToCore(display_task, "display", 6144, NULL, 6, NULL, 0);
    ESP_RETURN_ON_FALSE(ok == pdPASS, ESP_ERR_NO_MEM, TAG, "task");
    ESP_LOGI(TAG, "GC9A01 240x240 ready (SPI %d MHz)", CONFIG_AYUSH_LCD_PCLK_MHZ);
    return ESP_OK;
}

esp_err_t display_gif_play(const char *path)
{
    ESP_RETURN_ON_FALSE(s_q && path, ESP_ERR_INVALID_STATE, TAG, "not ready");
    req_t r = {.type = REQ_GIF};
    snprintf(r.path, sizeof(r.path), "%s", path);
    xSemaphoreTake(s_loaded, 0); /* drop a stale give */
    if (xQueueSend(s_q, &r, pdMS_TO_TICKS(1000)) != pdTRUE) return ESP_ERR_TIMEOUT;
    /* wait until it is loaded (about 1 s for a 2 MB GIF from the SD card) so the caller can start in sync */
    return xSemaphoreTake(s_loaded, pdMS_TO_TICKS(5000)) == pdTRUE ? ESP_OK : ESP_ERR_TIMEOUT;
}

esp_err_t display_clear(uint16_t rgb565)
{
    ESP_RETURN_ON_FALSE(s_q, ESP_ERR_INVALID_STATE, TAG, "not ready");
    req_t r = {.type = REQ_CLEAR, .colour = rgb565};
    return xQueueSend(s_q, &r, pdMS_TO_TICKS(1000)) == pdTRUE ? ESP_OK : ESP_ERR_TIMEOUT;
}
