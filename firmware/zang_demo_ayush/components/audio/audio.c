/* audio.c - WAV player: SD file -> I2S (Philips, 16-bit stereo) -> NS4168. See audio.h. */
#include "audio.h"

#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include "driver/i2s_std.h"
#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "wav.h"

static const char *TAG = "audio";

#define CHUNK 512 /* frames per I2S write */

typedef struct
{
    char path[96];
} req_t;

static i2s_chan_handle_t s_tx;
static QueueHandle_t s_q;
static uint32_t s_rate;
static atomic_int s_pending; /* requests queued or playing */
static atomic_bool s_stop;
static atomic_int s_gain_q15 = 32767;

static void set_rate(uint32_t rate)
{
    if (rate == s_rate) return;
    i2s_std_clk_config_t clk = I2S_STD_CLK_DEFAULT_CONFIG(rate);
    i2s_channel_disable(s_tx);
    if (i2s_channel_reconfig_std_clock(s_tx, &clk) == ESP_OK) s_rate = rate;
    i2s_channel_enable(s_tx);
}

static void play_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
    {
        ESP_LOGW(TAG, "%s: not found", path);
        return;
    }
    uint8_t head[512];
    size_t n = fread(head, 1, sizeof(head), f);
    wav_info_t w;
    if (wav_parse(head, n, &w) != 0 || w.sample_rate < 8000 || w.sample_rate > 48000)
    {
        ESP_LOGW(TAG, "%s: not a 16-bit PCM WAV", path);
        fclose(f);
        return;
    }
    set_rate(w.sample_rate);
    fseek(f, (long)w.data_offset, SEEK_SET);
    ESP_LOGI(TAG, "playing %s (%lu Hz, %u ch, %.1f s)", path, (unsigned long)w.sample_rate, w.channels,
             (double)w.data_bytes / (w.sample_rate * w.channels * 2));
    static int16_t in[CHUNK * 2], out[CHUNK * 2];
    uint32_t left = w.data_bytes;
    const size_t frame_bytes = 2u * w.channels;
    while (left >= frame_bytes && !atomic_load(&s_stop))
    {
        size_t want = CHUNK * frame_bytes;
        if (want > left) want = left - left % frame_bytes;
        size_t got = fread(in, 1, want, f);
        size_t frames = got / frame_bytes;
        if (frames == 0) break;
        left -= (uint32_t)(frames * frame_bytes);
        const int32_t g = atomic_load(&s_gain_q15);
        for (size_t i = 0; i < frames; i++)
        {
            int16_t l = in[i * w.channels], r = w.channels == 2 ? in[i * 2 + 1] : l;
            out[2 * i] = (int16_t)(((int32_t)l * g) >> 15); /* NS4168 plays the channel set by its CTRL pin */
            out[2 * i + 1] = (int16_t)(((int32_t)r * g) >> 15);
        }
        size_t written;
        i2s_channel_write(s_tx, out, frames * 4, &written, portMAX_DELAY);
    }
    fclose(f);
}

static void audio_task(void *arg)
{
    req_t r;
    for (;;)
    {
        if (xQueueReceive(s_q, &r, portMAX_DELAY) != pdTRUE) continue;
        atomic_store(&s_stop, false);
        play_file(r.path);
        atomic_fetch_sub(&s_pending, 1);
    }
}

esp_err_t audio_init(void)
{
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
    cc.auto_clear = true; /* silence when nothing is written: no pops */
    ESP_RETURN_ON_ERROR(i2s_new_channel(&cc, &s_tx, NULL), TAG, "tx channel");
    i2s_std_config_t std = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = CONFIG_AYUSH_I2S_BCLK,
            .ws = CONFIG_AYUSH_I2S_WS,
            .dout = CONFIG_AYUSH_I2S_DOUT,
            .din = I2S_GPIO_UNUSED,
        },
    };
    ESP_RETURN_ON_ERROR(i2s_channel_init_std_mode(s_tx, &std), TAG, "std mode");
    ESP_RETURN_ON_ERROR(i2s_channel_enable(s_tx), TAG, "enable");
    s_rate = 16000;
    s_q = xQueueCreate(2, sizeof(req_t));
    ESP_RETURN_ON_FALSE(s_q, ESP_ERR_NO_MEM, TAG, "queue");
    audio_set_volume(CONFIG_AYUSH_VOLUME);
    BaseType_t ok = xTaskCreatePinnedToCore(audio_task, "audio", 4096, NULL, 19, NULL, 0);
    ESP_RETURN_ON_FALSE(ok == pdPASS, ESP_ERR_NO_MEM, TAG, "task");
    ESP_LOGI(TAG, "speaker ready (I2S BCLK %d, WS %d, DOUT %d)", CONFIG_AYUSH_I2S_BCLK, CONFIG_AYUSH_I2S_WS,
             CONFIG_AYUSH_I2S_DOUT);
    return ESP_OK;
}

esp_err_t audio_play_wav(const char *path)
{
    ESP_RETURN_ON_FALSE(s_q && path, ESP_ERR_INVALID_STATE, TAG, "not ready");
    req_t r;
    snprintf(r.path, sizeof(r.path), "%s", path);
    atomic_store(&s_stop, true); /* end the current file */
    atomic_fetch_add(&s_pending, 1);
    if (xQueueSend(s_q, &r, pdMS_TO_TICKS(1000)) != pdTRUE)
    {
        atomic_fetch_sub(&s_pending, 1);
        return ESP_ERR_TIMEOUT;
    }
    return ESP_OK;
}

void audio_stop(void)
{
    atomic_store(&s_stop, true);
}

bool audio_is_playing(void)
{
    return atomic_load(&s_pending) > 0;
}

void audio_set_volume(uint8_t percent)
{
    if (percent > 100) percent = 100;
    atomic_store(&s_gain_q15, 32767 * percent / 100);
}
