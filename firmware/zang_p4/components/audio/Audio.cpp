/*
 * Audio.cpp - NS4168 speaker over I2S (std, Philips, 16-bit stereo) + 2 PDM mics on I2S0 (PDM2PCM).
 *
 * The audio_out task is the only owner of the play source (WAV file, stream read side, sample counter). Everything
 * other tasks may do reaches it through commands_ (RpcQueue) or the PCM stream buffer.
 */
#include "Audio.hpp"

#include <cstdlib>
#include <cstring>
#include "board.h"
#include "driver/gpio.h"
#include "esp_check.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "sdkconfig.h"

static const char *TAG = "audio";

namespace
{
constexpr size_t OUT_CHUNK = 256; // mono samples per I2S write
constexpr uint32_t MAX_RATE = 48000;
constexpr size_t STREAM_GAP_MAX = 16000; // samples of silence inserted at most for a gap in a host stream
} // namespace

// ------------------------------------------------------------------ speaker (audio_out task)

void Audio::stop_source()
{
    if (wav_)
    {
        fclose(wav_);
        wav_ = nullptr;
    }
    src_ = SRC_NONE;
    xStreamBufferReset(sbuf_);
}

void Audio::handle(const RpcQueue<Command, 8>::Item &it)
{
    const Command &c = it.cmd;
    switch (c.op)
    {
    case Op::PLAY_WAV:
        stop_source();
        wav_ = c.file;
        wav_info_ = c.info;
        wav_left_ = c.info.data_bytes;
        pending_rate_ = c.info.sample_rate;
        played_ = 0;
        played_ms_ = 0;
        src_ = SRC_WAV;
        break;
    case Op::STREAM_BEGIN:
        stop_source();
        stream_id_ = c.id;
        stream_ended_ = false;
        pending_rate_ = c.rate;
        played_ = 0;
        played_ms_ = 0;
        src_ = SRC_STREAM;
        break;
    case Op::STREAM_END:
        if (src_ == SRC_STREAM && stream_id_ == c.id) stream_ended_ = true;
        break;
    case Op::STOP:
        stop_source();
        break;
    }
    commands_.reply(it, ESP_OK);
}

/** Fill mono[] with up to n samples from the current source. Returns samples produced (0 = idle). */
size_t Audio::pull(int16_t *mono, size_t n)
{
    const Source src = static_cast<Source>(src_.load());
    if (src == SRC_WAV)
    {
        int16_t tmp[OUT_CHUNK * 2];
        size_t ch = wav_info_.channels;
        size_t want = n * ch * 2;
        if (want > wav_left_) want = wav_left_ - (wav_left_ % (ch * 2));
        size_t got = want ? fread(tmp, 1, want, wav_) : 0;
        size_t frames = got / (ch * 2);
        for (size_t i = 0; i < frames; i++)
        {
            mono[i] = ch == 2 ? (int16_t)(((int32_t)tmp[2 * i] + tmp[2 * i + 1]) / 2) : tmp[i];
        }
        wav_left_ -= (uint32_t)got;
        if (frames == 0) stop_source();
        return frames;
    }
    if (src == SRC_STREAM)
    {
        size_t got = xStreamBufferReceive(sbuf_, mono, n * 2, 0) / 2;
        if (got < n)
        {
            if (stream_ended_ && got == 0)
            {
                stop_source();
                return 0;
            }
            memset(&mono[got], 0, (n - got) * 2); // underrun: keep the clock running with silence
            got = n;
        }
        return got;
    }
    return 0;
}

esp_err_t Audio::set_rate(uint32_t rate)
{
    i2s_std_clk_config_t clk = I2S_STD_CLK_DEFAULT_CONFIG(rate);
    ESP_RETURN_ON_ERROR(i2s_channel_disable(tx_), TAG, "disable");
    esp_err_t err = i2s_channel_reconfig_std_clock(tx_, &clk);
    i2s_channel_enable(tx_);
    if (err == ESP_OK) rate_ = rate;
    return err;
}

void Audio::out_entry(void *arg)
{
    static_cast<Audio *>(arg)->out_run();
}

void Audio::out_run()
{
    int16_t mono[OUT_CHUNK];
    int16_t stereo[OUT_CHUNK * 2];
    for (;;)
    {
        RpcQueue<Command, 8>::Item it;
        while (commands_.poll(it, 0))
            handle(it);
        if (pending_rate_ && pending_rate_ != rate_) set_rate(pending_rate_);
        pending_rate_ = 0;
        size_t n = pull(mono, OUT_CHUNK);
        if (n == 0)
        {
            n = OUT_CHUNK; // idle: keep the amp fed with silence (no pops)
            memset(mono, 0, sizeof(mono));
        }
        else
        {
            played_ += n;
            played_ms_ = rate_ ? (uint32_t)(played_ * 1000u / rate_) : 0;
        }
        const int32_t g = gain_q15_.load();
        int32_t peak = 0;
        for (size_t i = 0; i < n; i++)
        {
            int32_t a = mono[i] < 0 ? -(int32_t)mono[i] : mono[i];
            if (a > peak) peak = a;
            int16_t s = (int16_t)(((int32_t)mono[i] * g) >> 15);
            stereo[2 * i] = s; // NS4168 plays the channel chosen by its CTRL pin; feed both
            stereo[2 * i + 1] = s;
        }
        // speech envelope for the display (pre-volume, so the face/cockpit react the same at any volume):
        // instant attack, ~15 % release per chunk
        const int32_t lv = peak >> 7; // 0..255
        const int32_t old = level_.load(std::memory_order_relaxed);
        level_.store((uint8_t)(lv > old ? lv : old * 85 / 100), std::memory_order_relaxed);
        size_t written;
        i2s_channel_write(tx_, stereo, n * 4, &written, portMAX_DELAY); // paced by the DMA ring
    }
}

esp_err_t Audio::speaker_init()
{
    i2s_chan_config_t cc =
        I2S_CHANNEL_DEFAULT_CONFIG(static_cast<i2s_port_t>(CONFIG_ZANG_AUDIO_OUT_I2S_PORT), I2S_ROLE_MASTER);
    cc.auto_clear = true;
    ESP_RETURN_ON_ERROR(i2s_new_channel(&cc, &tx_, nullptr), TAG, "tx channel");
    i2s_std_config_t std = {};
    std.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(CONFIG_ZANG_AUDIO_OUT_RATE);
    std.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
    std.gpio_cfg.mclk = static_cast<gpio_num_t>(BOARD_PIN_I2S_MCLK);
    std.gpio_cfg.bclk = static_cast<gpio_num_t>(BOARD_PIN_I2S_BCLK);
    std.gpio_cfg.ws = static_cast<gpio_num_t>(BOARD_PIN_I2S_WS);
    std.gpio_cfg.dout = static_cast<gpio_num_t>(BOARD_PIN_I2S_DOUT);
    std.gpio_cfg.din = I2S_GPIO_UNUSED;
    ESP_RETURN_ON_ERROR(i2s_channel_init_std_mode(tx_, &std), TAG, "std mode");
    ESP_RETURN_ON_ERROR(i2s_channel_enable(tx_), TAG, "enable");
    rate_ = CONFIG_ZANG_AUDIO_OUT_RATE;
    if (BOARD_PIN_AMP_EN >= 0)
    {
        gpio_config_t io = {.pin_bit_mask = BOARD_BIT(BOARD_PIN_AMP_EN), .mode = GPIO_MODE_OUTPUT};
        gpio_config(&io);
        gpio_set_level(static_cast<gpio_num_t>(BOARD_PIN_AMP_EN), 1);
    }
    const size_t sz = (size_t)MAX_RATE * CONFIG_ZANG_AUDIO_OUT_BUF_MS / 1000 * 2;
    sbuf_storage_ = static_cast<uint8_t *>(heap_caps_malloc(sz + 1, MALLOC_CAP_SPIRAM)); // +1: FreeRTOS needs it
    if (!sbuf_storage_) sbuf_storage_ = static_cast<uint8_t *>(heap_caps_malloc(sz + 1, MALLOC_CAP_DEFAULT));
    ESP_RETURN_ON_FALSE(sbuf_storage_, ESP_ERR_NO_MEM, TAG, "stream buffer storage");
    sbuf_ = xStreamBufferCreateStatic(sz, 2, sbuf_storage_, &sbuf_ctl_);
    ESP_RETURN_ON_FALSE(sbuf_, ESP_ERR_NO_MEM, TAG, "stream buffer");
    ESP_RETURN_ON_ERROR(commands_.init(), TAG, "command queue");
    writer_lock_ = xSemaphoreCreateMutexStatic(&writer_lock_buf_);
    ESP_RETURN_ON_FALSE(writer_lock_, ESP_ERR_NO_MEM, TAG, "lock");
    return out_task_.start(out_entry, this);
}

// ------------------------------------------------------------------ microphones (audio_in task)

void Audio::in_entry(void *arg)
{
    static_cast<Audio *>(arg)->in_run();
}

void Audio::in_run()
{
    const size_t frames = (size_t)CONFIG_ZANG_AUDIO_MIC_RATE * CONFIG_ZANG_AUDIO_MIC_FRAME_MS / 1000;
    int16_t *buf = static_cast<int16_t *>(heap_caps_malloc(frames * 2 * sizeof(int16_t), MALLOC_CAP_INTERNAL));
    if (!buf)
    {
        ESP_LOGE(TAG, "mic buffer");
        vTaskDelete(nullptr);
        return;
    }
    for (;;)
    {
        size_t got = 0;
        if (i2s_channel_read(rx_, buf, frames * 4, &got, portMAX_DELAY) != ESP_OK) continue;
        size_t n = got / 4; // stereo frames
#if !CONFIG_ZANG_AUDIO_MIC_STEREO
        for (size_t i = 0; i < n; i++)
            buf[i] = (int16_t)(((int32_t)buf[2 * i] + buf[2 * i + 1]) / 2);
        size_t samples = n;
#else
        size_t samples = n * 2;
#endif
        MicCallback cb = mic_cb_.load(std::memory_order_acquire);
        if (cb) cb(buf, samples, CONFIG_ZANG_AUDIO_MIC_RATE, mic_ctx_.load());
    }
}

esp_err_t Audio::mic_init()
{
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER); // PDM RX lives on I2S0
    ESP_RETURN_ON_ERROR(i2s_new_channel(&cc, nullptr, &rx_), TAG, "rx channel");
    i2s_pdm_rx_config_t pdm = {};
    pdm.clk_cfg = I2S_PDM_RX_CLK_DEFAULT_CONFIG(CONFIG_ZANG_AUDIO_MIC_RATE);
    pdm.slot_cfg = I2S_PDM_RX_SLOT_PCM_FMT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
    pdm.gpio_cfg.clk = static_cast<gpio_num_t>(BOARD_PIN_PDM_CLK);
    pdm.gpio_cfg.din = static_cast<gpio_num_t>(BOARD_PIN_PDM_DATA);
    ESP_RETURN_ON_ERROR(i2s_channel_init_pdm_rx_mode(rx_, &pdm), TAG, "pdm rx");
    ESP_RETURN_ON_ERROR(i2s_channel_enable(rx_), TAG, "enable");
    return in_task_.start(in_entry, this);
}

// ------------------------------------------------------------------ API

esp_err_t Audio::init()
{
    bool spk = BOARD_PINS_ASSIGNED(BOARD_PIN_I2S_BCLK, BOARD_PIN_I2S_WS, BOARD_PIN_I2S_DOUT);
    bool mic = BOARD_PINS_ASSIGNED(BOARD_PIN_PDM_CLK, BOARD_PIN_PDM_DATA);
    if (!spk && !mic)
    {
        ESP_LOGW(TAG, "no audio pins assigned: audio disabled");
        return ESP_ERR_NOT_SUPPORTED;
    }
    if (spk)
    {
        esp_err_t err = speaker_init();
        if (err != ESP_OK)
        {
            ESP_LOGE(TAG, "speaker init failed: %s", esp_err_to_name(err));
            tx_ = nullptr;
        }
    }
    if (mic)
    {
        esp_err_t err = mic_init();
        if (err != ESP_OK)
        {
            ESP_LOGE(TAG, "mic init failed: %s", esp_err_to_name(err));
            rx_ = nullptr;
        }
    }
    ESP_LOGI(TAG, "speaker %s (I2S%d, %d Hz), mics %s (PDM %d Hz)", tx_ ? "ok" : "off", CONFIG_ZANG_AUDIO_OUT_I2S_PORT,
             CONFIG_ZANG_AUDIO_OUT_RATE, rx_ ? "ok" : "off", CONFIG_ZANG_AUDIO_MIC_RATE);
    return ESP_OK;
}

void Audio::log_stack_marks() const
{
    if (tx_)
        ESP_LOGI(TAG, "stack free min: %s %u B of %u", out_task_.name(), (unsigned)out_task_.stack_free_min(),
                 (unsigned)out_task_.stack_size());
    if (rx_)
        ESP_LOGI(TAG, "stack free min: %s %u B of %u", in_task_.name(), (unsigned)in_task_.stack_free_min(),
                 (unsigned)in_task_.stack_size());
}

esp_err_t Audio::set_volume(uint8_t percent)
{
    if (percent > 100) percent = 100;
    gain_q15_ = 32767 * percent / 100;
    return ESP_OK;
}

esp_err_t Audio::play_wav(const char *path)
{
    ESP_RETURN_ON_FALSE(path, ESP_ERR_INVALID_ARG, TAG, "null");
    ESP_RETURN_ON_FALSE(tx_, ESP_ERR_NOT_SUPPORTED, TAG, "no speaker");
    FILE *f = fopen(path, "rb");
    ESP_RETURN_ON_FALSE(f, ESP_ERR_NOT_FOUND, TAG, "cannot open %s", path);
    uint8_t hdr[512];
    size_t n = fread(hdr, 1, sizeof(hdr), f);
    wav_info_t info;
    if (wav_parse(hdr, n, &info) != 0 || info.sample_rate > MAX_RATE)
    {
        fclose(f);
        ESP_LOGE(TAG, "%s: not a 16-bit PCM WAV <= 48 kHz", path);
        return ESP_ERR_NOT_SUPPORTED;
    }
    fseek(f, (long)info.data_offset, SEEK_SET);
    Command c = {};
    c.op = Op::PLAY_WAV;
    c.file = f;
    c.info = info;
    esp_err_t err = commands_.call(c);
    if (err != ESP_OK) fclose(f); // the task never took ownership (queue full or the call timed out before it ran)
    return err;
}

esp_err_t Audio::stream_begin(uint32_t stream_id, uint32_t sample_rate)
{
    ESP_RETURN_ON_FALSE(sample_rate && sample_rate <= MAX_RATE, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    ESP_RETURN_ON_FALSE(tx_, ESP_ERR_NOT_SUPPORTED, TAG, "no speaker");
    Command c = {};
    c.op = Op::STREAM_BEGIN;
    c.id = stream_id;
    c.rate = sample_rate;
    xSemaphoreTake(writer_lock_, portMAX_DELAY);
    esp_err_t err = commands_.call(c); // the task resets the buffer; wait so the first write lands after the reset
    stream_next_ = 0;
    xSemaphoreGive(writer_lock_);
    return err;
}

esp_err_t Audio::stream_write(uint32_t stream_id, uint32_t sample_offset, const int16_t *pcm, size_t n)
{
    ESP_RETURN_ON_FALSE(pcm || !n, ESP_ERR_INVALID_ARG, TAG, "bad arg");
    xSemaphoreTake(writer_lock_, portMAX_DELAY);
    if (src_.load() != SRC_STREAM || stream_id != stream_id_.load())
    {
        xSemaphoreGive(writer_lock_);
        return ESP_ERR_INVALID_STATE;
    }
    if (sample_offset < stream_next_)
    { // overlap / late: drop what was already queued
        size_t skip = stream_next_ - sample_offset;
        if (skip >= n)
        {
            xSemaphoreGive(writer_lock_);
            return ESP_OK;
        }
        pcm += skip;
        n -= skip;
    }
    else if (sample_offset > stream_next_)
    { // gap: pad with silence
        static const int16_t zeros[256] = {};
        size_t gap = sample_offset - stream_next_;
        if (gap > STREAM_GAP_MAX) gap = STREAM_GAP_MAX;
        while (gap)
        {
            size_t k = gap > 256 ? 256 : gap;
            xStreamBufferSend(sbuf_, zeros, k * 2, 0);
            gap -= k;
        }
        stream_next_ = sample_offset;
    }
    // Blocks while the buffer is full (natural back-pressure on the TCP reader). Only writers wait on writer_lock_.
    size_t sent = xStreamBufferSend(sbuf_, pcm, n * 2, pdMS_TO_TICKS(500)) / 2;
    stream_next_ += (uint32_t)sent;
    xSemaphoreGive(writer_lock_);
    return sent == n ? ESP_OK : ESP_ERR_TIMEOUT;
}

esp_err_t Audio::stream_end(uint32_t stream_id)
{
    if (src_.load() != SRC_STREAM || stream_id_.load() != stream_id) return ESP_ERR_INVALID_STATE;
    Command c = {};
    c.op = Op::STREAM_END;
    c.id = stream_id;
    return commands_.post(c);
}

esp_err_t Audio::stop()
{
    if (!tx_) return ESP_OK;
    Command c = {};
    c.op = Op::STOP;
    return commands_.call(c, pdMS_TO_TICKS(100));
}

bool Audio::clock_ms(uint32_t *ms) const
{
    if (!ms || src_.load() == SRC_NONE) return false;
    *ms = played_ms_.load();
    return true;
}

esp_err_t Audio::mic_start(MicCallback cb, void *ctx)
{
    ESP_RETURN_ON_FALSE(cb, ESP_ERR_INVALID_ARG, TAG, "null");
    ESP_RETURN_ON_FALSE(rx_, ESP_ERR_NOT_SUPPORTED, TAG, "no mic");
    mic_ctx_.store(ctx);
    mic_cb_.store(cb, std::memory_order_release);
    return ESP_OK;
}

esp_err_t Audio::mic_stop()
{
    mic_cb_.store(nullptr, std::memory_order_release);
    return ESP_OK;
}
