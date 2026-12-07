/*
 * Audio.hpp - speaker (I2S std -> NS4168 class-D amp) and microphones (2 x PDM -> PDM2PCM filter on I2S0).
 * Playback: 16-bit PCM from WAV files on SD or streamed from the host (ZLink AUDIO_CHUNK).
 * clock_ms() is the playback clock that ZLink streams with clock = 1 (audio) follow; it is lock-free so the
 * motion task can read it.
 *
 * Tasks: audio_out (feeds the I2S TX DMA, owns the play source), audio_in (reads the PDM RX DMA, calls the mic
 * callback). Other tasks talk to audio_out through a command queue (RpcQueue) and a stream buffer (PCM bytes),
 * so the audio task never waits for a caller. Hardware: I2S TX/RX with GDMA, PDM2PCM filter. Must be static.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include "RpcQueue.hpp"
#include "driver/i2s_pdm.h"
#include "driver/i2s_std.h"
#include "esp_err.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/stream_buffer.h"
#include "wav.h"
#include "zang_tasks.h"

class Audio
{
public:
    /** Mic callback: n samples of 16-bit PCM (mono mix, or interleaved L/R if ZANG_AUDIO_MIC_STEREO). */
    using MicCallback = void (*)(const int16_t *pcm, size_t n_samples, uint32_t sample_rate, void *ctx);

    Audio() = default;
    ~Audio() = default;
    Audio(const Audio &) = delete;
    Audio &operator=(const Audio &) = delete;

    /** Each half is optional: ESP_ERR_NOT_SUPPORTED only if neither speaker nor mic pins are assigned. */
    esp_err_t init();
    bool has_speaker() const { return tx_ != nullptr; }
    bool has_mic() const { return rx_ != nullptr; }

    /** 0..100. Safe from any task. */
    esp_err_t set_volume(uint8_t percent);
    /** Play a 16-bit PCM WAV (mono or stereo, up to 48 kHz) from a path, asynchronously. Stops what is playing. */
    esp_err_t play_wav(const char *path);
    /** Host stream: begin at a sample rate, then write mono PCM16 in order. */
    esp_err_t stream_begin(uint32_t stream_id, uint32_t sample_rate);
    /** Gaps (by sample_offset) are filled with silence, late samples are dropped. Blocks up to 500 ms when full. */
    esp_err_t stream_write(uint32_t stream_id, uint32_t sample_offset, const int16_t *pcm, size_t n);
    /** No more data will come: playback stops (and the clock ends) once the buffer drains. */
    esp_err_t stream_end(uint32_t stream_id);
    esp_err_t stop();
    bool is_playing() const { return src_.load() != SRC_NONE; }
    /** Output envelope 0..255 (peak per DMA chunk, fast attack / slow release, before the volume). Lock-free. */
    uint8_t level() const { return level_.load(std::memory_order_relaxed); }
    /** Milliseconds of audio played since the current WAV/stream started. false if nothing is playing. */
    bool clock_ms(uint32_t *ms) const;

    esp_err_t mic_start(MicCallback cb, void *ctx);
    esp_err_t mic_stop();
    void log_stack_marks() const;

    /** For Motion::AudioClock: ctx is the Audio object. Lock-free. */
    static bool clock_entry(void *ctx, uint32_t *ms) { return static_cast<Audio *>(ctx)->clock_ms(ms); }

private:
    enum Source : uint8_t
    {
        SRC_NONE = 0,
        SRC_WAV,
        SRC_STREAM
    };
    enum class Op : uint8_t
    {
        PLAY_WAV,
        STREAM_BEGIN,
        STREAM_END,
        STOP
    };
    struct Command
    {
        Op op;
        uint32_t id;     // stream id
        uint32_t rate;   // stream sample rate
        FILE *file;      // PLAY_WAV: ownership passes to the audio_out task
        wav_info_t info; // PLAY_WAV
    };

    static void out_entry(void *arg);
    static void in_entry(void *arg);
    void out_run();
    void in_run();
    esp_err_t speaker_init();
    esp_err_t mic_init();
    void handle(const RpcQueue<Command, 8>::Item &it);
    void stop_source();
    size_t pull(int16_t *mono, size_t n);
    esp_err_t set_rate(uint32_t rate);

    i2s_chan_handle_t tx_ = nullptr, rx_ = nullptr;
    RpcQueue<Command, 8> commands_;
    StreamBufferHandle_t sbuf_ = nullptr;
    StaticStreamBuffer_t sbuf_ctl_;
    uint8_t *sbuf_storage_ = nullptr;
    SemaphoreHandle_t writer_lock_ = nullptr; // serialises stream writers (link tasks); audio_out never takes it
    StaticSemaphore_t writer_lock_buf_;

    // owned by the audio_out task
    FILE *wav_ = nullptr;
    wav_info_t wav_info_ = {};
    uint32_t wav_left_ = 0;
    bool stream_ended_ = false;
    uint32_t rate_ = 0, pending_rate_ = 0;
    uint64_t played_ = 0;

    // published to other tasks
    std::atomic<uint8_t> src_{SRC_NONE};
    std::atomic<uint32_t> stream_id_{0};
    std::atomic<uint32_t> played_ms_{0};
    std::atomic<int32_t> gain_q15_{32767 * 70 / 100};
    std::atomic<uint8_t> level_{0};

    // written by writers only (under writer_lock_)
    uint32_t stream_next_ = 0;

    std::atomic<MicCallback> mic_cb_{nullptr};
    std::atomic<void *> mic_ctx_{nullptr};

    StaticTask<ZANG_TASK_AUDIO_OUT> out_task_;
    StaticTask<ZANG_TASK_AUDIO_IN> in_task_;
};
