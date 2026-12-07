/*
 * zang_demo_ayush - the show. For each row of SHOW_TABLE (show_table.h), started together:
 *   - the action plays            (components/action, clips built into flash)
 *   - its voice line plays        (components/audio,  WAV from the SD card)
 *   - its GIF loops on the chest  (components/display, GIF from the SD card)
 * The SD card is mounted by components/sdcard. An item ends when both the action and the audio are done; then the
 * next one, forever.
 */
#include <string.h>
#include "action.h"
#include "audio.h"
#include "display.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "sdcard.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "show_table.h"

static const char *TAG = "show";

static void play_item(int i)
{
    const show_item_t *it = &SHOW_TABLE[i];
    const int clip = action_find(it->action);
    ESP_LOGI(TAG, "[%02d/%d] %s: action %s, audio %s, gif %s", i + 1, SHOW_N_ITEMS, it->title, it->action, it->audio,
             it->gif);
    display_gif_play(it->gif);
    audio_play_wav(it->audio);
    if (clip >= 0)
        action_play(clip);
    else
        ESP_LOGW(TAG, "no action named %s", it->action);
    const int64_t t0 = esp_timer_get_time();
    vTaskDelay(pdMS_TO_TICKS(100)); /* let the tasks pick up their requests */
    while (action_is_playing() || audio_is_playing())
    {
        if (esp_timer_get_time() - t0 > (int64_t)CONFIG_AYUSH_ITEM_MAX_MS * 1000)
        {
            ESP_LOGW(TAG, "item took too long: next");
            break;
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
    action_stop();
    audio_stop();
}

void app_main(void)
{
    ESP_LOGI(TAG, "zang_demo_ayush: %d items (action + audio + GIF)", SHOW_N_ITEMS);
    if (display_init() != ESP_OK) ESP_LOGE(TAG, "display failed");
    if (audio_init() != ESP_OK) ESP_LOGE(TAG, "audio failed");
    if (action_init(NULL, NULL) != ESP_OK) ESP_LOGE(TAG, "action failed");
    sdcard_mount_wait(3000);
    for (int round = 1;; round++)
    {
        ESP_LOGI(TAG, "---- round %d ----", round);
        for (int i = 0; i < SHOW_N_ITEMS; i++)
        {
            play_item(i);
            vTaskDelay(pdMS_TO_TICKS(CONFIG_AYUSH_GAP_MS));
        }
    }
}
