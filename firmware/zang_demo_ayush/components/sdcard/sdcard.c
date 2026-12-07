/* sdcard.c - SDMMC slot 1 + FAT. See sdcard.h. */
#include "sdcard.h"

#include <stdio.h>
#include "driver/sdmmc_host.h"
#include "esp_log.h"
#include "esp_vfs_fat.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "sdmmc_cmd.h"

static const char *TAG = "sdcard";
static sdmmc_card_t *s_card;

esp_err_t sdcard_mount(void)
{
    if (s_card) return ESP_OK;
    const esp_vfs_fat_sdmmc_mount_config_t mount = {
        .format_if_mount_failed = false,
        .max_files = 4,
        .allocation_unit_size = 16 * 1024,
    };
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.slot = SDMMC_HOST_SLOT_1; /* routed through the GPIO matrix */
    host.max_freq_khz = CONFIG_AYUSH_SD_FREQ_KHZ;
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 4;
    slot.clk = CONFIG_AYUSH_SD_CLK;
    slot.cmd = CONFIG_AYUSH_SD_CMD;
    slot.d0 = CONFIG_AYUSH_SD_D0;
    slot.d1 = CONFIG_AYUSH_SD_D1;
    slot.d2 = CONFIG_AYUSH_SD_D2;
    slot.d3 = CONFIG_AYUSH_SD_D3;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    esp_err_t err = esp_vfs_fat_sdmmc_mount(SDCARD_ROOT, &host, &slot, &mount, &s_card);
    if (err != ESP_OK)
    {
        s_card = NULL;
        return err;
    }
    sdmmc_card_print_info(stdout, s_card);
    ESP_LOGI(TAG, "mounted at %s", SDCARD_ROOT);
    return ESP_OK;
}

void sdcard_mount_wait(int retry_ms)
{
    esp_err_t err;
    while ((err = sdcard_mount()) != ESP_OK)
    {
        ESP_LOGW(TAG, "no card (%s): retry in %d ms", esp_err_to_name(err), retry_ms);
        vTaskDelay(pdMS_TO_TICKS(retry_ms));
    }
}

bool sdcard_is_mounted(void)
{
    return s_card != NULL;
}

void sdcard_unmount(void)
{
    if (!s_card) return;
    esp_vfs_fat_sdcard_unmount(SDCARD_ROOT, s_card);
    s_card = NULL;
}
