/*
 * Storage.hpp - SD card (SDMMC slot 1 through the GPIO matrix, or SPI) mounted as FAT at Storage::ROOT.
 * Layout: /sdcard/actions (.zact), /sdcard/audio (.wav), /sdcard/img (<id>.jpg).
 * Hardware: SDMMC host + its own DMA. Used from init code and by tasks that open files; the class holds no task.
 */
#pragma once

#include "esp_err.h"
#include "sdmmc_cmd.h"

class Storage
{
public:
    static constexpr const char *ROOT = "/sdcard";

    Storage() = default;
    ~Storage();
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;

    /** Mount the card. ESP_ERR_NOT_SUPPORTED if the SD pins are unassigned; ESP_ERR_NOT_FOUND if there is no card. */
    esp_err_t init();
    esp_err_t unmount();
    bool is_mounted() const { return card_ != nullptr; }

private:
    sdmmc_card_t *card_ = nullptr;
};
