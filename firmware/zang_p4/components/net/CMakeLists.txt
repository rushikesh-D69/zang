idf_component_register(SRCS "Net.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES esp_event esp_timer freertos zang_common
                       PRIV_REQUIRES board esp_wifi esp_netif nvs_flash esp_driver_gpio
                                     espressif__esp_wifi_remote espressif__esp_hosted espressif__mdns zlink)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
