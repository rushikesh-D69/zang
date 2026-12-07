idf_component_register(SRCS "Storage.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES esp_common sdmmc
                       PRIV_REQUIRES board fatfs esp_driver_sdmmc esp_driver_sdspi esp_driver_spi esp_driver_gpio)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
