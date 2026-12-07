# wav.c is pure C (host-tested); Audio.cpp is the class Audio (I2S speaker + PDM microphones).
idf_component_register(SRCS "Audio.cpp" "wav.c"
                       INCLUDE_DIRS "include" "."
                       REQUIRES esp_driver_i2s freertos zang_common
                       PRIV_REQUIRES board esp_driver_gpio heap)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
