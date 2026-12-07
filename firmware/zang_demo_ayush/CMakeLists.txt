# zang_demo_ayush: standalone ESP-IDF project (ESP32-P4, Quad Robot Front v0.0.1).
# Build:  idf.py set-target esp32p4 && idf.py build      (once: `. $IDF_PATH/export.sh`)
# Flash:  idf.py -p /dev/ttyACM0 flash monitor
cmake_minimum_required(VERSION 3.16)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(zang_demo_ayush)

# ESP-IDF v5.5.6 workaround (esp32p4/clk.c, same as zang_p4): esp_clk_cpu_freq_set_config_isolated() must stay in IRAM,
# but GCC inlines it into flash code at -O2 and the first CPU clock switch dies with a cache access error.
set(_zang_clk_c "$ENV{IDF_PATH}/components/esp_system/port/soc/esp32p4/clk.c")
if(IDF_TARGET STREQUAL "esp32p4" AND EXISTS "${_zang_clk_c}")
    idf_component_get_property(_zang_esp_system_lib esp_system COMPONENT_LIB)
    set_source_files_properties("${_zang_clk_c}" TARGET_DIRECTORY ${_zang_esp_system_lib}
        PROPERTIES COMPILE_OPTIONS "-fno-inline-small-functions;-fno-inline-functions-called-once")
endif()
