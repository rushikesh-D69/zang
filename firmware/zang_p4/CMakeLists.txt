# Zang humanoid: ESP32-P4 main controller firmware.
cmake_minimum_required(VERSION 3.16)
# Build options, set by firmware/Makefile (idf.py -D ...): the default is the normal firmware for the Zang board.
#   ZANG_PROFILE=demo   adds sdkconfig.demo (cockpit display, routines, soft-AP; `make demo`)
#   ZANG_BOARD=quad     adds sdkconfig.board.quad (Quad Robot Front v0.0.1 pin table); zang = Zang v0.0.1
#   ZANG_P4_REV=1       adds sdkconfig.p4rev1 (chip revision v1.x; without it the IDF default is rev v3.1+)
#   ZANG_C2_FLASH=1     adds sdkconfig.c2dl (hold the C2 in ROM download mode; `make demo-p4-c2dl-flash`)
set(SDKCONFIG_DEFAULTS "sdkconfig.defaults")
if(ZANG_PROFILE STREQUAL "demo")
    list(APPEND SDKCONFIG_DEFAULTS "sdkconfig.demo")
endif()
if(ZANG_BOARD)
    if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/sdkconfig.board.${ZANG_BOARD}")
        message(FATAL_ERROR "unknown ZANG_BOARD=${ZANG_BOARD}: no sdkconfig.board.${ZANG_BOARD} (use quad or zang)")
    endif()
    list(APPEND SDKCONFIG_DEFAULTS "sdkconfig.board.${ZANG_BOARD}")
endif()
if(ZANG_P4_REV STREQUAL "1")
    list(APPEND SDKCONFIG_DEFAULTS "sdkconfig.p4rev1")
endif()
if(ZANG_C2_FLASH)
    list(APPEND SDKCONFIG_DEFAULTS "sdkconfig.c2dl")
endif()
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(zang_p4)

# ESP-IDF v5.5.6 workaround (esp32p4/clk.c): esp_clk_cpu_freq_set_config_isolated() must live in IRAM because it runs with the
# external-memory cache suspended, but it is not marked noinline. At -O2 (and -Os) GCC inlines it into esp_clk_init(), which is in
# flash, and the first CPU clock switch dies with "Guru Meditation: Cache access error" (seen on a P4 rev v1.3 board). Keeping
# small / called-once functions out of line in that one file restores the IRAM copy. Remove with an IDF that fixes it.
set(_zang_clk_c "$ENV{IDF_PATH}/components/esp_system/port/soc/esp32p4/clk.c")
if(IDF_TARGET STREQUAL "esp32p4" AND EXISTS "${_zang_clk_c}")
    idf_component_get_property(_zang_esp_system_lib esp_system COMPONENT_LIB)
    set_source_files_properties("${_zang_clk_c}" TARGET_DIRECTORY ${_zang_esp_system_lib}
        PROPERTIES COMPILE_OPTIONS "-fno-inline-small-functions;-fno-inline-functions-called-once")
endif()
