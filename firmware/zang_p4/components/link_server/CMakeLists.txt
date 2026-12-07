idf_component_register(SRCS "LinkServer.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES zlink freertos zang_common
                       PRIV_REQUIRES lwip esp_timer esp_system esp_driver_usb_serial_jtag)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
