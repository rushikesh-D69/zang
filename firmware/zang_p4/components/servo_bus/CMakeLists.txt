# ds_proto.c is the pure-C DS packet codec (host-tested). ServoBus.cpp is the UART transport class.
idf_component_register(SRCS "ds_proto.c" "ServoBus.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES freertos
                       PRIV_REQUIRES board esp_driver_uart esp_driver_gpio)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
