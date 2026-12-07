idf_component_register(SRCS "Imu.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES esp_driver_i2c board freertos zang_common)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
