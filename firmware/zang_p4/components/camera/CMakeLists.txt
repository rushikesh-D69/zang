idf_component_register(SRCS "Camera.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES esp_driver_cam board freertos zang_common
                       PRIV_REQUIRES board esp_driver_i2c esp_driver_jpeg esp_timer heap
                                     espressif__esp_cam_sensor espressif__esp_sccb_intf)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
