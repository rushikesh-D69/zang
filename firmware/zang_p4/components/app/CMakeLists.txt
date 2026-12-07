# app_sm.c is pure C (host-tested); App.cpp / AppMedia.cpp are the class App (dispatcher, state machine glue, media).
idf_component_register(SRCS "app_sm.c" "App.cpp" "AppMedia.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES board motion audio display camera imu storage net link_server zlink esp_timer freertos zang_common
                       PRIV_REQUIRES robot_def)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
