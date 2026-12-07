# Demo build (CONFIG_ZANG_DEMO): demo_engine.c, cockpit.c and the generated demo_lib.c are pure C (host-tested by
# test_host/demo_test.c); Demo.cpp is the module. Always compiled so the normal build keeps it honest; main.cpp only
# instantiates it in the demo build.
idf_component_register(SRCS "demo_engine.c" "cockpit.c" "demo_lib.c" "Demo.cpp"
                       INCLUDE_DIRS "include"
                       PRIV_INCLUDE_DIRS "../display"
                       REQUIRES app display motion audio robot_def zlink zang_common freertos
                       PRIV_REQUIRES nvs_flash)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
