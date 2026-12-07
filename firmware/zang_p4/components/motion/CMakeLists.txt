# motion_math.c is pure C (host-tested). Motion.cpp is the class Motion (core-1 control loop, queues, calibration).
idf_component_register(SRCS "motion_math.c" "policy_mlp.c" "Motion.cpp"
                       INCLUDE_DIRS "include"
                       REQUIRES board robot_def servo_bus esp_driver_gptimer esp_timer freertos zang_common
                       PRIV_REQUIRES nvs_flash esp_system)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
if(CONFIG_ZANG_MOTION_POLICY_MLP)
    # matrix-vector products on the PIE unit through esp-dsp (dspm_mult_f32)
    idf_component_optional_requires(PRIVATE espressif__esp-dsp)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ZANG_MLP_USE_DSPM)
endif()
