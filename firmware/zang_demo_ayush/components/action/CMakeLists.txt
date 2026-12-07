# action_clips.h (the clips) and servo_map.h (servo IDs + calibration) are private: only action.c includes them
idf_component_register(SRCS "action.c" "servo_bus.c" "ds_proto.c"
                       INCLUDE_DIRS "include"
                       PRIV_REQUIRES esp_timer esp_driver_uart esp_driver_gpio)
