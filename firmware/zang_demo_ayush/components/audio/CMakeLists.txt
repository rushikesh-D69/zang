idf_component_register(SRCS "audio.c" "wav.c"
                       INCLUDE_DIRS "include"
                       PRIV_REQUIRES esp_driver_i2s)
