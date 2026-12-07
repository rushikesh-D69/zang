# Pure C cores (host-tested by test_host/): face_sdf.c, face_engine.c, faces_lib.c (generated), canvas.c, img_asm.c,
# ppa_plan.c. The classes: Display (task, panel, flush), FaceEngine, Ppa (PPA SRM/FILL/BLEND), JpegDecoder.
idf_component_register(SRCS "Display.cpp" "FaceEngine.cpp" "Ppa.cpp" "JpegDecoder.cpp"
                            "canvas.c" "face_sdf.c" "face_engine.c" "faces_lib.c" "img_asm.c" "ppa_plan.c"
                       INCLUDE_DIRS "include"
                       REQUIRES esp_lcd esp_driver_ppa freertos zang_common
                       PRIV_REQUIRES board esp_driver_spi esp_driver_ledc esp_driver_jpeg esp_driver_gpio esp_timer
                                     esp_hw_support esp_mm heap
                                     espressif__esp_lcd_ili9341 espressif__esp_lcd_gc9a01)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
