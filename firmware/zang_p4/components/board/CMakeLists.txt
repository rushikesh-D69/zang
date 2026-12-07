# board_pin_table.c is generated (tools/gen_board_pins.py) and board.h is the pure pin-table API; Board.cpp is the class.
idf_component_register(SRCS "Board.cpp" "board_pin_table.c"
                       INCLUDE_DIRS "include"
                       REQUIRES esp_driver_i2c esp_adc freertos
                       PRIV_REQUIRES esp_driver_gpio)
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
