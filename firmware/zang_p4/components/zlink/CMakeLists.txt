# zlink.c is the pure-C ZLink v1.1 codec (no IDF, host-tested by test_host/). The sockets live in link_server.
idf_component_register(SRCS "zlink.c" INCLUDE_DIRS "include")
include(${CMAKE_CURRENT_LIST_DIR}/../zang_common/zang_warnings.cmake)
