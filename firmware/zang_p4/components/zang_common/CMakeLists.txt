# Header-only: task table (zang_tasks.h), StaticQueue, SeqLock, DmaBuffer and unit helpers.
# Compile options shared by every Zang component live in zang_warnings.cmake.
idf_component_register(INCLUDE_DIRS "include"
                       REQUIRES freertos esp_common esp_mm heap)
