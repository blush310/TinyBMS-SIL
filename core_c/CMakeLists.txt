cmake_minimum_required(VERSION 3.14)
project(tinybms_core C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(BMS_USE_FLOAT32 "Compile core with single-precision float (Cortex-M4F target)" OFF)
option(BMS_BUILD_SHARED "Build shared library for Python ctypes SIL" ON)

set(BMS_SOURCES
    src/bms_ecm.c
    src/bms_ekf.c
    src/bms_aekf.c
)

if(BMS_BUILD_SHARED)
    add_library(tinybms SHARED ${BMS_SOURCES})
    target_compile_definitions(tinybms PRIVATE BMS_BUILD_DLL)
else()
    add_library(tinybms STATIC ${BMS_SOURCES})
endif()

target_include_directories(tinybms PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

if(BMS_USE_FLOAT32)
    target_compile_definitions(tinybms PUBLIC BMS_USE_FLOAT32=1)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(tinybms PRIVATE m)
endif()

if(MSVC)
    target_compile_options(tinybms PRIVATE /W4)
else()
    target_compile_options(tinybms PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()
