# Host (Orin) side of the main_1 SPI link: a C++ thread exposed to Python.
#
#   cmake -S pochi_hardware/stm/main1/host -B pochi_hardware/stm/main1/host/build \
#         -DPython_EXECUTABLE=$PWD/.venv/bin/python
#   cmake --build pochi_hardware/stm/main1/host/build
#   ctest --test-dir pochi_hardware/stm/main1/host/build
#
# The module is written to pochi_hardware/client/pochi_client/_main1_link*.so.
cmake_minimum_required(VERSION 3.22)
project(main1_host LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# The frame layout is shared with the firmware sources.
set(firmware_dir "${CMAKE_CURRENT_SOURCE_DIR}/../User")

add_library(main1_link_core STATIC spi_link.cpp)
target_include_directories(main1_link_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}" "${firmware_dir}")
target_compile_options(main1_link_core PRIVATE -Wall -Wextra -Werror)
find_package(Threads REQUIRED)
target_link_libraries(main1_link_core PUBLIC Threads::Threads)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_main1_link bindings.cpp)
target_link_libraries(_main1_link PRIVATE main1_link_core)
set_target_properties(_main1_link PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../../../client/pochi_client")

enable_testing()
add_executable(link_test link_test.cpp)
target_link_libraries(link_test PRIVATE main1_link_core)
add_test(NAME link_test COMMAND link_test)
