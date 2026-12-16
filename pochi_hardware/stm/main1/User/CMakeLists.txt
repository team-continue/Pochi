set(icm_dir "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/icm45686/icm45686")
if(NOT EXISTS "${icm_dir}/imu/inv_imu_driver.c")
    message(FATAL_ERROR "ICM45686 driver missing: run git submodule update --init --recursive")
endif()

# Build the upstream driver, without the vendor board ports or examples.
add_library(main1_icm45686 STATIC
    "${icm_dir}/imu/inv_imu_driver.c"
    "${icm_dir}/imu/inv_imu_transport.c"
)
target_include_directories(main1_icm45686 PUBLIC "${icm_dir}")

target_compile_features(${CMAKE_PROJECT_NAME} PRIVATE cxx_std_17)
target_sources(${CMAKE_PROJECT_NAME} PRIVATE
    main.cpp
    irq.cpp
    app/cyclic_link.cpp
    app/motor_bus.cpp
    app/power_monitor.cpp
    lib/imu/icm45686.cpp
    lib/imu/imu_attitude.cpp
    lib/stm32/spi1_slave_dma.cpp
)
set(MAIN1_POWER_ID "0xAA" CACHE STRING "CAN3 RobStride Power Board ID")
if(NOT MAIN1_POWER_ID MATCHES "^(0[xX][0-9A-Fa-f]+|[0-9]+)$")
    message(FATAL_ERROR "MAIN1_POWER_ID must be a decimal or hexadecimal CAN node ID")
endif()
target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE MAIN1_POWER_ID=${MAIN1_POWER_ID})
option(MAIN1_CAN_SCAN "Diagnostic build: read-only sweep of CAN1/2 node IDs, no motor commands" OFF)
if(MAIN1_CAN_SCAN)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE MAIN1_CAN_SCAN=1)
endif()
option(MAIN1_ALLOW_MIT "Allow explicit torque arming on a verified robot" OFF)
if(MAIN1_ALLOW_MIT)
    target_compile_definitions(${CMAKE_PROJECT_NAME} PRIVATE MAIN1_ALLOW_MIT=1)
endif()
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(${CMAKE_PROJECT_NAME} main1_icm45686)
