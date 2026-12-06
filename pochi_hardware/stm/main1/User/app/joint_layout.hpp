#pragma once

#include "lib/protocol/motor_types.hpp"

namespace main1::layout {

constexpr std::size_t kMotors = 12;
constexpr std::size_t kMotorBuses = 2;
constexpr std::size_t kSlotsPerBus = kMotors / kMotorBuses;
constexpr uint16_t kAll = (1u << kMotors) - 1;
constexpr uint32_t kHostTimeoutUs = 50000;
constexpr uint32_t kFeedbackTimeoutUs = 100000;

// A slot is the motor's CAN node ID. Each leg owns three consecutive IDs,
// foot to body (calf, thigh, hip):
//   0-2 front left, 3-5 rear left, 6-8 rear right, 9-11 front right.
// Wiring verified with the MAIN1_CAN_SCAN build:
//   CAN1 = IDs 0,1,2 and 6,7,8;  CAN2 = IDs 3,4,5 and 9,10,11.
constexpr uint8_t motor_id(std::size_t slot) { return static_cast<uint8_t>(slot); }
constexpr uint8_t motor_bus(std::size_t slot) { return (slot / 3) % 2 == 0 ? 1 : 2; }
constexpr std::size_t motor_index(uint8_t bus, uint8_t id)
{
    return id < kMotors && bus == motor_bus(id) ? id : kMotors;
}
// The slots served by each bus, in service order.
constexpr std::array<std::array<uint8_t, kSlotsPerBus>, kMotorBuses> kBusSlots{{
    {0, 1, 2, 6, 7, 8},
    {3, 4, 5, 9, 10, 11},
}};

// Raw encoder reading [rad] of each motor in the CAD zero pose (hip roll 0,
// thigh and shank straight down). The host adds its own small correction.
constexpr std::array<float, kMotors> kZero{
    2.9789050f, 5.4445298f, 1.0083539f, 3.2805416f, 0.9617540f, 0.1628750f,
    4.7653043f, 0.0347014f, 6.1671015f, 2.9602377f, 2.2337207f, 3.1243120f,
};
// Calf (IDs 0,3,6,9): +-pi. Thigh and hip: +-3pi/4.
constexpr auto kJointLimits = [] {
    std::array<float, kMotors> limits{};
    for (std::size_t slot = 0; slot < limits.size(); ++slot) {
        limits[slot] = slot % 3 == 0 ? motor::kPi : 0.75f * motor::kPi;
    }
    return limits;
}();

constexpr bool newer_command(uint16_t candidate, uint16_t previous)
{
    const auto delta = static_cast<uint16_t>(candidate - previous);
    return delta != 0 && delta < 0x8000;
}

}  // namespace main1::layout
