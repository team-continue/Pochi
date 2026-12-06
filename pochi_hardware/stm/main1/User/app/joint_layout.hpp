#pragma once

#include "lib/protocol/motor_types.hpp"

namespace main1::layout {

constexpr std::size_t kMotors = 12;
constexpr uint16_t kAll = (1u << kMotors) - 1;
constexpr uint32_t kHostTimeoutUs = 50000;
constexpr uint32_t kFeedbackTimeoutUs = 100000;

// Calibrations are indexed by logical slot, not by the physical CAN ID.
constexpr std::array<float, kMotors> kZero{
    2.9789050f, 5.4445298f, 1.0083539f, 3.2805416f, 0.9617540f, 0.1628750f,
    4.7653043f, 0.0347014f, 6.1671015f, 2.9602377f, 2.2337207f, 3.1243120f,
};
constexpr auto kJointLimits = [] {
    std::array<float, kMotors> limits{};
    for (std::size_t slot = 0; slot < limits.size(); ++slot) {
        limits[slot] = slot % 3 == 0 ? motor::kPi : 0.75f * motor::kPi;
    }
    return limits;
}();
constexpr uint8_t motor_bus(std::size_t index) { return index < 6 ? 1 : 2; }
constexpr uint8_t motor_id(std::size_t index) { return static_cast<uint8_t>(index + 1); }
constexpr std::size_t motor_index(uint8_t bus, uint8_t id)
{
    return id >= 1 && id <= kMotors && bus == motor_bus(id - 1) ? id - 1 : kMotors;
}

constexpr bool newer_command(uint16_t candidate, uint16_t previous)
{
    const auto delta = static_cast<uint16_t>(candidate - previous);
    return delta != 0 && delta < 0x8000;
}

}  // namespace main1::layout
