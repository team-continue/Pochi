#pragma once

#include "lib/protocol/bytes.hpp"

namespace main1::motor {

inline constexpr float kPi = 3.14159265358979323846f;

struct Target {
    float q = 0, dq = 0, kp = 14, kd = 0.05f, tau = 0;
};

enum Flags : uint16_t {
    Motion = 1u << 0, FaultReport = 1u << 1, Position = 1u << 2,
    MotorMode = 1u << 3, MechPosition = 1u << 4,
};

struct Feedback {
    uint8_t bus = 0, id = 0, mode = 0xff, compact_faults = 0;
    uint16_t valid = 0;
    uint8_t run_mode = 0xff;
    uint32_t motion_us = 0, fault_us = 0, faults = 0, position_us = 0, mech_position_us = 0;
    CanBytes motion_data{}, fault_data{};
    uint32_t mech_position_bits = 0;
    // Slow Type 17 parameters, refreshed about once per 0.6 s per motor.
    uint32_t iq_bits = 0, voltage_bits = 0, velocity_bits = 0;
    uint16_t rotation = 0;
    uint8_t slow_valid = 0;
};

}  // namespace main1::motor
