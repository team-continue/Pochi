#pragma once

#include <algorithm>
#include <cmath>

#include "lib/protocol/motor_types.hpp"

namespace main1::rs02 {
constexpr uint8_t kMaster = 0xfd;
constexpr uint8_t kMotion = 1, kFeedback = 2, kEnable = 3, kStop = 4, kRead = 17, kFault = 21;
constexpr uint16_t kMode = 0x7005, kPosition = 0x7019, kIq = 0x701a, kVelocity = 0x701b,
                   kVoltage = 0x701c, kRotation = 0x701d;
constexpr uint8_t kMitMode = 0, kRun = 2;
constexpr float kRawPositionLimit = 4.0f * motor::kPi;

constexpr uint32_t addressed(uint8_t type, uint8_t motor)
{
    return (static_cast<uint32_t>(type) << 24) | (kMaster << 8) | motor;
}
constexpr CanBytes read_parameter(uint16_t index)
{
    return {static_cast<uint8_t>(index), static_cast<uint8_t>(index >> 8)};
}
constexpr uint16_t be16(const uint8_t *p)
{
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}
inline float from_range(uint16_t value, float magnitude)
{
    return value * (2.0f * magnitude / 65535.0f) - magnitude;
}
inline uint16_t to_range(float value, float low, float high)
{
    const float clipped = std::clamp(value, low, high);
    return static_cast<uint16_t>((clipped - low) * 65535.0f / (high - low));
}
inline float joint_position(float raw, float offset)
{
    return std::remainder(raw - offset, 2.0f * motor::kPi);
}
inline float nearest_raw(float q, float offset, float reference)
{
    constexpr float period = 2.0f * motor::kPi;
    const float base = offset + q;
    return std::clamp(base + std::round((reference - base) / period) * period,
                      -kRawPositionLimit, kRawPositionLimit);
}

inline uint32_t mit(uint8_t id, const motor::Target &t, float offset, float reference,
                    CanBytes &out)
{
    const auto raw = nearest_raw(t.q, offset, reference);
    const uint16_t words[] = {to_range(raw, -kRawPositionLimit, kRawPositionLimit),
                              to_range(t.dq, -44, 44), to_range(t.kp, 0, 500),
                              to_range(t.kd, 0, 5)};
    for (unsigned i = 0; i < 4; ++i) {
        out[2 * i] = static_cast<uint8_t>(words[i] >> 8);
        out[2 * i + 1] = static_cast<uint8_t>(words[i]);
    }
    return (static_cast<uint32_t>(kMotion) << 24) |
           (static_cast<uint32_t>(to_range(t.tau, -17, 17)) << 8) | id;
}
}  // namespace main1::rs02
