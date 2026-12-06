#pragma once

#include <array>
#include <cstdint>

namespace main1 {

// Kept inside the firmware; only the fused orientation is published.
struct ImuSample {
    uint32_t timestamp_us;
    uint32_t sequence;
    std::array<int16_t, 3> accel;
    std::array<int16_t, 3> gyro;
    int16_t temperature;
};

using ImuBurst = std::array<uint8_t, 15>;
inline constexpr int kAccelRangeG = 16;
inline constexpr int kGyroRangeDps = 2000;

constexpr ImuSample decode_imu_sample(const ImuBurst &burst, uint32_t timestamp_us,
                                      uint32_t sequence, bool big_endian)
{
    const auto decode = [&](unsigned i) {
        const auto hi = static_cast<uint32_t>(burst[i + (big_endian ? 0 : 1)]);
        const auto lo = static_cast<uint32_t>(burst[i + (big_endian ? 1 : 0)]);
        const auto bits = static_cast<int32_t>((hi << 8) | lo);
        return static_cast<int16_t>(bits < 0x8000 ? bits : bits - 0x10000);
    };
    // Ignore burst[0], the byte clocked in while sending the register address.
    return {timestamp_us, sequence, {decode(1), decode(3), decode(5)},
            {decode(7), decode(9), decode(11)}, decode(13)};
}

}  // namespace main1
