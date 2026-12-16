#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

namespace main1 {

using CanBytes = std::array<uint8_t, 8>;

namespace le {

constexpr uint16_t u16(const uint8_t *p)
{
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}
constexpr uint32_t u32(const uint8_t *p)
{
    return u16(p) | (static_cast<uint32_t>(u16(p + 2)) << 16);
}
constexpr void put16(uint8_t *p, uint16_t value)
{
    p[0] = static_cast<uint8_t>(value);
    p[1] = static_cast<uint8_t>(value >> 8);
}
constexpr void put32(uint8_t *p, uint32_t value)
{
    put16(p, static_cast<uint16_t>(value));
    put16(p + 2, static_cast<uint16_t>(value >> 16));
}
inline float f32(const uint8_t *p)
{
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    const auto bits = u32(p);
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
inline void putf(uint8_t *p, float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    put32(p, bits);
}

}  // namespace le
}  // namespace main1
