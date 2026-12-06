#pragma once

#include <array>
#include "lib/imu/imu_attitude.hpp"
#include "lib/protocol/motor_types.hpp"
#include "lib/protocol/power_board_protocol.hpp"

namespace main1::cycle {

constexpr std::size_t kMotors = 12;
constexpr std::size_t kHeader = 16;
constexpr std::size_t kTargetBytes = 10;
constexpr std::size_t kLedOffset = kHeader + kMotors * kTargetBytes;
constexpr std::size_t kMotorBytes = 10;
constexpr std::size_t kImuOffset = kHeader + kMotors * kMotorBytes;
constexpr std::size_t kDiagOffset = kImuOffset + 20;
constexpr std::size_t kPowerOffset = kDiagOffset + 8;
constexpr std::size_t kCrcOffset = kPowerOffset + 24;
constexpr uint16_t kAll = (1u << kMotors) - 1;
constexpr uint8_t kVersion = 4;
constexpr uint8_t kCommand = 0;
constexpr uint8_t kState = 0x80;
constexpr uint8_t kStop = 1;
constexpr uint8_t kImuValid = 1u << 4;
constexpr uint8_t kNoMotorAge = 0x3f;
constexpr uint8_t kMechanical = 1u << 6;
constexpr uint8_t kDetailedFault = 1u << 7;
enum DiagKind : uint8_t { NoDiag, Fault, Parameter, ParameterError, Counters,
                          ScanSeen, ScanBus };  // MAIN1_CAN_SCAN builds only

using Frame = std::array<uint8_t, kCrcOffset + 4>;
static_assert(Frame{}.size() == 192);
using LedLevels = std::array<uint8_t, 2>;

struct Command {
    uint16_t sequence = 0;
    uint16_t enable = 0;
    bool stop = false;
    std::array<motor::Target, kMotors> targets{};
    LedLevels leds{};
};

constexpr std::array<uint32_t, 16> crc_table()
{
    std::array<uint32_t, 16> table{};
    for (uint32_t i = 0; i < table.size(); ++i) {
        auto crc = i;
        for (unsigned j = 0; j < 4; ++j) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
        }
        table[i] = crc;
    }
    return table;
}
inline uint32_t crc32(const uint8_t *data, std::size_t size)
{
    constexpr auto table = crc_table();
    uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        crc = (crc >> 4) ^ table[crc & 15u];
        crc = (crc >> 4) ^ table[crc & 15u];
    }
    return ~crc;
}

inline void header(Frame &frame, uint8_t direction, uint8_t flags, uint16_t sequence)
{
    frame[0] = 'P'; frame[1] = 'C'; frame[2] = kVersion; frame[3] = direction | flags;
    le::put16(frame.data() + 4, sequence);
}
inline void state_header(Frame &frame, uint8_t flags, uint16_t sequence, uint16_t ack,
                         uint32_t now, uint16_t enabled, uint16_t motor_buses)
{
    header(frame, kState, flags, sequence);
    le::put16(frame.data() + 6, ack);
    le::put32(frame.data() + 8, now);
    le::put16(frame.data() + 12, enabled | (motor_buses << 12));
}
inline void finish(Frame &frame)
{
    le::put32(frame.data() + kCrcOffset, crc32(frame.data(), kCrcOffset));
}
inline bool decode(const Frame &frame, Command &output, const std::array<float, kMotors> &limits)
{
    const auto *p = frame.data();
    const auto flags = p[3];
    const auto mask = le::u16(p + 6);
    if (p[0] != 'P' || p[1] != 'C' || p[2] != kVersion ||
        (flags & ~kStop) != 0 || (mask & ~kAll) != 0 ||
        le::u32(p + 8) != 0 || le::u32(p + 12) != 0 ||
        le::u32(p + kCrcOffset) != crc32(p, kCrcOffset)) {
        return false;
    }
    Command candidate{};
    candidate.sequence = le::u16(p + 4);
    candidate.enable = mask;
    candidate.stop = (flags & kStop) != 0;
    for (std::size_t i = 0; i < kMotors; ++i) {
        const auto *row = p + kHeader + i * kTargetBytes;
        const auto q = le::u16(row), dq = le::u16(row + 2), tau = le::u16(row + 8);
        if (q == 0x8000 || dq == 0x8000 || tau == 0x8000) {
            return false;
        }
        const auto signed_scaled = [](uint16_t bits, float limit) {
            const int32_t n = bits < 0x8000 ? bits : static_cast<int32_t>(bits) - 65536;
            return (static_cast<float>(n) / 32767.0f) * limit;
        };
        candidate.targets[i] = {signed_scaled(q, limits[i]), signed_scaled(dq, 44),
                                (le::u16(row + 4) / 65535.0f) * 500,
                                (le::u16(row + 6) / 65535.0f) * 5, signed_scaled(tau, 17)};
    }
    candidate.leds = {p[kLedOffset], p[kLedOffset + 1]};
    for (auto i = kLedOffset + candidate.leds.size(); i < kCrcOffset; ++i) {
        if (frame[i] != 0) {
            return false;
        }
    }
    output = candidate;
    return true;
}

inline void encode_motor(uint8_t *row, const motor::Feedback &m, uint16_t valid, uint32_t mech_us,
                         uint32_t now)
{
    uint8_t age = kNoMotorAge;
    if ((valid & motor::Motion) &&
        (!(valid & motor::MechPosition) || now - m.motion_us <= now - mech_us)) {
        std::memcpy(row, m.motion_data.data(), m.motion_data.size());
        age = static_cast<uint8_t>((now - m.motion_us) / 2000);
    } else if (valid & motor::MechPosition) {
        le::put32(row, m.mech_position_bits);  // Raw Type 17 position, already FP32.
        age = kMechanical | static_cast<uint8_t>((now - mech_us) / 2000);
    }
    row[8] = static_cast<uint8_t>(((m.mode & 3u) << 6) | m.compact_faults);
    row[9] = age | (m.faults != 0 ? kDetailedFault : 0);
}

inline void encode_diagnostic(Frame &frame, DiagKind kind, uint8_t slot, uint8_t age_10ms,
                              const CanBytes &data)
{
    frame[14] = static_cast<uint8_t>((kind << 4) | (slot & 15));
    frame[15] = age_10ms;
    std::memcpy(frame.data() + kDiagOffset, data.data(), data.size());
}

inline void encode_imu(Frame &frame, const ImuOrientation &pose)
{
    auto *p = frame.data() + kImuOffset;
    le::put32(p, pose.timestamp_us);
    le::putf(p + 4, pose.q.w); le::putf(p + 8, pose.q.x);
    le::putf(p + 12, pose.q.y); le::putf(p + 16, pose.q.z);
    if (pose.valid) frame[3] |= kImuValid;
}

inline void encode_power(Frame &frame, const power::Snapshot &snapshot, uint8_t id, uint32_t now,
                         bool healthy)
{
    auto *p = frame.data() + kPowerOffset;
    const auto &status = snapshot.status();
    const auto &branches = snapshot.branches();
    std::memcpy(p, status.data.data(), status.data.size());
    std::memcpy(p + 8, branches.data.data(), branches.data.size());
    le::put32(p + 16, snapshot.status_id());  // Retain the entire arbitration ID.
    const auto age = [&](const power::Snapshot::Sample &sample) {
        const auto delta = now - sample.timestamp;
        return static_cast<uint8_t>(healthy && sample.valid && delta < power::kExpiryUs
                                        ? delta / 10000 : 255);
    };
    p[20] = age(status);
    p[21] = age(branches);
    p[22] = (p[20] != 255 ? 1 : 0) | (p[21] != 255 ? 2 : 0) | (healthy ? 4 : 0);
    p[23] = id;
    frame[13] = static_cast<uint8_t>((frame[13] & ~0x40u) | (healthy ? 0x40u : 0));
}

}  // namespace main1::cycle
