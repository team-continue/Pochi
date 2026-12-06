#pragma once

#include <array>

#include "lib/imu/imu_attitude.hpp"
#include "lib/protocol/motor_types.hpp"
#include "lib/protocol/power_board_protocol.hpp"

// Cyclic SPI frame v5, shared verbatim by the STM32 firmware and the Orin host
// library (host/). Both directions are kFrameBytes long, little-endian, and end
// in a CRC32. Motor slots are the CAN node IDs 0..11.
//
// Orin -> STM (command)
//   0  'P' 'C' version flags(bit0 STOP, bit1 HOLD, bit2 RELEASE)
//   4  u16 sequence, u16 enable mask, 8 zero bytes
//   16 12 x 10: i16 q, i16 dq, u16 kp, u16 kd, i16 tau (scaled, see decode)
//   136 two LED levels; everything up to the CRC is zero
// STM -> Orin (state)
//   0  'P' 'C' version 0x80|flags
//   4  u16 state sequence, u16 accepted command sequence, u32 TIM5 microseconds
//   12 u16 enabled mask, u16 selected mask
//   16 12 x 44 motor rows, 544 IMU, 592 3 x 8 CAN buses, 616 Power Board,
//   788 counters, 804 CRC32
namespace main1::cycle {

constexpr std::size_t kMotors = 12;
constexpr std::size_t kFrameBytes = 808;
constexpr std::size_t kHeader = 16;
constexpr std::size_t kTargetBytes = 10;
constexpr std::size_t kLedOffset = kHeader + kMotors * kTargetBytes;

constexpr std::size_t kMotorOffset = kHeader;
constexpr std::size_t kMotorBytes = 44;
constexpr std::size_t kImuOffset = kMotorOffset + kMotors * kMotorBytes;
constexpr std::size_t kImuBytes = 48;
constexpr std::size_t kBusOffset = kImuOffset + kImuBytes;
constexpr std::size_t kBuses = 3;  // CAN1, CAN2 (motors), CAN3 (Power Board)
constexpr std::size_t kBusBytes = 8;
constexpr std::size_t kPowerOffset = kBusOffset + kBuses * kBusBytes;
constexpr std::size_t kPowerFrameBytes = 16;
constexpr std::size_t kPowerParamBytes = 8;
constexpr std::size_t kPowerFramesOffset = kPowerOffset + 4;
constexpr std::size_t kPowerParamsOffset =
    kPowerFramesOffset + power::kFrameKinds * kPowerFrameBytes;
constexpr std::size_t kCounterOffset =
    kPowerParamsOffset + power::kParamCount * kPowerParamBytes;
constexpr std::size_t kCounterBytes = 16;
constexpr std::size_t kCrcOffset = kCounterOffset + kCounterBytes;
static_assert(kCrcOffset + 4 == kFrameBytes);

constexpr uint16_t kAll = (1u << kMotors) - 1;
constexpr uint8_t kVersion = 5;
constexpr uint8_t kCommand = 0;
constexpr uint8_t kState = 0x80;
// Command flags (byte 3). kHoldRequest freezes the targets of the armed motors;
// kRelease, with enable = 0, is the explicit torque-off that ends a hold.
constexpr uint8_t kStop = 1, kHoldRequest = 2, kRelease = 4;
// State flags (byte 3, below the direction bit).
constexpr uint8_t kHaveCommand = 1u << 0, kCommandFresh = 1u << 1, kAllowMit = 1u << 2,
                  kRequireZero = 1u << 3, kImuValid = 1u << 4, kScanBuild = 1u << 5,
                  // The targets are frozen after an error; see MotorBus::hold.
                  kHold = 1u << 6;
constexpr uint16_t kNoAge = 0xffff;
// Bus block flags.
constexpr uint8_t kBusErrorPassive = 1, kBusWarning = 2, kBusOff = 4, kBusStarted = 8;
// Motor row byte 42: which slow parameters are fresh.
constexpr uint8_t kHaveIq = 1, kHaveVoltage = 2, kHaveVelocity = 4, kHaveRotation = 8,
                  kHaveRunMode = 16;

using Frame = std::array<uint8_t, kFrameBytes>;
using LedLevels = std::array<uint8_t, 2>;

struct Command {
    uint16_t sequence = 0;
    uint16_t enable = 0;
    bool stop = false, hold = false, release = false;
    std::array<motor::Target, kMotors> targets{};
    LedLevels leds{};
};

struct BusState {
    uint8_t tec = 0, rec = 0, last_error = 0, flags = 0;
    uint16_t recoveries = 0, rx_lost = 0;
};

struct Counters {
    uint16_t rejected = 0, transport_errors = 0, loop_max_us = 0;
};

// Fixed ranges of the command row; kq is the per-joint position limit.
constexpr float kDqLimit = 44, kKpLimit = 500, kKdLimit = 5, kTauLimit = 17;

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

inline void finish(Frame &frame)
{
    le::put32(frame.data() + kCrcOffset, crc32(frame.data(), kCrcOffset));
}

inline bool crc_ok(const Frame &frame)
{
    return le::u32(frame.data() + kCrcOffset) == crc32(frame.data(), kCrcOffset);
}

// ---------------------------------------------------------------- command ---

inline uint16_t scale_signed(float value, float limit)
{
    const float clipped = value < -limit ? -limit : value > limit ? limit : value;
    const auto n = static_cast<int32_t>(clipped / limit * 32767.0f + (clipped < 0 ? -0.5f : 0.5f));
    return static_cast<uint16_t>(n);
}

inline uint16_t scale_unsigned(float value, float limit)
{
    const float clipped = value < 0 ? 0 : value > limit ? limit : value;
    return static_cast<uint16_t>(clipped / limit * 65535.0f + 0.5f);
}

inline void encode_command(Frame &frame, const Command &command,
                           const std::array<float, kMotors> &limits)
{
    frame.fill(0);
    header(frame, kCommand,
           static_cast<uint8_t>((command.stop ? kStop : 0) | (command.hold ? kHoldRequest : 0) |
                                (command.release ? kRelease : 0)),
           command.sequence);
    le::put16(frame.data() + 6, command.enable);
    for (std::size_t i = 0; i < kMotors; ++i) {
        auto *row = frame.data() + kHeader + i * kTargetBytes;
        const auto &t = command.targets[i];
        le::put16(row, scale_signed(t.q, limits[i]));
        le::put16(row + 2, scale_signed(t.dq, kDqLimit));
        le::put16(row + 4, scale_unsigned(t.kp, kKpLimit));
        le::put16(row + 6, scale_unsigned(t.kd, kKdLimit));
        le::put16(row + 8, scale_signed(t.tau, kTauLimit));
    }
    frame[kLedOffset] = command.leds[0];
    frame[kLedOffset + 1] = command.leds[1];
    finish(frame);
}

inline bool decode(const Frame &frame, Command &output, const std::array<float, kMotors> &limits)
{
    const auto *p = frame.data();
    const auto flags = p[3];
    const auto mask = le::u16(p + 6);
    if (p[0] != 'P' || p[1] != 'C' || p[2] != kVersion ||
        (flags & ~(kStop | kHoldRequest | kRelease)) != 0 || (mask & ~kAll) != 0 ||
        le::u32(p + 8) != 0 || le::u32(p + 12) != 0 || !crc_ok(frame)) {
        return false;
    }
    Command candidate{};
    candidate.sequence = le::u16(p + 4);
    candidate.enable = mask;
    candidate.stop = (flags & kStop) != 0;
    candidate.hold = (flags & kHoldRequest) != 0;
    candidate.release = (flags & kRelease) != 0;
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
        candidate.targets[i] = {signed_scaled(q, limits[i]), signed_scaled(dq, kDqLimit),
                                (le::u16(row + 4) / 65535.0f) * kKpLimit,
                                (le::u16(row + 6) / 65535.0f) * kKdLimit,
                                signed_scaled(tau, kTauLimit)};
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

// ------------------------------------------------------------------ state ---

inline void state_header(Frame &frame, uint8_t flags, uint16_t sequence, uint16_t ack,
                         uint32_t now, uint16_t enabled, uint16_t selected)
{
    header(frame, kState, flags, sequence);
    le::put16(frame.data() + 6, ack);
    le::put32(frame.data() + 8, now);
    le::put16(frame.data() + 12, enabled);
    le::put16(frame.data() + 14, selected);
}

inline uint16_t age_units(uint32_t delta_us, uint32_t unit_us)
{
    const auto units = delta_us / unit_us;
    return static_cast<uint16_t>(units < kNoAge ? units : kNoAge - 1);
}

// Motor row (44 bytes):
//   0  raw Type 2 feedback payload (big-endian position, velocity, torque, temperature)
//   8  mode << 6 | compact fault bits from the Type 2 arbitration ID
//   9  run_mode parameter (0xff = unknown)
//   10 u16 motor::Flags that are still fresh
//   12 u16 age of the Type 2 feedback, 100 us units (kNoAge = none)
//   14 u16 age of the Type 17 mechanical position, 100 us units
//   16 raw Type 21 fault payload
//   24 f32 mechanical position, 28 f32 iq, 32 f32 bus voltage, 36 f32 velocity
//   40 i16 rotation count, 42 slow-parameter validity bits
inline void encode_motor(uint8_t *row, const motor::Feedback &m, uint32_t now)
{
    const auto valid = m.valid;
    std::memcpy(row, m.motion_data.data(), m.motion_data.size());
    row[8] = static_cast<uint8_t>(((m.mode & 3u) << 6) | m.compact_faults);
    row[9] = m.run_mode;
    le::put16(row + 10, valid);
    le::put16(row + 12, (valid & motor::Motion) ? age_units(now - m.motion_us, 100) : kNoAge);
    le::put16(row + 14,
              (valid & motor::MechPosition) ? age_units(now - m.mech_position_us, 100) : kNoAge);
    std::memcpy(row + 16, m.fault_data.data(), m.fault_data.size());
    le::put32(row + 24, m.mech_position_bits);
    le::put32(row + 28, m.iq_bits);
    le::put32(row + 32, m.voltage_bits);
    le::put32(row + 36, m.velocity_bits);
    le::put16(row + 40, m.rotation);
    row[42] = m.slow_valid;
}

// IMU block (48 bytes): u32 sample time, quaternion wxyz, gyro xyz [rad/s],
// acceleration xyz [g], i16 raw temperature, u16 number of averaged samples.
inline void encode_imu(Frame &frame, const ImuOrientation &pose)
{
    auto *p = frame.data() + kImuOffset;
    le::put32(p, pose.timestamp_us);
    le::putf(p + 4, pose.q.w); le::putf(p + 8, pose.q.x);
    le::putf(p + 12, pose.q.y); le::putf(p + 16, pose.q.z);
    for (std::size_t i = 0; i < 3; ++i) {
        le::putf(p + 20 + 4 * i, pose.gyro[i]);
        le::putf(p + 32 + 4 * i, pose.accel[i]);
    }
    le::put16(p + 44, static_cast<uint16_t>(pose.temperature));
    le::put16(p + 46, pose.samples);
    if (pose.valid) frame[3] |= kImuValid;
}

inline void encode_bus(Frame &frame, std::size_t index, const BusState &bus)
{
    auto *p = frame.data() + kBusOffset + index * kBusBytes;
    p[0] = bus.tec; p[1] = bus.rec; p[2] = bus.last_error; p[3] = bus.flags;
    le::put16(p + 4, bus.recoveries);
    le::put16(p + 6, bus.rx_lost);
}

// Power Board block:
//   0  node ID, 1 flags (bit0 CAN3 started, bit1 CAN3 not bus-off), 2 zero bytes
//   4  kFrameKinds x 16: u32 arbitration ID, 8 raw payload bytes,
//      u16 age in 10 ms units (kNoAge = never or expired), u16 frame count
//   then kParamCount x 8: u16 index, u16 age in 100 ms units, 4 raw value bytes
inline void encode_power(Frame &frame, const power::Snapshot &snapshot, uint8_t id, uint32_t now,
                         bool started, bool healthy)
{
    auto *p = frame.data() + kPowerOffset;
    p[0] = id;
    p[1] = static_cast<uint8_t>((started ? 1 : 0) | (healthy ? 2 : 0));
    for (std::size_t i = 0; i < power::kFrameKinds; ++i) {
        const auto &sample = snapshot.frame(i);
        auto *row = frame.data() + kPowerFramesOffset + i * kPowerFrameBytes;
        le::put32(row, sample.id);
        std::memcpy(row + 4, sample.data.data(), sample.data.size());
        le::put16(row + 12, sample.valid ? age_units(now - sample.timestamp, 10000) : kNoAge);
        le::put16(row + 14, sample.count);
    }
    for (std::size_t i = 0; i < power::kParamCount; ++i) {
        const auto &param = snapshot.parameter(i);
        auto *row = frame.data() + kPowerParamsOffset + i * kPowerParamBytes;
        le::put16(row, power::kParams[i]);
        le::put16(row + 2, param.valid ? age_units(now - param.timestamp, 100000) : kNoAge);
        std::memcpy(row + 4, param.value.data(), param.value.size());
    }
}

// Counters: u16 rejected commands, u16 SPI transport errors, u16 slowest main
// loop pass in microseconds since the previous frame.
inline void encode_counters(Frame &frame, const Counters &counters)
{
    auto *p = frame.data() + kCounterOffset;
    le::put16(p, counters.rejected);
    le::put16(p + 2, counters.transport_errors);
    le::put16(p + 4, counters.loop_max_us);
}

}  // namespace main1::cycle
