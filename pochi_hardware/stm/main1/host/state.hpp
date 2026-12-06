#pragma once

// Host-side view of one cyclic SPI v5 state frame. The wire layout itself is
// defined once, in User/lib/protocol/cyclic_protocol.hpp.
#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "app/joint_layout.hpp"
#include "lib/protocol/cyclic_protocol.hpp"
#include "lib/protocol/robostride02.hpp"

namespace main1::host {

inline constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
inline constexpr float kGravity = 9.80665f;

struct MotorState {
    bool connected = false;       // A fresh position is available.
    float position = kNan;        // Joint angle [rad]: firmware zero and host offset removed.
    float raw_position = kNan;    // Encoder angle [rad] as reported by the motor.
    float velocity = kNan;        // [rad/s], Type 2 feedback (only while the motor is driven)
    float torque = kNan;          // [Nm]
    float temperature = kNan;     // [degC]
    float iq = kNan;              // [A], slow parameter read
    float bus_voltage = kNan;     // [V], slow parameter read
    float slow_velocity = kNan;   // [rad/s], slow parameter read
    int rotation = 0;
    float age_ms = kNan;          // Age of `position` when the frame was built.
    float motion_age_ms = kNan;
    uint8_t mode = 0xff;          // Type 2: 0 reset, 1 calibration, 2 run
    uint8_t run_mode = 0xff;      // 0x7005: 0 = MIT
    uint8_t compact_faults = 0;
    uint32_t faults = 0, warnings = 0;
    uint16_t valid = 0;
    bool selected = false, enabled = false;
};

struct ImuState {
    bool valid = false;
    uint32_t timestamp_us = 0;
    std::array<float, 4> quaternion{kNan, kNan, kNan, kNan};  // w x y z
    std::array<float, 3> gyro{kNan, kNan, kNan};              // rad/s
    std::array<float, 3> accel{kNan, kNan, kNan};             // m/s^2
    float temperature = kNan;                                 // degC
    uint16_t samples = 0;
};

struct PowerFrame {
    uint32_t id = 0;
    std::array<uint8_t, 8> data{};
    float age_ms = kNan;  // NaN = never received or expired
    uint16_t count = 0;
};

struct PowerParam {
    uint16_t index = 0;
    float age_ms = kNan;
    std::array<uint8_t, 4> raw{};
};

struct PowerState {
    uint8_t node_id = 0;
    bool started = false, healthy = false;
    // Raw frames in power::kKinds order: status (03), branches (04), version (05),
    // auto report (06), parameter read echo (07), parameter reply (08).
    std::array<PowerFrame, power::kFrameKinds> frames{};
    std::array<PowerParam, power::kParamCount> params{};
    // Interpretation of the raw frames (manual V1.5; multi-byte fields are
    // big-endian on this board). NaN / empty while the frame is missing.
    float battery_voltage = kNan, motor_voltage = kNan, total_current = kNan, temperature = kNan;
    uint32_t fault_bits = 0;  // Status bytes 5..7 as one 24-bit big-endian value.
    std::array<float, 4> branch_current{kNan, kNan, kNan, kNan};  // AL, AR, LL, LR [A]
    std::string version;
};

struct State {
    uint8_t flags = 0;
    uint16_t sequence = 0, accepted_command = 0, enabled = 0, selected = 0;
    uint32_t stm_time_us = 0;
    std::array<MotorState, cycle::kMotors> motors{};
    ImuState imu{};
    std::array<cycle::BusState, cycle::kBuses> buses{};
    PowerState power{};
    cycle::Counters counters{};
};

using Offsets = std::array<float, cycle::kMotors>;

inline float wrap(float angle) { return std::remainder(angle, 2.0f * motor::kPi); }

inline float age_ms(uint16_t units, float unit_ms)
{
    return units == cycle::kNoAge ? kNan : units * unit_ms;
}

inline MotorState decode_motor(const uint8_t *row, std::size_t slot, float offset)
{
    MotorState m{};
    m.valid = le::u16(row + 10);
    m.mode = static_cast<uint8_t>(row[8] >> 6);
    m.compact_faults = row[8] & 0x3f;
    m.run_mode = row[9];
    m.faults = le::u32(row + 16);
    m.warnings = le::u32(row + 20);
    m.motion_age_ms = age_ms(le::u16(row + 12), 0.1f);
    const float mech_age = age_ms(le::u16(row + 14), 0.1f);
    const bool motion = (m.valid & motor::Motion) && !std::isnan(m.motion_age_ms);
    const bool mech = (m.valid & motor::MechPosition) && !std::isnan(mech_age);
    if (motion) {
        m.velocity = rs02::from_range(rs02::be16(row + 2), 44);
        m.torque = rs02::from_range(rs02::be16(row + 4), 17);
        m.temperature = rs02::be16(row + 6) * 0.1f;
    }
    if (motion && (!mech || m.motion_age_ms <= mech_age)) {
        m.raw_position = rs02::from_range(rs02::be16(row), rs02::kRawPositionLimit);
        m.age_ms = m.motion_age_ms;
    } else if (mech) {
        m.raw_position = le::f32(row + 24);
        m.age_ms = mech_age;
    }
    m.connected = std::isfinite(m.raw_position);
    if (m.connected) {
        m.position = wrap(rs02::joint_position(m.raw_position, layout::kZero[slot]) - offset);
    }
    const auto slow = row[42];
    if (slow & cycle::kHaveIq) m.iq = le::f32(row + 28);
    if (slow & cycle::kHaveVoltage) m.bus_voltage = le::f32(row + 32);
    if (slow & cycle::kHaveVelocity) m.slow_velocity = le::f32(row + 36);
    if (slow & cycle::kHaveRotation) m.rotation = static_cast<int16_t>(le::u16(row + 40));
    return m;
}

inline PowerState decode_power(const cycle::Frame &frame)
{
    PowerState power{};
    const auto *p = frame.data() + cycle::kPowerOffset;
    power.node_id = p[0];
    power.started = (p[1] & 1) != 0;
    power.healthy = (p[1] & 2) != 0;
    for (std::size_t i = 0; i < power.frames.size(); ++i) {
        const auto *row = frame.data() + cycle::kPowerFramesOffset + i * cycle::kPowerFrameBytes;
        auto &out = power.frames[i];
        out.id = le::u32(row);
        std::memcpy(out.data.data(), row + 4, out.data.size());
        out.age_ms = age_ms(le::u16(row + 12), 10.0f);
        out.count = le::u16(row + 14);
    }
    for (std::size_t i = 0; i < power.params.size(); ++i) {
        const auto *row = frame.data() + cycle::kPowerParamsOffset + i * cycle::kPowerParamBytes;
        auto &out = power.params[i];
        out.index = le::u16(row);
        out.age_ms = age_ms(le::u16(row + 2), 100.0f);
        std::memcpy(out.raw.data(), row + 4, out.raw.size());
    }
    const auto be16 = [](const uint8_t *q) { return rs02::be16(q) * 0.01f; };
    if (const auto &status = power.frames[0]; !std::isnan(status.age_ms)) {
        const auto *d = status.data.data();
        power.battery_voltage = be16(d);
        power.motor_voltage = be16(d + 2);
        power.temperature = d[4];
        power.fault_bits = (static_cast<uint32_t>(d[5]) << 16) | (static_cast<uint32_t>(d[6]) << 8) | d[7];
        power.total_current = (status.id & 0xffffu) * 0.01f;
    }
    if (const auto &branches = power.frames[1]; !std::isnan(branches.age_ms)) {
        for (std::size_t i = 0; i < 4; ++i) power.branch_current[i] = be16(branches.data.data() + 2 * i);
    }
    if (const auto &version = power.frames[2]; !std::isnan(version.age_ms)) {
        for (const auto c : version.data) {
            if (c >= 0x20 && c < 0x7f) power.version.push_back(static_cast<char>(c));
        }
    }
    return power;
}

// False if the frame is not a CRC-correct v5 state frame.
inline bool decode_state(const cycle::Frame &frame, const Offsets &offsets, State &out)
{
    const auto *p = frame.data();
    if (p[0] != 'P' || p[1] != 'C' || p[2] != cycle::kVersion || !(p[3] & cycle::kState) ||
        !cycle::crc_ok(frame)) {
        return false;
    }
    State state{};
    state.flags = p[3] & 0x7f;
    state.sequence = le::u16(p + 4);
    state.accepted_command = le::u16(p + 6);
    state.stm_time_us = le::u32(p + 8);
    state.enabled = le::u16(p + 12);
    state.selected = le::u16(p + 14);
    if (!(state.flags & cycle::kScanBuild)) {
        for (std::size_t slot = 0; slot < cycle::kMotors; ++slot) {
            auto &m = state.motors[slot];
            m = decode_motor(p + cycle::kMotorOffset + slot * cycle::kMotorBytes, slot, offsets[slot]);
            m.selected = (state.selected >> slot) & 1;
            m.enabled = (state.enabled >> slot) & 1;
        }
    }
    const auto *imu = p + cycle::kImuOffset;
    state.imu.valid = (state.flags & cycle::kImuValid) != 0;
    state.imu.timestamp_us = le::u32(imu);
    state.imu.samples = le::u16(imu + 46);
    if (state.imu.valid) {
        for (std::size_t i = 0; i < 4; ++i) state.imu.quaternion[i] = le::f32(imu + 4 + 4 * i);
        for (std::size_t i = 0; i < 3; ++i) {
            state.imu.gyro[i] = le::f32(imu + 20 + 4 * i);
            state.imu.accel[i] = le::f32(imu + 32 + 4 * i) * kGravity;
        }
        // ICM-45686: 128 LSB per degC, 0 at 25 degC.
        state.imu.temperature = static_cast<int16_t>(le::u16(imu + 44)) / 128.0f + 25.0f;
    }
    for (std::size_t i = 0; i < cycle::kBuses; ++i) {
        const auto *bus = p + cycle::kBusOffset + i * cycle::kBusBytes;
        state.buses[i] = {bus[0], bus[1], bus[2], bus[3], le::u16(bus + 4), le::u16(bus + 6)};
    }
    state.power = decode_power(frame);
    const auto *counters = p + cycle::kCounterOffset;
    state.counters = {le::u16(counters), le::u16(counters + 2), le::u16(counters + 4)};
    out = state;
    return true;
}

}  // namespace main1::host
