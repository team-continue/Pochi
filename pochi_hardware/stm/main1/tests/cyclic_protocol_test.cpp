#include "app/joint_layout.hpp"
#include "lib/protocol/cyclic_protocol.hpp"
#include "lib/protocol/robostride02.hpp"

#include <cassert>
#include <cmath>
#include <cstring>

using namespace main1;

int main()
{
    using namespace cycle;
    using namespace le;
    using motor::kPi;
    const auto decode_pochi = [](const Frame &frame, Command &command) {
        return decode(frame, command, layout::kJointLimits);
    };
    constexpr uint8_t check[]{'1','2','3','4','5','6','7','8','9'};
    assert(crc32(check, sizeof(check)) == 0xcbf43926u);  // same as zlib.crc32

    // ---- frame layout
    static_assert(kFrameBytes == 808 && kMotorOffset == 16 && kMotorBytes == 44);
    static_assert(kImuOffset == 544 && kBusOffset == 592 && kPowerOffset == 616);
    static_assert(kCounterOffset == 788 && kCrcOffset == 804 && kLedOffset == 136);
    static_assert(kVersion == 5);

    // ---- joint layout: slot == CAN node ID, CAN1 = 0-2 and 6-8, CAN2 = 3-5 and 9-11
    static_assert(layout::motor_id(0) == 0 && layout::motor_id(11) == 11);
    static_assert(layout::motor_bus(0) == 1 && layout::motor_bus(2) == 1);
    static_assert(layout::motor_bus(3) == 2 && layout::motor_bus(5) == 2);
    static_assert(layout::motor_bus(6) == 1 && layout::motor_bus(8) == 1);
    static_assert(layout::motor_bus(9) == 2 && layout::motor_bus(11) == 2);
    static_assert(layout::motor_index(1, 6) == 6 && layout::motor_index(2, 9) == 9);
    static_assert(layout::motor_index(1, 3) == kMotors && layout::motor_index(2, 0) == kMotors);
    static_assert(layout::motor_index(1, 12) == kMotors && layout::motor_index(3, 7) == kMotors);
    for (std::size_t bus = 0; bus < layout::kMotorBuses; ++bus) {
        for (const auto slot : layout::kBusSlots[bus]) {
            assert(layout::motor_bus(slot) == bus + 1);
        }
    }
    static_assert(layout::kJointLimits[0] == kPi && layout::kJointLimits[1] == 0.75f * kPi &&
                  layout::kJointLimits[2] == 0.75f * kPi && layout::kJointLimits[9] == kPi);
    static_assert(layout::newer_command(0, 0xffffu) && !layout::newer_command(1, 1) &&
                  !layout::newer_command(99, 100));

    // ---- command: round trip, clamping and every rejection
    Command sent{};
    sent.sequence = 0x5678u;
    sent.enable = 0x0a05;
    sent.leds = {255, 128};
    for (auto &target : sent.targets) target = {0.5f, -1.0f, 14.0f, 0.05f, 2.0f};
    sent.targets[1] = {9.0f, -99.0f, 900.0f, 9.0f, -99.0f};  // far outside every range
    Frame frame{};
    encode_command(frame, sent, layout::kJointLimits);
    Command command{};
    assert(decode_pochi(frame, command));
    assert(command.sequence == 0x5678u && command.enable == 0x0a05 && !command.stop);
    assert((command.leds == LedLevels{255, 128}));
    assert(std::abs(command.targets[11].q - 0.5f) < 1e-4f);
    assert(std::abs(command.targets[11].dq + 1.0f) < 2e-3f);
    assert(std::abs(command.targets[11].kp - 14.0f) < 0.004f);
    assert(std::abs(command.targets[11].kd - 0.05f) < 0.00004f);
    assert(std::abs(command.targets[11].tau - 2.0f) < 1e-3f);
    assert(command.targets[1].q == 0.75f * kPi && command.targets[1].dq == -kDqLimit);
    assert(command.targets[1].kp == kKpLimit && command.targets[1].kd == kKdLimit);
    assert(command.targets[1].tau == -kTauLimit);

    sent.stop = true;
    encode_command(frame, sent, layout::kJointLimits);
    assert(decode_pochi(frame, command) && command.stop);
    sent.stop = false;
    sent.hold = true;
    cycle::encode_command(frame, sent, layout::kJointLimits);
    assert(decode_pochi(frame, command) && command.hold && !command.release && !command.stop);
    sent.hold = false;
    sent.release = true;
    cycle::encode_command(frame, sent, layout::kJointLimits);
    assert(decode_pochi(frame, command) && command.release && !command.hold);
    sent.release = false;
    encode_command(frame, sent, layout::kJointLimits);

    const auto rejected = [&](std::size_t index, uint8_t value, bool refresh_crc) {
        auto copy = frame;
        copy[index] = value;
        if (refresh_crc) finish(copy);
        Command ignored{};
        return !decode_pochi(copy, ignored);
    };
    assert(rejected(kLedOffset, 1, false));       // LED bytes are covered by the CRC
    assert(rejected(2, kVersion - 1, true));      // older protocol version
    assert(rejected(3, kState, true));            // a state frame is not a command
    assert(rejected(3, 8, true));                 // unknown command flag
    assert(rejected(7, 0x1a, true));              // enable bit above motor 11
    assert(rejected(9, 1, true));                 // reserved header bytes
    assert(rejected(kLedOffset + 2, 1, true));    // reserved tail bytes
    assert(rejected(kHeader + 1, 0x80, true) == false);  // 0x80xx is a valid negative value...
    {
        auto copy = frame;                        // ...but exactly 0x8000 is reserved
        put16(copy.data() + kHeader + kTargetBytes, 0x8000);
        finish(copy);
        assert(!decode_pochi(copy, command));
    }

    // ---- RobStride 02 frames (unchanged by the SPI format)
    CanBytes mit_data{};
    const auto id = rs02::mit(5, {1.0f, 0.0f, 500.0f, 5.0f, -17.0f},
                              0, 2 * kPi + 1.0f, mit_data);
    assert(id == 0x01000005u);
    assert(rs02::be16(mit_data.data() + 2) == 32767);
    assert(rs02::be16(mit_data.data() + 4) == 65535);
    assert(rs02::be16(mit_data.data() + 6) == 65535);
    assert(std::abs(rs02::from_range(rs02::be16(mit_data.data()), rs02::kRawPositionLimit)
                    - (2 * kPi + 1.0f)) < 0.001f);
    assert(rs02::addressed(rs02::kRead, 11) == 0x1100fd0bu);
    assert(rs02::read_parameter(rs02::kPosition)[0] == 0x19);

    // ---- state header
    frame.fill(0);
    state_header(frame, kHaveCommand | kAllowMit, 7, 6, 6500, 0x802, 0xc03);
    assert(frame[0] == 'P' && frame[1] == 'C' && frame[2] == kVersion);
    assert(frame[3] == (kState | kHaveCommand | kAllowMit));
    assert(u16(frame.data() + 4) == 7 && u16(frame.data() + 6) == 6);
    assert(u32(frame.data() + 8) == 6500);
    assert(u16(frame.data() + 12) == 0x802 && u16(frame.data() + 14) == 0xc03);
    assert(!decode_pochi(frame, command));  // and it can never be taken for a command

    // ---- motor row: raw feedback is passed through, ages are relative to "now"
    motor::Feedback motor{};
    motor.mode = 2;
    motor.compact_faults = 5;
    motor.run_mode = 0;
    motor.valid = motor::Motion | motor::MechPosition | motor::FaultReport;
    motor.motion_us = 2000;
    motor.mech_position_us = 4000;
    motor.motion_data = {1, 2, 3, 4, 5, 6, 7, 8};
    motor.fault_data = {0xef, 0xcd, 0xab, 0x89, 0x44, 0x33, 0x22, 0x11};
    motor.mech_position_bits = 0x3f800000;  // 1.0f
    motor.iq_bits = 0xc0000000;             // -2.0f
    motor.voltage_bits = 0x41c00000;        // 24.0f
    motor.velocity_bits = 0x3f000000;       // 0.5f
    motor.rotation = static_cast<uint16_t>(-3);
    motor.slow_valid = kHaveIq | kHaveVoltage;
    auto *row = frame.data() + kMotorOffset + 6 * kMotorBytes;
    encode_motor(row, motor, 6500);
    assert(std::memcmp(row, motor.motion_data.data(), 8) == 0);
    assert(row[8] == 0x85 && row[9] == 0);
    assert(u16(row + 10) == (motor::Motion | motor::MechPosition | motor::FaultReport));
    assert(u16(row + 12) == 45 && u16(row + 14) == 25);  // 100 us units
    assert(u32(row + 16) == 0x89abcdefu && u32(row + 20) == 0x11223344u);
    assert(f32(row + 24) == 1.0f && f32(row + 28) == -2.0f && f32(row + 32) == 24.0f &&
           f32(row + 36) == 0.5f);
    assert(static_cast<int16_t>(u16(row + 40)) == -3 && row[42] == (kHaveIq | kHaveVoltage));
    motor.valid = 0;
    encode_motor(row, motor, 6500);
    assert(u16(row + 12) == kNoAge && u16(row + 14) == kNoAge);  // nothing fresh: no age
    motor.valid = motor::Motion;
    encode_motor(row, motor, 2000 + 100u * 70000u);
    assert(u16(row + 12) == kNoAge - 1);  // saturates below the "none" marker

    // ---- IMU, buses, counters
    ImuOrientation pose{};
    pose.timestamp_us = 99;
    pose.q = {0.5f, -0.5f, 0.5f, -0.5f};
    pose.gyro = {0.1f, 0.2f, 0.3f};
    pose.accel = {0.0f, 0.0f, 1.0f};
    pose.temperature = -7;
    pose.samples = 8;
    encode_imu(frame, pose);
    assert(!(frame[3] & kImuValid));  // not valid: the flag stays clear
    pose.valid = true;
    encode_imu(frame, pose);
    const auto *imu = frame.data() + kImuOffset;
    assert(frame[3] & kImuValid);
    assert(u32(imu) == 99 && f32(imu + 4) == 0.5f && f32(imu + 16) == -0.5f);
    assert(f32(imu + 20) == 0.1f && f32(imu + 28) == 0.3f && f32(imu + 40) == 1.0f);
    assert(static_cast<int16_t>(u16(imu + 44)) == -7 && u16(imu + 46) == 8);

    encode_bus(frame, 1, {12, 34, 3, kBusStarted | kBusWarning, 2, 9});
    const auto *bus = frame.data() + kBusOffset + kBusBytes;
    assert(bus[0] == 12 && bus[1] == 34 && bus[2] == 3 && bus[3] == (kBusStarted | kBusWarning));
    assert(u16(bus + 4) == 2 && u16(bus + 6) == 9);
    assert(frame[kBusOffset] == 0 && frame[kBusOffset + 2 * kBusBytes] == 0);

    encode_counters(frame, {3, 4, 250});
    assert(u16(frame.data() + kCounterOffset) == 3 && u16(frame.data() + kCounterOffset + 2) == 4 &&
           u16(frame.data() + kCounterOffset + 4) == 250);

    // ---- Power Board: raw frames per type, parameters, expiry
    constexpr auto power_id = power::kDefaultId;
    static_assert(power::query_id(power_id) == 0x020000aa);
    static_assert(power::request_id(power::kVersion, power_id) == 0x050000aa);
    static_assert(power::query_data(false)[0] == 0 && power::query_data(true)[0] == 0xca);
    static_assert(power::read_param_data(0x8001)[0] == 0x01 && power::read_param_data(0x8001)[1] == 0x80);
    power::Snapshot board;
    const CanBytes data{1, 2, 3, 4, 5, 6, 7, 8};
    assert(!board.receive(power_id, 0x03ab1234, data, 5000));   // another node
    assert(!board.receive(power_id, 0x01aa1234, data, 5000));   // a type we do not keep
    assert(board.receive(power_id, 0x03aa1234, data, 10000));
    assert(board.receive(power_id, 0x03aa1234, data, 20000));
    assert(board.receive(power_id, 0x04aa0000, {0, 1, 2, 3, 4, 5, 6, 7}, 25000));
    // A parameter read comes back as Type 07: index (LE), then the value in bytes 4..7.
    assert(board.receive(power_id, 0x07aa0000, {0x01, 0x80, 0, 0, 0x00, 0x00, 0xc8, 0x41}, 30000));
    assert(board.receive(power_id, 0x08aa0000, {0x06, 0x60, 0, 0, 0xaa, 0, 0, 0}, 30000));
    encode_power(frame, board, power_id, 40000, true, true);
    const auto *block = frame.data() + kPowerOffset;
    assert(block[0] == power_id && block[1] == 3);
    const auto *status = frame.data() + kPowerFramesOffset;
    assert(u32(status) == 0x03aa1234 && std::memcmp(status + 4, data.data(), 8) == 0);
    assert(u16(status + 12) == 2 && u16(status + 14) == 2);  // 20 ms old, received twice
    const auto *branches = status + kPowerFrameBytes;
    assert(u32(branches) == 0x04aa0000 && u16(branches + 12) == 1 && u16(branches + 14) == 1);
    const auto *version = status + 2 * kPowerFrameBytes;
    assert(u16(version + 12) == kNoAge && u16(version + 14) == 0);  // never received
    const auto *params = frame.data() + kPowerParamsOffset;
    for (std::size_t i = 0; i < power::kParamCount; ++i) {
        assert(u16(params + i * kPowerParamBytes) == power::kParams[i]);
    }
    const auto *over_current = params + 6 * kPowerParamBytes;  // 0x8001
    assert(u16(over_current + 2) == 0 && f32(over_current + 4) == 25.0f);
    const auto *power_node = params + 4 * kPowerParamBytes;    // 0x6006
    assert(u16(power_node + 2) == 0 && power_node[4] == 0xaa);
    assert(u16(params + 2) == kNoAge);                         // 0x6001 not read yet

    board.expire(20000 + power::kExpiryUs, true);  // telemetry expires, parameters stay
    encode_power(frame, board, power_id, 20000 + power::kExpiryUs, true, true);
    assert(u16(status + 12) == kNoAge && u16(status + 14) == 2);
    assert(u16(branches + 12) != kNoAge && u16(over_current + 2) != kNoAge);
    board.expire(400000, false);                   // CAN3 down: nothing is trusted
    encode_power(frame, board, power_id, 400000, true, false);
    assert(block[1] == 1 && u16(branches + 12) == kNoAge && u16(over_current + 2) == kNoAge);

    finish(frame);
    assert(crc_ok(frame));
    frame[kPowerOffset] ^= 1;
    assert(!crc_ok(frame));
}
