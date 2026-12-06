#include "app/joint_layout.hpp"
#include "lib/protocol/cyclic_protocol.hpp"
#include "lib/protocol/robostride02.hpp"

#include <cassert>
#include <cmath>

using namespace main1;

int main()
{
    using namespace cycle;
    using namespace le;
    using motor::kPi;
    using motor::Motion;
    using motor::MechPosition;
    const auto decode_pochi = [](const Frame &frame, Command &command) {
        return decode(frame, command, layout::kJointLimits);
    };
    constexpr uint8_t check[]{'1','2','3','4','5','6','7','8','9'};
    assert(crc32(check, sizeof(check)) == 0xcbf43926u);

    Frame frame{};
    header(frame, kCommand, 0, 0x5678u);
    for (std::size_t i = 0; i < kMotors; ++i) {
        auto *row = frame.data() + kHeader + kTargetBytes * i;
        put16(row + 4, 1835);
        put16(row + 6, 655);
    }
    finish(frame);
    assert(u32(frame.data() + kCrcOffset) == 0xc4e3f9f6u);  // Python zlib golden
    Command command{};
    assert(decode_pochi(frame, command) && !command.enable && command.sequence == 0x5678u);
    assert(std::abs(command.targets[11].kp - 14.0f) < 0.004f);
    assert(std::abs(command.targets[11].kd - 0.05f) < 0.00004f);
    static_assert(kLedOffset == 136 && kCrcOffset == 188);
    frame[kLedOffset] = 255;
    frame[kLedOffset + 1] = 128;
    assert(!decode_pochi(frame, command));  // LED bytes are covered by CRC.
    finish(frame);
    assert((decode_pochi(frame, command) && command.leds == LedLevels{255, 128}));
    frame[kLedOffset + 2] = 1;
    finish(frame);
    assert(!decode_pochi(frame, command));  // Only the two LED bytes were added.
    frame[kLedOffset + 2] = 0;
    finish(frame);
    frame[9] = 1;
    finish(frame);
    assert(!decode_pochi(frame, command));  // Command header has reserved zero bytes.
    frame[9] = 0;
    auto *target = frame.data() + kHeader + kTargetBytes;
    put16(target, 32767);
    put16(target + 2, 0x8001);
    finish(frame);
    assert(decode_pochi(frame, command));
    assert(command.targets[1].q == 0.75f * kPi && command.targets[1].dq == -44);
    assert(command.targets[1].tau == 0);
    put16(target, 0x8000);
    finish(frame);
    assert(!decode_pochi(frame, command));  // Reserved signed value, even with correct CRC.
    static_assert(layout::newer_command(0, 0xffffu) && !layout::newer_command(1, 1) &&
                  !layout::newer_command(99, 100));

    static_assert(layout::motor_bus(0) == 1 && layout::motor_bus(5) == 1);
    static_assert(layout::motor_bus(6) == 2 && layout::motor_bus(11) == 2);
    static_assert(layout::motor_id(0) == 1 && layout::motor_id(11) == 12);
    static_assert(layout::motor_index(1, 6) == 5 && layout::motor_index(2, 7) == 6);
    static_assert(layout::motor_index(1, 7) == kMotors && layout::motor_index(2, 6) == kMotors);
    static_assert(layout::motor_index(1, 0) == kMotors && layout::motor_index(2, 13) == kMotors &&
                  layout::motor_index(3, 7) == kMotors);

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

    frame.fill(0);
    state_header(frame, 1, 7, 6, 6500, 0x802, 3);
    assert(u16(frame.data() + 6) == 6 && u32(frame.data() + 8) == 6500 &&
           u16(frame.data() + 12) == 0x3802);
    motor::Feedback motor{};
    motor.faults = 0x89abcdef;
    motor.mode = 2;
    motor.compact_faults = 5;
    motor.motion_us = 2000;
    motor.motion_data = {1,2,3,4,5,6,7,8};
    auto *row = frame.data() + kHeader;
    encode_motor(row, motor, Motion | MechPosition, 1999, 6500);
    assert(std::memcmp(row, motor.motion_data.data(), motor.motion_data.size()) == 0);
    assert(row[8] == 0x85 && row[9] == (kDetailedFault | 2));
    motor.mech_position_bits = 0x3f800000;
    row = frame.data() + kHeader + kMotorBytes;
    encode_motor(row, motor, Motion | MechPosition, 5000, 6500);
    assert(f32(row) == 1 && u32(row + 4) == 0);
    assert(row[9] == (kDetailedFault | kMechanical));
    row += kMotorBytes;
    encode_motor(row, motor, 0, 0, 6500);
    assert(row[9] == (kDetailedFault | kNoMotorAge));

    encode_diagnostic(frame, Fault, 2, 10, motor.motion_data);
    encode_imu(frame, {99, {0.5f, -0.5f, 0.5f, -0.5f}, true});
    assert(frame[14] == 0x12 && frame[15] == 10 && u32(frame.data() + kDiagOffset + 4) == 0x08070605);
    assert(u32(frame.data() + kImuOffset) == 99 && f32(frame.data() + kImuOffset + 16) == -0.5f);
    assert(frame[3] == (kState | kImuValid | 1));

    constexpr auto power_id = power::kDefaultId;
    static_assert(power::query_id(power_id) == 0x020000aa);
    static_assert(power::query_data(false)[0] == 0 && power::query_data(true)[0] == 0xca);
    power::Snapshot board;
    assert(!board.receive(power_id, 0x03ab1234, motor.motion_data, 5000));
    assert(!board.receive(power_id, 0x05aa1234, motor.motion_data, 5000));
    assert(board.receive(power_id, 0x03aa1234, motor.motion_data, 0xfffffff0u));
    assert(board.receive(power_id, 0x04aa0000, {0,1,2,3,4,5,6,7}, 15000));
    encode_power(frame, board, power_id, 20000, true);
    assert(u16(frame.data() + 12) == 0x7802);
    const auto *power_row = frame.data() + kPowerOffset;
    assert(u32(power_row) == 0x04030201 && u32(power_row + 12) == 0x07060504);
    assert(u32(power_row + 16) == 0x03aa1234);
    assert(power_row[20] == 2 && power_row[21] == 0 && power_row[22] == 7 &&
           power_row[23] == power_id);
    board.expire(300000, true);
    encode_power(frame, board, power_id, 300000, true);
    assert(power_row[20] == 255 && power_row[21] == 28 && power_row[22] == 6);
    board.expire(300001, false);
    encode_power(frame, board, power_id, 300002, true);
    assert(power_row[20] == 255 && power_row[21] == 255 && power_row[22] == 4);
    encode_power(frame, board, power_id, 300002, false);
    assert(u16(frame.data() + 12) == 0x3802 && power_row[22] == 0);
}
