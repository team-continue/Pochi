#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "lib/imu/imu_attitude.hpp"
#include "lib/check.hpp"

namespace main1 {

struct Diagnostics {
    Check imu = Check::Pending;
    uint8_t who_am_i = 0;
    std::array<Check, 3> can{};
};

namespace wire {

inline constexpr uint8_t kVersion = 2;
inline constexpr std::size_t kCrcOffset = 30;
using Frame = std::array<uint8_t, kCrcOffset + 2>;
enum class Op : uint8_t {
    Ping = 0x01, ReadAttitude = 0x02, Ready = 0x80, Pong = 0x81,
    Attitude = 0x82, BadRequest = 0xff,
};

constexpr uint16_t crc16(const uint8_t *data, std::size_t size)
{
    uint16_t crc = 0xffff;
    for (std::size_t i = 0; i < size; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (unsigned bit = 0; bit < 8; ++bit) {
            crc = static_cast<uint16_t>((crc << 1) ^ ((crc & 0x8000) ? 0x1021 : 0));
        }
    }
    return crc;
}

constexpr void put_u32(Frame &frame, std::size_t offset, uint32_t value)
{
    for (unsigned i = 0; i < 4; ++i) {
        frame[offset + i] = static_cast<uint8_t>(value >> (8 * i));
    }
}

constexpr Frame header(Op op, uint32_t sequence)
{
    Frame frame{'P', 'C', kVersion, static_cast<uint8_t>(op)};
    put_u32(frame, 4, sequence);
    return frame;
}

constexpr Frame finish(Frame frame)
{
    const auto crc = crc16(frame.data(), kCrcOffset);
    frame[kCrcOffset] = static_cast<uint8_t>(crc);
    frame[kCrcOffset + 1] = static_cast<uint8_t>(crc >> 8);
    return frame;
}

constexpr Frame encode(Op op, uint32_t sequence, const Diagnostics &diag = {})
{
    auto frame = header(op, sequence);
    frame[8] = static_cast<uint8_t>(diag.imu);
    frame[9] = diag.who_am_i;
    for (unsigned i = 0; i < diag.can.size(); ++i) {
        frame[10 + i] = static_cast<uint8_t>(diag.can[i]);
    }
    return finish(frame);
}

inline Frame encode_attitude(uint32_t sequence, const ImuOrientation &snapshot)
{
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    auto frame = header(Op::Attitude, sequence);
    put_u32(frame, 8, snapshot.timestamp_us);
    const float q[] = {snapshot.q.w, snapshot.q.x, snapshot.q.y, snapshot.q.z};
    for (unsigned i = 0; i < 4; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &q[i], sizeof(bits));
        put_u32(frame, 12 + 4 * i, bits);
    }
    frame[28] = snapshot.valid ? 1 : 0;
    return finish(frame);
}

constexpr bool decode_request(const Frame &frame, Op &op, uint32_t &sequence)
{
    const auto command = static_cast<Op>(frame[3]);
    if (frame[0] != 'P' || frame[1] != 'C' || frame[2] != kVersion ||
        (command != Op::Ping && command != Op::ReadAttitude) ||
        (frame[kCrcOffset] | (static_cast<uint16_t>(frame[kCrcOffset + 1]) << 8)) !=
            crc16(frame.data(), kCrcOffset)) {
        return false;
    }
    for (std::size_t i = 8; i < kCrcOffset; ++i) {
        if (frame[i] != 0) {
            return false;
        }
    }
    sequence = 0;
    for (unsigned i = 0; i < 4; ++i) {
        sequence |= static_cast<uint32_t>(frame[4 + i]) << (8 * i);
    }
    op = command;
    return true;
}

inline Frame reply(const Frame &request, const Diagnostics &diag, const ImuOrientation &snapshot)
{
    Op op{};
    uint32_t sequence = 0;
    if (!decode_request(request, op, sequence)) {
        return encode(Op::BadRequest, 0, diag);
    }
    return op == Op::ReadAttitude ? encode_attitude(sequence, snapshot)
                                  : encode(Op::Pong, sequence, diag);
}

}  // namespace wire
}  // namespace main1
