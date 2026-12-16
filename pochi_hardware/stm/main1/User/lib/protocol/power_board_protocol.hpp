#pragma once

#include <array>

#include "lib/protocol/bytes.hpp"

// RobStride Power Board (manual V1.5). The firmware only ever sends read
// requests: Type 02 status queries, the Type 05 version query and Type 07
// parameter reads. It never sends Type 01 (output control) or Type 08 writes.
namespace main1::power {

constexpr uint8_t kDefaultId = 0xaa;
constexpr uint8_t kQuery = 2, kStatus = 3, kBranches = 4, kVersion = 5, kAutoReport = 6,
                  kReadParam = 7, kParamReply = 8;
// Latest raw frame kept per reply type, in this order.
constexpr std::array<uint8_t, 6> kKinds{kStatus, kBranches, kVersion, kAutoReport,
                                         kReadParam, kParamReply};
constexpr std::size_t kFrameKinds = kKinds.size();
// Readable parameters (0x6003 "restore defaults" is write-only and left out).
constexpr std::array<uint16_t, 9> kParams{0x6001, 0x6002, 0x6004, 0x6005, 0x6006,
                                          0x6007, 0x8001, 0x8003, 0x8004};
constexpr std::size_t kParamCount = kParams.size();
constexpr uint32_t kExpiryUs = 300000;       // Type 03/04 telemetry
constexpr uint32_t kSlowExpiryUs = 30000000;  // version and parameters

constexpr uint32_t request_id(uint8_t type, uint8_t id)
{
    return (static_cast<uint32_t>(type) << 24) | id;
}
constexpr uint32_t query_id(uint8_t id) { return request_id(kQuery, id); }
constexpr CanBytes query_data(bool branches)
{
    return {static_cast<uint8_t>(branches ? 0xca : 0)};
}
constexpr CanBytes read_param_data(uint16_t index)
{
    return {static_cast<uint8_t>(index), static_cast<uint8_t>(index >> 8)};
}

class Snapshot {
public:
    struct Sample {
        uint32_t id = 0;
        CanBytes data{};
        uint32_t timestamp = 0;
        uint16_t count = 0;
        bool valid = false;
    };
    struct Param {
        std::array<uint8_t, 4> value{};
        uint32_t timestamp = 0;
        bool valid = false;
    };

    bool receive(uint8_t board_id, uint32_t id, const CanBytes &data, uint32_t now)
    {
        if (((id >> 16) & 0xffu) != board_id) return false;
        const auto type = static_cast<uint8_t>((id >> 24) & 31u);
        for (std::size_t i = 0; i < kKinds.size(); ++i) {
            if (kKinds[i] != type) continue;
            auto &sample = frames_[i];
            sample = {id, data, now, static_cast<uint16_t>(sample.count + 1), true};
            // The manual names Type 08 as the reply to a Type 07 read; accept either.
            if (type == kParamReply || type == kReadParam) {
                const auto index = le::u16(data.data());
                for (std::size_t j = 0; j < kParams.size(); ++j) {
                    if (kParams[j] == index) {
                        params_[j] = {{data[4], data[5], data[6], data[7]}, now, true};
                    }
                }
            }
            return true;
        }
        return false;
    }

    void expire(uint32_t now, bool healthy)
    {
        for (std::size_t i = 0; i < frames_.size(); ++i) {
            const auto limit = i < 2 ? kExpiryUs : kSlowExpiryUs;
            if (!healthy || now - frames_[i].timestamp >= limit) frames_[i].valid = false;
        }
        for (auto &param : params_) {
            if (!healthy || now - param.timestamp >= kSlowExpiryUs) param.valid = false;
        }
    }

    const Sample &frame(std::size_t index) const { return frames_[index]; }
    const Param &parameter(std::size_t index) const { return params_[index]; }
    const Sample &status() const { return frames_[0]; }
    const Sample &branches() const { return frames_[1]; }

private:
    std::array<Sample, kFrameKinds> frames_{};
    std::array<Param, kParamCount> params_{};
};

}  // namespace main1::power
