#pragma once

#include "lib/protocol/bytes.hpp"

namespace main1::power {

constexpr uint8_t kDefaultId = 0xaa;
constexpr uint8_t kStatus = 3, kBranches = 4;
constexpr uint32_t kExpiryUs = 300000;

constexpr uint32_t query_id(uint8_t id) { return (2u << 24) | id; }
constexpr CanBytes query_data(bool branches)
{
    return {static_cast<uint8_t>(branches ? 0xca : 0)};
}

class Snapshot {
public:
    struct Sample {
        CanBytes data{};
        uint32_t timestamp = 0;
        bool valid = false;
    };

    bool receive(uint8_t board_id, uint32_t id, const CanBytes &data, uint32_t now)
    {
        if (((id >> 16) & 0xffu) != board_id) return false;
        const auto kind = (id >> 24) & 31u;
        if (kind == kStatus) {
            status_id_ = id;
            status_ = {data, now, true};
        } else if (kind == kBranches) {
            branches_ = {data, now, true};
        } else {
            return false;
        }
        return true;
    }

    void expire(uint32_t now, bool healthy)
    {
        if (!healthy || now - status_.timestamp >= kExpiryUs) status_.valid = false;
        if (!healthy || now - branches_.timestamp >= kExpiryUs) branches_.valid = false;
    }

    const Sample &status() const { return status_; }
    const Sample &branches() const { return branches_; }
    uint32_t status_id() const { return status_id_; }

private:
    Sample status_{}, branches_{};
    uint32_t status_id_ = 0;
};

}  // namespace main1::power
