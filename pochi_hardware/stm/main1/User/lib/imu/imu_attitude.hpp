#pragma once

#include "lib/imu/imu_sample.hpp"

namespace main1 {

struct Quaternion {
    float w = 1.0f;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct ImuOrientation {
    uint32_t timestamp_us = 0;
    Quaternion q{};
    bool valid = false;
};

class ImuAttitude {
public:
    void update(const ImuSample &sample);
    void publish(uint32_t now_us);
    const ImuOrientation &latest_100hz() const { return published_; }
    ImuOrientation latest_100hz(uint32_t now_us) const;

private:
    ImuOrientation fused_{};
    ImuOrientation published_{};
    uint32_t last_sequence_ = 0;
    uint32_t publication_tick_us_ = 0;
};

}  // namespace main1
