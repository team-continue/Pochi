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
    // Mean of the sensor samples since the previous publication, sensor frame.
    std::array<float, 3> gyro{};   // rad/s
    std::array<float, 3> accel{};  // g
    int16_t temperature = 0;       // raw register value of the newest sample
    uint16_t samples = 0;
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
    std::array<int32_t, 3> gyro_sum_{}, accel_sum_{};
    uint16_t summed_ = 0;
    uint32_t last_sequence_ = 0;
    uint32_t publication_tick_us_ = 0;
};

}  // namespace main1
