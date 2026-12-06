#include "lib/imu/imu_attitude.hpp"

#include <cmath>

namespace main1 {
namespace {

constexpr float kBeta = 0.08f;
constexpr float kAccelScale = kAccelRangeG / 32768.0f;
constexpr float kGyroScale = kGyroRangeDps * (3.14159265358979323846f / 180.0f) / 32768.0f;
constexpr uint32_t kSampleUs = 1250;
constexpr uint32_t kPublishUs = 10000;
constexpr uint32_t kFreshUs = 20000;

void normalize(Quaternion &q)
{
    const float scale = 1.0f / std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    q = {q.w * scale, q.x * scale, q.y * scale, q.z * scale};
}

}  // namespace

void ImuAttitude::update(const ImuSample &sample)
{
    for (std::size_t i = 0; i < 3; ++i) {
        gyro_sum_[i] += sample.gyro[i];
        accel_sum_[i] += sample.accel[i];
    }
    ++summed_;
    fused_.temperature = sample.temperature;
    const uint32_t delta_us = sample.timestamp_us - fused_.timestamp_us;
    float ax = sample.accel[0] * kAccelScale;
    float ay = sample.accel[1] * kAccelScale;
    float az = sample.accel[2] * kAccelScale;
    const float accel_norm2 = ax * ax + ay * ay + az * az;
    // Do not treat high dynamic acceleration or near-zero g as the vertical reference.
    const bool use_accel = accel_norm2 >= 0.8f * 0.8f && accel_norm2 <= 1.2f * 1.2f;
    if (use_accel) {
        const float scale = 1.0f / std::sqrt(accel_norm2);
        ax *= scale;
        ay *= scale;
        az *= scale;
    }

    auto &q = fused_.q;
    if (!fused_.valid || delta_us >= kFreshUs) {
        fused_.valid = use_accel;
        if (!use_accel) {
            return;
        }
        // Shortest rotation from measured body up to world +Z; yaw is relative.
        q = az > -0.999999f ? Quaternion{1.0f + az, ay, -ax, 0.0f}
                             : Quaternion{0.0f, 1.0f, 0.0f, 0.0f};
    } else {
        if (delta_us == 0) {
            return;
        }
        const float gx = sample.gyro[0] * kGyroScale;
        const float gy = sample.gyro[1] * kGyroScale;
        const float gz = sample.gyro[2] * kGyroScale;
        const auto [w, x, y, z] = q;
        Quaternion rate{-0.5f * (x * gx + y * gy + z * gz),
                         0.5f * (w * gx + y * gz - z * gy),
                         0.5f * (w * gy + z * gx - x * gz),
                         0.5f * (w * gz + x * gy - y * gx)};

        // 6-axis Madgwick: gravity residual f and its gradient J^T f.
        // https://x-io.co.uk/downloads/madgwick_internal_report.pdf
        if (use_accel) {
            const float fx = 2.0f * (x * z - w * y) - ax;
            const float fy = 2.0f * (w * x + y * z) - ay;
            const float fz = 1.0f - 2.0f * (x * x + y * y) - az;
            const Quaternion gradient{-2.0f * y * fx + 2.0f * x * fy,
                                      2.0f * z * fx + 2.0f * w * fy - 4.0f * x * fz,
                                     -2.0f * w * fx + 2.0f * z * fy - 4.0f * y * fz,
                                      2.0f * x * fx + 2.0f * y * fy};
            const auto [gw, gi, gj, gk] = gradient;
            const float length2 = gw * gw + gi * gi + gj * gj + gk * gk;
            if (length2 > 1.0e-12f) {
                const float gain = kBeta / std::sqrt(length2);
                rate = {rate.w - gain * gw, rate.x - gain * gi,
                        rate.y - gain * gj, rate.z - gain * gk};
            }
        }
        // Do not integrate the newest angular rate over missing older samples.
        const uint32_t step_us = sample.sequence - last_sequence_ == 1 ? delta_us : kSampleUs;
        const float dt = step_us * 1.0e-6f;
        q = {w + rate.w * dt, x + rate.x * dt, y + rate.y * dt, z + rate.z * dt};
    }
    normalize(q);
    fused_.timestamp_us = sample.timestamp_us;
    last_sequence_ = sample.sequence;
}

void ImuAttitude::publish(uint32_t now_us)
{
    const uint32_t elapsed = now_us - publication_tick_us_;
    if (elapsed < kPublishUs) {
        return;
    }
    publication_tick_us_ += (elapsed / kPublishUs) * kPublishUs;
    // Latch stale state until a real new sample; a counter wrap cannot revive it.
    if (now_us - fused_.timestamp_us >= kFreshUs) {
        fused_.valid = false;
    }
    if (summed_ != 0) {
        for (std::size_t i = 0; i < 3; ++i) {
            fused_.gyro[i] = gyro_sum_[i] * (kGyroScale / summed_);
            fused_.accel[i] = accel_sum_[i] * (kAccelScale / summed_);
        }
    }
    fused_.samples = summed_;
    gyro_sum_ = accel_sum_ = {};
    summed_ = 0;
    published_ = fused_;
}

ImuOrientation ImuAttitude::latest_100hz(uint32_t now_us) const
{
    auto snapshot = published_;
    snapshot.valid = snapshot.valid && now_us - snapshot.timestamp_us < kFreshUs;
    return snapshot;
}

}  // namespace main1
