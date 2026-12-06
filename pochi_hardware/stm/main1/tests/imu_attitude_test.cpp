#include "lib/imu/imu_attitude.hpp"

#include <cassert>
#include <cmath>

using namespace main1;

namespace {

void near(float actual, float expected, float tolerance = 1.0e-4f)
{
    assert(std::abs(actual - expected) < tolerance);
}

void check_unit(const Quaternion &q)
{
    near(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z, 1.0f);
}

void check_register_decode()
{
    constexpr ImuBurst big{0xff, 0x00, 0x01, 0xff, 0xfe, 0x80, 0x00, 0x7f,
                           0xff, 0xff, 0xff, 0x00, 0x00, 0x12, 0x34};
    auto little = big;
    for (unsigned i = 1; i < little.size(); i += 2) {
        little[i] = big[i + 1];
        little[i + 1] = big[i];
    }
    for (const bool big_endian : {true, false}) {
        const auto sample = decode_imu_sample(big_endian ? big : little, 1000, 23, big_endian);
        assert(sample.timestamp_us == 1000 && sample.sequence == 23);
        assert((sample.accel == std::array<int16_t, 3>{1, -2, -32768}));
        assert((sample.gyro == std::array<int16_t, 3>{32767, -1, 0}));
        assert(sample.temperature == 0x1234);
    }
}

void check_snapshot_rate_and_stale()
{
    ImuAttitude filter;
    ImuSample still{1000, 1, {0, 0, 2048}, {}, 0};
    filter.update(still);
    filter.publish(9999);
    assert(!filter.latest_100hz().valid);
    filter.publish(10000);
    assert(filter.latest_100hz().valid && filter.latest_100hz().timestamp_us == 1000);
    near(filter.latest_100hz().q.w, 1.0f);

    still.timestamp_us = 11250;
    still.sequence = 2;
    filter.update(still);
    filter.publish(19999);
    assert(filter.latest_100hz().timestamp_us == 1000);
    filter.publish(20000);
    assert(filter.latest_100hz().timestamp_us == 11250);
    assert(filter.latest_100hz(31249).valid);
    assert(!filter.latest_100hz(31250).valid);
    filter.publish(40000);
    assert(!filter.latest_100hz().valid);
    filter.publish(UINT32_MAX - 5000);
    filter.publish(12000);
    assert(!filter.latest_100hz().valid);
}

void check_rotation_across_timer_wrap()
{
    ImuAttitude filter;
    ImuSample sample{UINT32_MAX - 1250, 1, {0, 0, 2048}, {0, 0, 1475}, 0};
    filter.update(sample);
    for (int i = 0; i < 800; ++i) {
        sample.timestamp_us += 1250;
        ++sample.sequence;
        filter.update(sample);
    }
    filter.publish(sample.timestamp_us);
    const auto &pose = filter.latest_100hz();
    assert(pose.valid);
    check_unit(pose.q);
    near(pose.q.w, 0.70710678f, 0.001f);
    near(pose.q.z, 0.70710678f, 0.001f);
}

void check_tilt_correction()
{
    ImuAttitude filter;
    ImuSample sample{1000, 1, {0, 0, 2048}, {}, 0};
    filter.update(sample);
    sample.accel = {0, 1024, 1774};  // 30° roll, approximately 1 g.
    for (int i = 0; i < 4000; ++i) {
        sample.timestamp_us += 1250;
        ++sample.sequence;
        filter.update(sample);
    }
    filter.publish(sample.timestamp_us);
    const auto &pose = filter.latest_100hz();
    assert(pose.valid);
    check_unit(pose.q);
    near(pose.q.w, 0.9659258f, 0.001f);
    near(pose.q.x, 0.2588190f, 0.001f);
}

}  // namespace

int main()
{
    check_register_decode();
    check_snapshot_rate_and_stale();
    check_rotation_across_timer_wrap();
    check_tilt_correction();
}
