// Host tests: frame round trip through the shared protocol header, and the
// link's arming, deadline and echo logic against a minimal firmware model.
#include "spi_link.hpp"

#include <cstdio>
#include <cstdlib>

using namespace main1;
using namespace main1::host;

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #condition); \
            std::exit(1);                                                       \
        }                                                                       \
    } while (false)

namespace {

bool near(float a, float b, float tolerance) { return std::abs(a - b) <= tolerance; }

// The arming rules of MotorBus::apply that the link depends on.
struct FakeStm final : Transport {
    bool allow_mit = true, corrupt = false, fail = false;
    bool have_command = false, require_zero = true, hold = false;
    uint16_t accepted = 0, selected = 0, state_sequence = 0;
    std::vector<cycle::Command> received;
    cycle::Frame next{};

    FakeStm() { prepare(); }

    void prepare()
    {
        next.fill(0);
        const uint8_t flags = (have_command ? cycle::kHaveCommand | cycle::kCommandFresh : 0) |
                              (allow_mit ? cycle::kAllowMit : 0) |
                              (require_zero ? cycle::kRequireZero : 0) |
                              (hold ? cycle::kHold : 0);
        cycle::state_header(next, flags, ++state_sequence, accepted, 1000u * state_sequence,
                            selected, selected);
        for (std::size_t slot = 0; slot < cycle::kMotors; ++slot) {
            motor::Feedback m{};
            m.valid = motor::Position | motor::MechPosition | motor::MotorMode;
            m.run_mode = 0;
            m.mech_position_us = 1000u * state_sequence - 300;
            const float raw = layout::kZero[slot] + 0.1f * static_cast<float>(slot);
            std::memcpy(&m.mech_position_bits, &raw, sizeof(raw));
            cycle::encode_motor(next.data() + cycle::kMotorOffset + slot * cycle::kMotorBytes, m,
                                1000u * state_sequence);
        }
        ImuOrientation pose{};
        pose.valid = true;
        pose.q = {1, 0, 0, 0};
        pose.gyro = {0.1f, 0.2f, 0.3f};
        pose.accel = {0, 0, 1};
        pose.samples = 8;
        cycle::encode_imu(next, pose);
        cycle::encode_bus(next, 0, {0, 0, 0, cycle::kBusStarted, 0, 0});
        cycle::encode_bus(next, 1, {0, 0, 3, cycle::kBusStarted | cycle::kBusOff, 2, 0});
        power::Snapshot board;
        // 24.00 V battery, 23.86 V bus, 31 degC, precharge fault + VMBUS on; 1.23 A total.
        board.receive(0xaa, 0x03aa007b, {0x09, 0x60, 0x09, 0x52, 31, 0x40, 0x40, 0x00}, 0);
        board.receive(0xaa, 0x04aa0000, {0, 100, 0, 200, 1, 0x2c, 0, 0}, 0);
        board.receive(0xaa, 0x05aa0000, {'P', 'B', 'V', '1', '.', '0', '0', 0}, 0);
        board.receive(0xaa, 0x08aa0000, {0x05, 0x60, 0, 0, 3, 0, 0, 0}, 0);
        cycle::encode_power(next, board, 0xaa, 20000, true, true);
        cycle::encode_counters(next, {1, 2, 345});
        cycle::finish(next);
    }

    bool transfer(const cycle::Frame &tx, cycle::Frame &rx, std::string &error) override
    {
        if (fail) {
            error = "fake failure";
            return false;
        }
        rx = next;
        if (corrupt) rx[20] ^= 0xff;
        cycle::Command command{};
        CHECK(cycle::decode(tx, command, layout::kJointLimits));
        received.push_back(command);
        have_command = true;
        accepted = command.sequence;
        if (hold && !command.stop) {
            if (!command.enable && command.release) {
                selected = 0;
                hold = require_zero = false;
            }
        } else if (command.stop || !command.enable) {
            selected = 0;
            hold = false;
            require_zero = command.stop;
        } else if (command.hold && selected == command.enable) {
            hold = true;
        } else if (allow_mit && !require_zero) {
            if (selected != 0 && selected != command.enable) {
                selected = 0;
                require_zero = true;
            } else {
                selected = command.enable;
            }
        }
        prepare();
        return true;
    }
};

SpiLink::Targets targets(float q)
{
    SpiLink::Targets out{};
    for (auto &t : out) t = {q, 0, 14, 0.05f, 0};
    return out;
}

void test_round_trip()
{
    cycle::Command command{};
    command.sequence = 0x1234;
    command.enable = 0x0a5;
    command.targets = targets(0.5f);
    command.targets[3] = {-1.0f, 2.0f, 40.0f, 1.5f, -3.0f};
    command.leds = {7, 9};
    cycle::Frame frame{};
    cycle::encode_command(frame, command, layout::kJointLimits);
    cycle::Command decoded{};
    CHECK(cycle::decode(frame, decoded, layout::kJointLimits));
    CHECK(decoded.sequence == 0x1234 && decoded.enable == 0x0a5 && !decoded.stop);
    CHECK(near(decoded.targets[3].q, -1.0f, 2e-4f) && near(decoded.targets[3].dq, 2.0f, 2e-3f));
    CHECK(near(decoded.targets[3].kp, 40.0f, 0.01f) && near(decoded.targets[3].kd, 1.5f, 1e-4f));
    CHECK(near(decoded.targets[3].tau, -3.0f, 1e-3f) && decoded.leds == command.leds);
    frame[40] ^= 1;
    CHECK(!cycle::decode(frame, decoded, layout::kJointLimits));

    FakeStm stm;
    State state{};
    Offsets offsets{};
    offsets[2] = 0.05f;
    CHECK(decode_state(stm.next, offsets, state));
    CHECK(state.sequence == 1 && (state.flags & cycle::kAllowMit) && (state.flags & cycle::kRequireZero));
    for (std::size_t slot = 0; slot < cycle::kMotors; ++slot) {
        const auto &m = state.motors[slot];
        CHECK(m.connected && near(m.position, 0.1f * slot - offsets[slot], 1e-5f));
        CHECK(near(m.age_ms, 0.3f, 1e-3f) && std::isnan(m.velocity) && m.run_mode == 0);
    }
    CHECK(state.imu.valid && near(state.imu.gyro[2], 0.3f, 1e-6f));
    CHECK(near(state.imu.accel[2], kGravity, 1e-5f) && state.imu.samples == 8);
    CHECK(!(state.buses[0].flags & cycle::kBusOff) && (state.buses[1].flags & cycle::kBusOff));
    CHECK(state.buses[1].recoveries == 2 && state.buses[1].last_error == 3);
    const auto &power = state.power;
    CHECK(power.node_id == 0xaa && power.started && power.healthy);
    CHECK(near(power.battery_voltage, 24.00f, 1e-3f) && near(power.motor_voltage, 23.86f, 1e-3f));
    CHECK(power.temperature == 31 && power.fault_bits == 0x404000);
    CHECK(near(power.total_current, 1.23f, 1e-3f) && near(power.branch_current[2], 3.00f, 1e-3f));
    CHECK(power.version == "PBV1.00" && power.frames[0].id == 0x03aa007b);
    CHECK(near(power.frames[0].age_ms, 20.0f, 1e-3f) && std::isnan(power.frames[3].age_ms));
    CHECK(power.params[3].index == 0x6005 && power.params[3].raw[0] == 3 &&
          !std::isnan(power.params[3].age_ms) && std::isnan(power.params[0].age_ms));
    CHECK(state.counters.rejected == 1 && state.counters.loop_max_us == 345);
    auto bad = stm.next;
    bad[100] ^= 1;
    CHECK(!decode_state(bad, offsets, state));
}

void test_arming_and_echo()
{
    auto owned = std::make_unique<FakeStm>();
    auto &stm = *owned;
    SpiLink link(std::move(owned));
    int64_t now = 1;
    State state{};
    int64_t received = 0;
    CHECK(!link.latest(state, received));

    link.step(now++);
    CHECK(link.latest(state, received) && stm.received.back().enable == 0);

    // Arming: zero frames until the STM confirms, then the mask.
    Offsets offsets{};
    offsets[1] = 0.25f;
    CHECK(link.set_offsets(offsets));
    const auto revision = link.set_command(targets(0.5f), cycle::kAll);
    stm.require_zero = true;
    link.step(now++);
    CHECK(stm.received.back().enable == 0);  // First zero; the fake clears require_zero.
    link.step(now++);
    CHECK(stm.received.back().enable == 0);  // The state seen so far predates that zero.
    link.step(now++);
    CHECK(stm.received.back().enable == cycle::kAll && stm.selected == cycle::kAll);
    CHECK(near(stm.received.back().targets[1].q, 0.75f, 2e-4f));  // Host offset added.
    CHECK(near(stm.received.back().targets[0].q, 0.5f, 2e-4f));
    CHECK(!link.set_offsets(offsets));  // Not while torque is requested.
    const auto echoes = link.take_echoes();
    CHECK(!echoes.empty() && echoes.back().revision == revision && link.take_echoes().empty());

    // Same mask again: no re-arm.
    link.set_command(targets(0.6f), cycle::kAll);
    link.step(now++);
    CHECK(stm.received.back().enable == cycle::kAll);

    // A different non-zero mask goes through zero again.
    link.set_command(targets(0.6f), 0x007);
    link.step(now++);
    CHECK(stm.received.back().enable == 0 && stm.selected == 0);
    link.step(now++);
    link.step(now++);
    CHECK(stm.received.back().enable == 0x007 && stm.selected == 0x007);

    // The STM dropped out by itself: the link keeps sending the mask, and the
    // firmware (not the link) refuses to re-arm without a new request.
    stm.selected = 0;
    stm.require_zero = true;
    stm.prepare();
    for (int i = 0; i < 5; ++i) link.step(now++);
    CHECK(stm.received.back().enable == 0x007 && stm.selected == 0);

    // STOP is latched and overrides the request.
    link.set_stop(true);
    link.step(now++);
    CHECK(stm.received.back().stop && stm.received.back().enable == 0 && link.requested_enable() == 0);
    link.set_stop(false);

    // Deadline: the mask stays, the hold flag is added, and nothing but an
    // explicit torque-off (zero command with the release flag) ends it.
    link.set_command(targets(0), cycle::kAll);
    for (int i = 0; i < 4; ++i) link.step(now++);
    CHECK(stm.selected == cycle::kAll && !stm.received.back().hold);
    link.set_deadline(now + 1);
    link.step(now++);
    link.step(now++);
    CHECK(stm.received.back().enable == cycle::kAll && !link.timeout_latched());
    link.step(now++);
    CHECK(stm.received.back().enable == cycle::kAll && stm.received.back().hold);
    CHECK(link.timeout_latched() && stm.selected == cycle::kAll && stm.hold);
    link.set_command(targets(0), 0x007);  // No new mask while frozen.
    link.step(now++);
    CHECK(stm.received.back().enable == cycle::kAll && stm.received.back().hold && stm.hold);
    link.set_command(targets(0), 0);
    link.step(now++);
    CHECK(stm.received.back().enable == 0 && stm.received.back().release && !stm.hold);
    CHECK(stm.selected == 0);
    // The timeout latch still refuses torque until the server resets it.
    link.set_command(targets(0), cycle::kAll);
    for (int i = 0; i < 4; ++i) link.step(now++);
    CHECK(stm.received.back().enable == 0 && link.requested_enable() == 0);
    link.reset_timeout();
    link.set_command(targets(0), cycle::kAll);
    for (int i = 0; i < 4; ++i) link.step(now++);
    CHECK(stm.selected == cycle::kAll);

    // A hold on request; a link that was only just started cannot end one.
    link.request_hold();
    link.step(now++);
    CHECK(stm.received.back().hold && stm.hold);
    {
        auto fresh_stm = std::make_unique<FakeStm>();
        auto &held = *fresh_stm;
        held.have_command = held.hold = true;
        held.selected = cycle::kAll;
        held.require_zero = false;
        SpiLink fresh(std::move(fresh_stm));
        for (int i = 0; i < 3; ++i) fresh.step(i + 1);
        CHECK(held.received.back().enable == 0 && !held.received.back().release);
        CHECK(held.hold && held.selected == cycle::kAll);
        fresh.set_command(targets(0), 0);  // What a client sends when it starts.
        fresh.step(9);
        CHECK(!held.received.back().release && held.hold);
        fresh.release();
        fresh.step(10);
        CHECK(held.received.back().release && !held.hold && held.selected == 0);
    }
    link.set_command(targets(0), 0);
    link.step(now++);
    link.set_command(targets(0), cycle::kAll);
    for (int i = 0; i < 4; ++i) link.step(now++);
    CHECK(stm.selected == cycle::kAll && !stm.hold);

    // Errors never replace the last good state.
    const auto before = link.stats();
    stm.corrupt = true;
    link.step(now++);
    stm.corrupt = false;
    stm.fail = true;
    link.step(now++);
    stm.fail = false;
    const auto after = link.stats();
    CHECK(after.invalid_states == before.invalid_states + 1);
    CHECK(after.transfer_errors == before.transfer_errors + 1);
    CHECK(after.valid_states == before.valid_states && after.last_error == "fake failure");
    CHECK(!link.take_frames().empty() && link.take_frames().empty());
}

void test_thread()
{
    auto owned = std::make_unique<FakeStm>();
    auto &stm = *owned;
    Config config{};
    config.period_ns = 2'000'000;
    config.min_idle_ns = 1'000'000;
    SpiLink link(std::move(owned), config);
    link.set_command(targets(0), cycle::kAll);
    link.start();
    timespec delay{0, 100'000'000};
    nanosleep(&delay, nullptr);
    link.stop();
    const auto stats = link.stats();
    CHECK(stats.valid_states >= 20 && stats.state_hz > 100);
    CHECK(stm.received.back().enable == 0 && stm.selected == 0);  // Zero on the way out.
}

}  // namespace

int main()
{
    test_round_trip();
    test_arming_and_echo();
    test_thread();
    std::puts("link_test: ok");
    return 0;
}
