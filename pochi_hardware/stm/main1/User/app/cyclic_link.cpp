#include "app/cyclic_link.hpp"

#include <algorithm>

#include "app/motor_bus.hpp"
#include "app/power_monitor.hpp"

namespace main1 {

cycle::LedLevels CyclicLink::led_levels(const MotorBus &motors, uint32_t now) const
{
    return motors.command_fresh(now) ? leds_ : cycle::LedLevels{};
}

void CyclicLink::poll(MotorBus &motors, const ImuAttitude &attitude, const PowerMonitor &power,
                      uint32_t now)
{
    static_assert(Spi1SlaveDma::Buffer{}.size() == cycle::Frame{}.size());
    static_assert(cycle::kMotors == layout::kMotors);
    if (const auto *rx = dma_.poll(now)) {
        cycle::Command command{};
        if (!cycle::decode(*rx, command, layout::kJointLimits)) {
            ++rejected_;
        } else {
            if (command.stop) leds_ = {};  // Also honor STOP with a rejected sequence.
            if (!motors.apply(command.sequence, command.enable, command.stop, command.targets,
                              TIM5->CNT)) {
                ++rejected_;
            } else if (!command.stop) {
                leds_ = command.leds;
            }
        }
    }
    if (auto *tx = dma_.writable_tx()) {
        prepare_state(*tx, motors, attitude, power, TIM5->CNT);
        dma_.start();
    }
}

void CyclicLink::prepare_state(cycle::Frame &frame, MotorBus &motors, const ImuAttitude &attitude,
                               const PowerMonitor &power, uint32_t now)
{
    ++state_sequence_;
    const bool counter_slot = (state_sequence_ & 15u) == 0;
    const auto status = motors.status(now);
    const uint8_t flags = (status.have_command ? 1 : 0) | (status.command_fresh ? 2 : 0) |
                          (status.allow_mit ? 4 : 0) | (status.require_zero ? 8 : 0);
    frame.fill(0);
    cycle::state_header(frame, flags, state_sequence_, status.accepted_sequence, now,
                        status.enabled, status.healthy_buses);
    for (std::size_t slot = 0; slot < cycle::kMotors; ++slot) {
        const auto feedback = motors.feedback(slot, now);
        cycle::encode_motor(frame.data() + cycle::kHeader + slot * cycle::kMotorBytes,
                            feedback.data, feedback.valid, feedback.mechanical_us, now);
    }

    using Kind = MotorBus::Diagnostic::Kind;
    const auto detail = motors.take_diagnostic(now, counter_slot);
    if (detail.kind != Kind::None) {
        const auto kind = detail.kind == Kind::Fault ? cycle::Fault :
                          detail.kind == Kind::ParameterError ? cycle::ParameterError :
                                                               cycle::Parameter;
        const auto age = static_cast<uint8_t>(std::min((now - detail.timestamp) / 10000u,
                                                       uint32_t{254}));
        cycle::encode_diagnostic(frame, kind, detail.slot, age, detail.data);
    }
    cycle::encode_imu(frame, attitude.latest_100hz(now));
    const bool power_healthy = power.healthy();
    cycle::encode_power(frame, power.snapshot(), power.address(), now, power_healthy);
    if (counter_slot && detail.kind == Kind::None) {
        CanBytes counters{};
        le::put16(counters.data(), static_cast<uint16_t>(rejected_));
        le::put16(counters.data() + 2, static_cast<uint16_t>(dma_.transport_errors()));
        le::put16(counters.data() + 4, static_cast<uint16_t>(motors.rx_lost()));
        le::put16(counters.data() + 6, static_cast<uint16_t>(power.rx_lost()));
        cycle::encode_diagnostic(frame, cycle::Counters, 0, 0, counters);
    }
#ifdef MAIN1_CAN_SCAN
    {
        const auto index = state_sequence_ % 6u;
        cycle::encode_diagnostic(frame, index < 4 ? cycle::ScanSeen : cycle::ScanBus,
                                 static_cast<uint8_t>(index < 4 ? index : index - 4), 0,
                                 motors.scan_report(index));
    }
#endif
    cycle::finish(frame);
}

}  // namespace main1
