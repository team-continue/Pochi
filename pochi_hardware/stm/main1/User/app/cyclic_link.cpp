#include "app/cyclic_link.hpp"

#include <algorithm>

#include "app/motor_bus.hpp"
#include "app/power_monitor.hpp"

namespace main1 {
namespace {

cycle::BusState bus_state(FDCAN_HandleTypeDef *bus, const can_io::Monitor &monitor)
{
    const auto ecr = bus->Instance->ECR;
    return {static_cast<uint8_t>(ecr), static_cast<uint8_t>((ecr >> 8) & 0x7f), monitor.last_error,
            static_cast<uint8_t>((monitor.error_passive ? cycle::kBusErrorPassive : 0) |
                                 (monitor.warning ? cycle::kBusWarning : 0) |
                                 (monitor.bus_off ? cycle::kBusOff : 0) |
                                 (monitor.started ? cycle::kBusStarted : 0)),
            monitor.recoveries, monitor.rx_lost};
}

}  // namespace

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
            if (!motors.apply(command.sequence, command.enable, command.stop, command.hold,
                              command.release, command.targets,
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
    const auto status = motors.status(now);
    uint8_t flags = (status.have_command ? cycle::kHaveCommand : 0) |
                    (status.command_fresh ? cycle::kCommandFresh : 0) |
                    (status.allow_mit ? cycle::kAllowMit : 0) |
                    (status.require_zero ? cycle::kRequireZero : 0) |
                    (status.hold ? cycle::kHold : 0);
#ifdef MAIN1_CAN_SCAN
    flags |= cycle::kScanBuild;
#endif
    frame.fill(0);
    cycle::state_header(frame, flags, state_sequence_, status.accepted_sequence, now,
                        status.enabled, status.selected);
#ifdef MAIN1_CAN_SCAN
    // The scan build has no motor rows; the six scan reports take their place.
    for (std::size_t index = 0; index < 6; ++index) {
        const auto report = motors.scan_report(index);
        std::copy(report.begin(), report.end(),
                  frame.begin() + cycle::kMotorOffset + index * report.size());
    }
#else
    for (std::size_t slot = 0; slot < cycle::kMotors; ++slot) {
        cycle::encode_motor(frame.data() + cycle::kMotorOffset + slot * cycle::kMotorBytes,
                            motors.feedback(slot, now), now);
    }
#endif
    cycle::encode_imu(frame, attitude.latest_100hz(now));
    for (std::size_t i = 0; i < layout::kMotorBuses; ++i) {
        cycle::encode_bus(frame, i, bus_state(motors.bus(i), motors.monitor(i)));
    }
    cycle::encode_bus(frame, layout::kMotorBuses, bus_state(power.bus(), power.monitor()));
    cycle::encode_power(frame, power.snapshot(), power.address(), now, power.monitor().started,
                        power.healthy());
    cycle::encode_counters(frame, {static_cast<uint16_t>(rejected_),
                                   static_cast<uint16_t>(dma_.transport_errors()),
                                   static_cast<uint16_t>(std::min<uint32_t>(loop_max_us_, 0xffff))});
    loop_max_us_ = 0;
    cycle::finish(frame);
}

}  // namespace main1
