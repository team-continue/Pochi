#pragma once

#include "lib/protocol/cyclic_protocol.hpp"
#include "lib/stm32/spi1_slave_dma.hpp"

namespace main1 {

class MotorBus;
class PowerMonitor;

// Pochi application: routes decoded commands and prepares the next state frame.
class CyclicLink {
public:
    explicit CyclicLink(Spi1SlaveDma &dma) : dma_(dma) {}

    void poll(MotorBus &motors, const ImuAttitude &attitude, const PowerMonitor &power,
              uint32_t now);
    cycle::LedLevels led_levels(const MotorBus &motors, uint32_t now) const;

private:
    void prepare_state(cycle::Frame &frame, MotorBus &motors, const ImuAttitude &attitude,
                       const PowerMonitor &power, uint32_t now);

    Spi1SlaveDma &dma_;
    cycle::LedLevels leds_{};
    uint16_t state_sequence_ = 0;
    uint32_t rejected_ = 0;
};

}  // namespace main1
