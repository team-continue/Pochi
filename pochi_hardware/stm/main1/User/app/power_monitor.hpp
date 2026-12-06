#pragma once

#include "lib/stm32/can_io.hpp"
#include "lib/protocol/power_board_protocol.hpp"

namespace main1 {

class PowerMonitor {
public:
    explicit PowerMonitor(FDCAN_HandleTypeDef &bus, uint8_t address)
        : bus_(&bus), address_(address) {}

    void begin();
    void poll(uint32_t now);
    const power::Snapshot &snapshot() const { return snapshot_; }
    bool healthy() const { return started_ && can_io::healthy(bus_); }
    uint8_t address() const { return address_; }
    uint32_t rx_lost() const { return rx_lost_; }

private:
    FDCAN_HandleTypeDef *bus_;
    uint8_t address_;
    bool started_ = false, branch_query_ = false;
    uint32_t last_query_us_ = 0;
    uint32_t rx_lost_ = 0;
    power::Snapshot snapshot_{};
};

}  // namespace main1
