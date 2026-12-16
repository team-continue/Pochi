#pragma once

#include "lib/stm32/can_io.hpp"
#include "lib/protocol/power_board_protocol.hpp"

namespace main1 {

// Read-only monitor of the RobStride Power Board on CAN3.
class PowerMonitor {
public:
    explicit PowerMonitor(FDCAN_HandleTypeDef &bus, uint8_t address)
        : bus_(&bus), address_(address) {}

    void begin();
    void poll(uint32_t now);
    const power::Snapshot &snapshot() const { return snapshot_; }
    bool healthy() const { return can_io::healthy(monitor_); }
    uint8_t address() const { return address_; }
    FDCAN_HandleTypeDef *bus() const { return bus_; }
    const can_io::Monitor &monitor() const { return monitor_; }

private:
    FDCAN_HandleTypeDef *bus_;
    uint8_t address_;
    can_io::Monitor monitor_{};
    bool branch_query_ = false;
    uint32_t last_query_us_ = 0, last_slow_us_ = 0;
    std::size_t slow_index_ = 0;
    power::Snapshot snapshot_{};
};

}  // namespace main1
