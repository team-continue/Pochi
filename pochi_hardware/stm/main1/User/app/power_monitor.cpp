#include "app/power_monitor.hpp"

namespace main1 {

void PowerMonitor::begin()
{
    // Power Board source ID resides in bits 16..23, not the motor's host-ID byte.
    started_ = can_io::begin(bus_, static_cast<uint32_t>(address_) << 16, 0xff0000u);
}

void PowerMonitor::poll(uint32_t now)
{
    const bool bus_healthy = healthy();
    snapshot_.expire(now, bus_healthy);
    if (!bus_healthy) return;
    if (can_io::take_rx_lost(bus_)) ++rx_lost_;

    for (unsigned budget = 0; budget < 3 && HAL_FDCAN_GetRxFifoFillLevel(bus_, FDCAN_RX_FIFO0);
         ++budget) {
        can_io::Frame frame;
        if (can_io::receive(bus_, frame)) snapshot_.receive(address_, frame.id, frame.data, now);
    }
    // Only Type 02 (read status), alternating 03/04 responses at 20 Hz each.
    if (now - last_query_us_ >= 25000) {
        last_query_us_ = now;
        if (can_io::send(bus_, power::query_id(address_), power::query_data(branch_query_))) {
            branch_query_ = !branch_query_;
        }
    }
}

}  // namespace main1
