#include "app/power_monitor.hpp"

namespace main1 {
namespace {
constexpr uint32_t kQueryUs = 25000;   // Type 02, alternating 03/04 replies at 20 Hz each
constexpr uint32_t kSlowUs = 500000;   // version and parameters, one request at a time
}  // namespace

void PowerMonitor::begin()
{
    // Power Board source ID resides in bits 16..23, not the motor's host-ID byte.
    monitor_.started = can_io::begin(bus_, static_cast<uint32_t>(address_) << 16, 0xff0000u);
}

void PowerMonitor::poll(uint32_t now)
{
    can_io::service(bus_, monitor_, now);
    const bool bus_healthy = healthy();
    snapshot_.expire(now, bus_healthy);
    if (!bus_healthy) return;

    for (unsigned budget = 0; budget < 3 && HAL_FDCAN_GetRxFifoFillLevel(bus_, FDCAN_RX_FIFO0);
         ++budget) {
        can_io::Frame frame;
        if (can_io::receive(bus_, frame)) snapshot_.receive(address_, frame.id, frame.data, now);
    }
    if (now - last_query_us_ < kQueryUs) return;
    last_query_us_ = now;
    if (now - last_slow_us_ >= kSlowUs) {
        // Slot 0 asks for the version, the others read one parameter each.
        const bool sent = slow_index_ == 0
            ? can_io::send(bus_, power::request_id(power::kVersion, address_), {})
            : can_io::send(bus_, power::request_id(power::kReadParam, address_),
                           power::read_param_data(power::kParams[slow_index_ - 1]));
        if (sent) {
            last_slow_us_ = now;
            slow_index_ = (slow_index_ + 1) % (power::kParamCount + 1);
        }
    } else if (can_io::send(bus_, power::query_id(address_), power::query_data(branch_query_))) {
        branch_query_ = !branch_query_;
    }
}

}  // namespace main1
