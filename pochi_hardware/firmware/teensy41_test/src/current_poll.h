#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace pochi {
// Each read adds one request/reply pair. At most 200 pairs/s on the 1 Mbit bus;
// round-robin across twelve motors gives about 16.7 Hz per motor.
constexpr uint32_t kCurrentPollIntervalUs = 5000;
constexpr uint32_t kCurrentFreshUs = 120000;
constexpr uint16_t kFilteredCurrentIndex = 0x701A;

struct CurrentSample {
  float amps = NAN;
  uint32_t received_us = 0;
  bool valid = false;
  void observe(float value, uint32_t now_us) {
    if (std::isfinite(value)) {
      amps = value;
      received_us = now_us;
      valid = true;
    }
  }
  float fresh(uint32_t now_us) const {
    return valid && static_cast<uint32_t>(now_us - received_us) <= kCurrentFreshUs
               ? amps : NAN;
  }
};

struct CurrentPollSchedule {
  uint32_t last_sent_us = 0;
  size_t next_motor = 0;
  bool due(uint32_t now_us, uint32_t since_motion_slot_us, bool ready) const {
    // Leave the 1 ms motion slots unchanged; only use their middle idle window.
    return ready && since_motion_slot_us >= 500 && since_motion_slot_us < 750 &&
           static_cast<uint32_t>(now_us - last_sent_us) >= kCurrentPollIntervalUs;
  }
  void sent(uint32_t now_us, size_t motor_count) {
    last_sent_us = now_us;
    next_motor = (next_motor + 1) % motor_count;
  }
};
}  // namespace pochi
