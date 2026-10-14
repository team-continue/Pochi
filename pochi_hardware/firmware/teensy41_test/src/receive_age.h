#pragma once
#include <cstdint>

namespace pochi {
// CAN receive interrupts may publish a timestamp newer than the loop's
// previously sampled "now". Unsigned subtraction then looks ~71 minutes old.
// Keep one receive timestamp snapshot; resample the clock AFTER it if needed.
// Resampling (rather than clamping to zero) also preserves genuine long ages.
template <typename Clock>
inline uint32_t elapsed_receive_us(uint32_t observed_now_us,
                                   uint32_t received_us, Clock read_clock) {
  const uint32_t age = static_cast<uint32_t>(observed_now_us - received_us);
  if (age >= 0x80000000UL) {
    return static_cast<uint32_t>(read_clock() - received_us);
  }
  return age;
}
}  // namespace pochi
