#pragma once

#include <cstdint>

namespace main1 {

class StatusLed {
public:
    static constexpr uint32_t kHalfPeriodUs = 50000;

    void begin() { mode_ = Mode::Waiting; }

    bool update(uint32_t now, bool orin_alive, bool motors_alive)
    {
        if (mode_ == Mode::Starting) return false;
        if (!orin_alive || !motors_alive) {
            mode_ = Mode::Waiting;
            return true;
        }
        if (mode_ == Mode::Waiting) {
            mode_ = Mode::Blinking;
            changed_us_ = now;
            blink_on_ = true;
        } else if (now - changed_us_ >= kHalfPeriodUs) {
            changed_us_ = now;
            blink_on_ = !blink_on_;
        }
        return blink_on_;
    }

private:
    enum class Mode : uint8_t { Starting, Waiting, Blinking };
    Mode mode_ = Mode::Starting;
    uint32_t changed_us_ = 0;
    bool blink_on_ = false;
};

}  // namespace main1
