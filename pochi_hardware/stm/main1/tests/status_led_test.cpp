#include "app/status_led.hpp"

#include <cassert>

int main()
{
    main1::StatusLed led;
    constexpr auto half = main1::StatusLed::kHalfPeriodUs;
    assert(!led.update(0, false, false));
    assert(!led.update(100, true, true));
    led.begin();
    assert(led.update(200, false, false));
    assert(led.update(300, false, true));  // Orin still absent.
    assert(led.update(400, true, false));  // One or more motors still absent.
    constexpr uint32_t start = 500;
    assert(led.update(start, true, true));
    assert(led.update(start + half - 1, true, true));
    assert(!led.update(start + half, true, true));
    assert(led.update(start + 2 * half, true, true));
    assert(!led.update(start + 3 * half, true, true));
    assert(led.update(start + 3 * half + 1, true, false));  // Timeout overrides blink.
    assert(led.update(start + 3 * half + 2, true, true));   // Reconnect restarts phase.
    assert(!led.update(start + 4 * half + 2, true, true));
    assert(led.update(start + 4 * half + 3, false, true));  // Orin lost while off.

    constexpr uint32_t wrap_start = UINT32_MAX - half + 2;
    assert(led.update(wrap_start, true, true));
    assert(led.update(wrap_start + half - 1, true, true));
    assert(!led.update(wrap_start + half, true, true));
}
