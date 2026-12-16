#pragma once

#include "main.h"
#include <array>
#include <cstdint>

namespace main1 {

class LedTape {
public:
    explicit LedTape(TIM_HandleTypeDef &timer) : timer_(timer) {}

    void begin()
    {
        __HAL_TIM_SET_COMPARE(&timer_, TIM_CHANNEL_1, 0);
        __HAL_TIM_SET_COMPARE(&timer_, TIM_CHANNEL_2, 0);
        if (HAL_TIM_PWM_Start(&timer_, TIM_CHANNEL_1) != HAL_OK ||
            HAL_TIM_PWM_Start(&timer_, TIM_CHANNEL_2) != HAL_OK) {
            Error_Handler();
        }
    }

    void set(const std::array<uint8_t, 2> &levels)
    {
        if (levels == applied_) return;
        const uint32_t ticks = __HAL_TIM_GET_AUTORELOAD(&timer_) + 1;
        __HAL_TIM_SET_COMPARE(&timer_, TIM_CHANNEL_1, compare(levels[0], ticks));
        __HAL_TIM_SET_COMPARE(&timer_, TIM_CHANNEL_2, compare(levels[1], ticks));
        applied_ = levels;
    }

private:
    static constexpr uint32_t compare(uint8_t level, uint32_t ticks)
    {
        // In PWM1 mode CCR=0 is always low; CCR=ARR+1 is always high.
        return (ticks * level + 127) / 255;
    }

    TIM_HandleTypeDef &timer_;
    std::array<uint8_t, 2> applied_{};
};

}  // namespace main1
