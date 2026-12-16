#pragma once

#include <atomic>

#include "imu_sample.hpp"
#include "main.h"
#include "imu/inv_imu_driver.h"
#include "lib/check.hpp"

namespace main1 {

class Icm45686 {
public:
    Icm45686(SPI_HandleTypeDef &spi, GPIO_TypeDef *cs_port, uint16_t cs_pin)
        : spi_(spi), cs_port_(cs_port), cs_pin_(cs_pin) {}

    Check begin(uint8_t &who_am_i);
    void poll();
    bool pop_sample(ImuSample &sample);

    // SPI2 DMA callbacks and the PA8 EXTI callback share a preemption priority.
    void on_data_ready(uint32_t timestamp_us);
    void on_transfer_done();
    void on_transfer_error();

private:
    enum class Stage : uint8_t { Disabled, Idle, Status, NeedData, Data, Recover };
    struct CapturedBurst {
        uint32_t timestamp_us;
        uint32_t sequence;
        ImuBurst bytes;
    };

    void start_transfer(Stage stage, const uint8_t *tx, uint16_t size);
    void recover_transfer();
    static void sleep_us(uint32_t duration);
    static int read_reg(void *context, uint8_t reg, uint8_t *data, uint32_t size);
    static int write_reg(void *context, uint8_t reg, const uint8_t *data, uint32_t size);

    SPI_HandleTypeDef &spi_;
    GPIO_TypeDef *cs_port_;
    uint16_t cs_pin_;
    inv_imu_device_t device_{};

    std::array<uint8_t, 2> status_tx_{INT1_STATUS0 | 0x80, 0};
    ImuBurst sample_tx_{ACCEL_DATA_X1_UI | 0x80};
    ImuBurst rx_{};
    volatile Stage stage_ = Stage::Disabled;
    volatile uint32_t timestamp_us_ = 0;
    uint32_t active_sequence_ = 0;

    // Single producer (SPI2 DMA IRQ), single consumer (loop).
    std::array<CapturedBurst, 32> samples_{};
    std::atomic<uint32_t> head_{0};
    std::atomic<uint32_t> tail_{0};
    // Debugger-readable acquisition statistics.
    volatile uint32_t irq_count_ = 0;
    volatile uint32_t busy_drops_ = 0;
    volatile uint32_t stale_drops_ = 0;
    volatile uint32_t queue_drops_ = 0;
    volatile uint32_t not_ready_ = 0;
    volatile uint32_t transfer_errors_ = 0;
    volatile uint32_t transfer_timeouts_ = 0;
    volatile uint32_t max_transfer_us_ = 0;
};

}  // namespace main1
