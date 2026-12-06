#pragma once

#include "main.h"
#include <array>
#include <cstdint>

namespace main1 {

class Spi1SlaveDma {
public:
    // One cyclic frame; CyclicLink asserts that this matches the protocol.
    using Buffer = std::array<uint8_t, 808>;

    Spi1SlaveDma(SPI_HandleTypeDef &spi, GPIO_TypeDef *nss_port, uint16_t nss_pin)
        : spi_(spi), nss_port_(nss_port), nss_pin_(nss_pin) {}

    void begin();
    // RX is only safe to consume synchronously, before arming the next transfer.
    const Buffer *poll(uint32_t now);
    Buffer *writable_tx();
    void start();
    uint32_t transport_errors() const { return transport_errors_; }
    void on_rx_done() { rx_done_ = true; }
    void on_dma_error() { dma_error_ = true; }

private:
    bool deselected() const;
    bool arm();
    void reset_transfer();

    SPI_HandleTypeDef &spi_;
    GPIO_TypeDef *nss_port_;
    uint16_t nss_pin_;
    Buffer rx_{};
    Buffer tx_{};
    volatile bool rx_done_ = false;
    volatile bool dma_error_ = false;
    bool armed_ = false;
    bool enabled_ = false;
    bool short_pending_ = false;
    uint32_t deselected_at_ = 0;
    uint32_t transport_errors_ = 0;
};

}  // namespace main1
