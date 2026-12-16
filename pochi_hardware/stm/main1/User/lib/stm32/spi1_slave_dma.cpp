#include "lib/stm32/spi1_slave_dma.hpp"
#include "irq.hpp"

#include <initializer_list>

namespace main1 {

bool Spi1SlaveDma::deselected() const
{
    return HAL_GPIO_ReadPin(nss_port_, nss_pin_) == GPIO_PIN_SET;
}

void Spi1SlaveDma::begin()
{
    enabled_ = bind_spi1_dma_irqs(*this, spi_);
}

bool Spi1SlaveDma::arm()
{
    rx_done_ = false;
    dma_error_ = false;
    short_pending_ = false;
    const auto dr = reinterpret_cast<uintptr_t>(&spi_.Instance->DR);
    __DMB();
    if (HAL_DMA_Start_IT(spi_.hdmarx, dr, reinterpret_cast<uintptr_t>(rx_.data()),
                         rx_.size()) != HAL_OK ||
        HAL_DMA_Start_IT(spi_.hdmatx, reinterpret_cast<uintptr_t>(tx_.data()), dr,
                         tx_.size()) != HAL_OK) {
        return false;
    }

    SET_BIT(spi_.Instance->CR2, SPI_CR2_RXDMAEN | SPI_CR2_TXDMAEN);
    __HAL_SPI_ENABLE(&spi_);
    return true;
}

void Spi1SlaveDma::reset_transfer()
{
    // Neither the HAL slave DMA completion nor HAL_SPI_Abort is used here:
    // they can wait for BSY, which may stick in slave mode (ES0430 §2.18.2).
    // With NSS high, stop DMA and reset SPI1 to discard any residual FIFO data.
    const auto primask = __get_PRIMASK();
    __disable_irq();
    CLEAR_BIT(spi_.Instance->CR2, SPI_CR2_RXDMAEN | SPI_CR2_TXDMAEN);
    for (auto *dma : {spi_.hdmarx, spi_.hdmatx}) {
        if (HAL_DMA_GetState(dma) == HAL_DMA_STATE_BUSY) {
            HAL_DMA_Abort(dma);
        }
    }
    __HAL_RCC_SPI1_FORCE_RESET();
    __HAL_RCC_SPI1_RELEASE_RESET();
    __set_PRIMASK(primask);
    enabled_ = HAL_SPI_Init(&spi_) == HAL_OK;
    armed_ = false;
}

const Spi1SlaveDma::Buffer *Spi1SlaveDma::poll(uint32_t now)
{
    if (!enabled_) return nullptr;
    if (!deselected()) {
        short_pending_ = false;
        return nullptr;
    }
    if (!armed_) return nullptr;

    const bool complete = rx_done_;
    const auto remaining = __HAL_DMA_GET_COUNTER(spi_.hdmarx);
    const bool extra_data = (__HAL_SPI_GET_FLAG(&spi_, SPI_FLAG_OVR) != RESET) ||
                            (spi_.Instance->SR & SPI_SR_FRLVL) != 0;
    const bool error = dma_error_ || (complete && extra_data);
    if (!error && !complete) {
        if (remaining == 0 || remaining == rx_.size()) return nullptr;

        // Allow the final RX DMA beat to settle before classifying a short CS.
        if (!short_pending_) {
            short_pending_ = true;
            deselected_at_ = now;
        }
        if (now - deselected_at_ < 1000) return nullptr;
    }
    reset_transfer();
    __DMB();
    if (complete && !error) return &rx_;
    ++transport_errors_;
    return nullptr;
}

Spi1SlaveDma::Buffer *Spi1SlaveDma::writable_tx()
{
    return enabled_ && !armed_ && deselected() ? &tx_ : nullptr;
}

void Spi1SlaveDma::start()
{
    // No writes to TX after arming; DMA owns the buffer until the next poll.
    if (enabled_ && !armed_ && deselected() && !(armed_ = arm())) {
        ++transport_errors_;
        reset_transfer();
    }
}

}  // namespace main1
