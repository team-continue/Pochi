#include "irq.hpp"
#include "lib/imu/icm45686.hpp"
#include "lib/stm32/spi1_slave_dma.hpp"

namespace main1 {
namespace {

Spi1SlaveDma *spi1_dma = nullptr;

void dma_rx_done(DMA_HandleTypeDef *)
{
    spi1_dma->on_rx_done();
}

void dma_error(DMA_HandleTypeDef *)
{
    spi1_dma->on_dma_error();
}

}  // namespace

bool bind_spi1_dma_irqs(Spi1SlaveDma &slave, SPI_HandleTypeDef &spi)
{
    spi1_dma = &slave;
    return spi.hdmarx != nullptr && spi.hdmatx != nullptr &&
           HAL_DMA_RegisterCallback(spi.hdmarx, HAL_DMA_XFER_CPLT_CB_ID, dma_rx_done) == HAL_OK &&
           HAL_DMA_RegisterCallback(spi.hdmarx, HAL_DMA_XFER_ERROR_CB_ID, dma_error) == HAL_OK &&
           HAL_DMA_RegisterCallback(spi.hdmatx, HAL_DMA_XFER_ERROR_CB_ID, dma_error) == HAL_OK;
}

}  // namespace main1

namespace {
main1::Icm45686 *imu = nullptr;
}

void main1::bind_imu_irqs(Icm45686 &device)
{
    imu = &device;
}

extern "C" void HAL_GPIO_EXTI_Callback(uint16_t pin)
{
    const uint32_t timestamp_us = TIM5->CNT;
    if (pin == SPI_Master_INT_Pin && imu != nullptr) {
        imu->on_data_ready(timestamp_us);
    }
}

extern "C" void HAL_SPI_TxRxCpltCallback(SPI_HandleTypeDef *spi)
{
    if (spi->Instance == SPI2 && imu != nullptr) {
        imu->on_transfer_done();
    }
}

extern "C" void HAL_SPI_ErrorCallback(SPI_HandleTypeDef *spi)
{
    if (spi->Instance == SPI2 && imu != nullptr) {
        imu->on_transfer_error();
    }
}
