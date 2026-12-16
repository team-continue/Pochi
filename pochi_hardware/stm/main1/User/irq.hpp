#pragma once

#include "main.h"

namespace main1 {

class Icm45686;
class Spi1SlaveDma;

void bind_imu_irqs(Icm45686 &imu);
bool bind_spi1_dma_irqs(Spi1SlaveDma &slave, SPI_HandleTypeDef &spi);

}  // namespace main1
