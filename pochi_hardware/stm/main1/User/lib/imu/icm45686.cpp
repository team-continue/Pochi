#include "lib/imu/icm45686.hpp"

namespace main1 {
namespace {
constexpr uint32_t kTimeoutMs = 2;
constexpr uint32_t kTransferTimeoutUs = 1000;  // Less than one nominal 800 Hz period.
constexpr uint8_t kDataReadyBit = 1u << 2;     // INT1_STATUS0.DRDY
}

Check Icm45686::begin(uint8_t &who_am_i)
{
    CLEAR_BIT(EXTI->IMR1, SPI_Master_INT_Pin);
    if (spi_.hdmarx == nullptr || spi_.hdmatx == nullptr) {
        return Check::IoError;
    }
    device_.transport = {this, read_reg, write_reg, sleep_us, UI_SPI4};
    who_am_i = 0;
    if (inv_imu_get_who_am_i(&device_, &who_am_i) != INV_IMU_OK) {
        return Check::IoError;
    }
    if (who_am_i != INV_IMU_WHOAMI) {
        return Check::Mismatch;
    }

    const inv_imu_int_pin_config_t pin{
        INTX_CONFIG2_INTX_POLARITY_HIGH, INTX_CONFIG2_INTX_MODE_PULSE,
        INTX_CONFIG2_INTX_DRIVE_PP,
    };
    if (inv_imu_soft_reset(&device_) != INV_IMU_OK ||
        inv_imu_set_pin_config_int(&device_, INV_IMU_INT1, &pin) != INV_IMU_OK ||
        inv_imu_set_accel_fsr(&device_, ACCEL_CONFIG0_ACCEL_UI_FS_SEL_16_G) != INV_IMU_OK ||
        inv_imu_set_gyro_fsr(&device_, GYRO_CONFIG0_GYRO_UI_FS_SEL_2000_DPS) != INV_IMU_OK ||
        inv_imu_set_accel_frequency(&device_, ACCEL_CONFIG0_ACCEL_ODR_800_HZ) != INV_IMU_OK ||
        inv_imu_set_gyro_frequency(&device_, GYRO_CONFIG0_GYRO_ODR_800_HZ) != INV_IMU_OK ||
        inv_imu_set_accel_ln_bw(&device_, IPREG_SYS2_REG_131_ACCEL_UI_LPFBW_DIV_4) != INV_IMU_OK ||
        inv_imu_set_gyro_ln_bw(&device_, IPREG_SYS1_REG_172_GYRO_UI_LPFBW_DIV_4) != INV_IMU_OK ||
        inv_imu_set_accel_mode(&device_, PWR_MGMT0_ACCEL_MODE_LN) != INV_IMU_OK ||
        inv_imu_set_gyro_mode(&device_, PWR_MGMT0_GYRO_MODE_LN) != INV_IMU_OK) {
        return Check::IoError;
    }

    // Leave DRDY disabled during gyro startup. No blocking bus I/O after it is armed.
    HAL_Delay((GYR_STARTUP_TIME_US + 999) / 1000);
    // Write both routing bytes explicitly: the pinned vendor helper does not
    // initialize the AUX1 DRDY bit or every reserved bit in its local struct.
    constexpr uint8_t sources[] = {kDataReadyBit, 0};
    uint8_t ignored_status = 0;
    if (inv_imu_read_reg(&device_, INT1_STATUS0, 1, &ignored_status) != INV_IMU_OK) {
        return Check::IoError;
    }
    __HAL_GPIO_EXTI_CLEAR_IT(SPI_Master_INT_Pin);
    if (inv_imu_write_reg(&device_, INT1_CONFIG0, sizeof(sources), sources) != INV_IMU_OK) {
        return Check::IoError;
    }
    stage_ = Stage::Idle;
    SET_BIT(EXTI->IMR1, SPI_Master_INT_Pin);
    return Check::Pass;
}

void Icm45686::sleep_us(uint32_t duration)
{
    const uint32_t start = TIM5->CNT;
    while (static_cast<uint32_t>(TIM5->CNT - start) < duration) {}
}

void Icm45686::on_data_ready(uint32_t timestamp_us)
{
    if (stage_ == Stage::Disabled) {
        return;
    }
    const uint32_t sequence = ++irq_count_;
    if (stage_ != Stage::Idle || HAL_DMA_GetState(spi_.hdmatx) != HAL_DMA_STATE_READY) {
        ++busy_drops_;
        return;
    }
    timestamp_us_ = timestamp_us;
    active_sequence_ = sequence;
    // Follow the TDK DRDY sequence: read/clear interrupt status before sampling.
    start_transfer(Stage::Status, status_tx_.data(), status_tx_.size());
}

void Icm45686::start_transfer(Stage stage, const uint8_t *tx, uint16_t size)
{
    stage_ = stage;
    HAL_GPIO_WritePin(cs_port_, cs_pin_, GPIO_PIN_RESET);
    if (HAL_SPI_TransmitReceive_DMA(&spi_, tx, rx_.data(), size) != HAL_OK) {
        on_transfer_error();
    }
}

void Icm45686::on_transfer_done()
{
    HAL_GPIO_WritePin(cs_port_, cs_pin_, GPIO_PIN_SET);
    const Stage stage = stage_;
    if (stage != Stage::Status && stage != Stage::Data) {
        return;
    }
    __DMB();
    const uint32_t transfer_us = TIM5->CNT - timestamp_us_;
    if (active_sequence_ != irq_count_ || transfer_us >= kTransferTimeoutUs ||
        __HAL_GPIO_EXTI_GET_IT(SPI_Master_INT_Pin) != RESET) {
        ++stale_drops_;
    } else if (stage == Stage::Status) {
        if ((rx_[1] & kDataReadyBit) != 0) {
            stage_ = Stage::NeedData;
            return;
        }
        ++not_ready_;
    } else {
        const auto head = head_.load(std::memory_order_relaxed);
        if (head - tail_.load(std::memory_order_acquire) < samples_.size()) {
            samples_[head % samples_.size()] = {timestamp_us_, active_sequence_, rx_};
            head_.store(head + 1, std::memory_order_release);
        } else {
            ++queue_drops_;
        }
        if (transfer_us > max_transfer_us_) {
            max_transfer_us_ = transfer_us;
        }
    }
    stage_ = Stage::Idle;
}

void Icm45686::on_transfer_error()
{
    HAL_GPIO_WritePin(cs_port_, cs_pin_, GPIO_PIN_SET);
    if (stage_ == Stage::Status || stage_ == Stage::Data) {
        ++transfer_errors_;
        stage_ = Stage::Recover;
    }
}

void Icm45686::recover_transfer()
{
    // Reset the SPI2 FIFOs and any half-finished DMA channels in thread context.
    const auto mask = __get_PRIMASK();
    __disable_irq();
    CLEAR_BIT(spi_.Instance->CR2, SPI_CR2_RXDMAEN | SPI_CR2_TXDMAEN | SPI_CR2_ERRIE);
    __HAL_RCC_SPI2_FORCE_RESET();
    __HAL_RCC_SPI2_RELEASE_RESET();
    HAL_GPIO_WritePin(cs_port_, cs_pin_, GPIO_PIN_SET);
    for (auto *dma : {spi_.hdmarx, spi_.hdmatx}) {
        if (HAL_DMA_GetState(dma) == HAL_DMA_STATE_BUSY) {
            HAL_DMA_Abort(dma);
        }
    }
    __set_PRIMASK(mask);
    uint8_t ignored_status = 0;
    stage_ = HAL_SPI_Init(&spi_) == HAL_OK &&
                     inv_imu_read_reg(&device_, INT1_STATUS0, 1, &ignored_status) == INV_IMU_OK
                 ? Stage::Idle : Stage::Disabled;
}

void Icm45686::poll()
{
    const auto stage = stage_;
    if (stage == Stage::Idle || stage == Stage::Disabled) {
        return;
    }
    const auto mask = __get_PRIMASK();
    __disable_irq();
    if ((stage_ == Stage::Status || stage_ == Stage::NeedData || stage_ == Stage::Data) &&
        static_cast<uint32_t>(TIM5->CNT - timestamp_us_) >= kTransferTimeoutUs) {
        ++transfer_timeouts_;
        stage_ = Stage::Recover;
    }
    // On a short status transfer, the TX DMA IRQ can still be pending after RX.
    if (stage_ == Stage::NeedData && HAL_DMA_GetState(spi_.hdmatx) == HAL_DMA_STATE_READY) {
        if (active_sequence_ == irq_count_ && __HAL_GPIO_EXTI_GET_IT(SPI_Master_INT_Pin) == RESET) {
            start_transfer(Stage::Data, sample_tx_.data(), sample_tx_.size());
        } else {
            ++stale_drops_;
            stage_ = Stage::Idle;
        }
    }
    const bool recover = stage_ == Stage::Recover;
    __set_PRIMASK(mask);
    if (recover) {
        recover_transfer();
    }
}

bool Icm45686::pop_sample(ImuSample &sample)
{
    const auto tail = tail_.load(std::memory_order_relaxed);
    if (tail == head_.load(std::memory_order_acquire)) {
        return false;
    }
    const auto &slot = samples_[tail % samples_.size()];
    sample = decode_imu_sample(slot.bytes, slot.timestamp_us, slot.sequence,
                               device_.endianness_data == SREG_CTRL_SREG_DATA_BIG_ENDIAN);
    tail_.store(tail + 1, std::memory_order_release);
    return true;
}

int Icm45686::read_reg(void *context, uint8_t reg, uint8_t *data, uint32_t size)
{
    auto &self = *static_cast<Icm45686 *>(context);
    if (size == 0 || size > UINT16_MAX) {
        return -1;
    }
    const auto address = static_cast<uint8_t>(reg | 0x80);
    uint8_t ignored = 0;
    HAL_GPIO_WritePin(self.cs_port_, self.cs_pin_, GPIO_PIN_RESET);
    auto status = HAL_SPI_TransmitReceive(&self.spi_, &address, &ignored, 1, kTimeoutMs);
    if (status == HAL_OK) {
        // HAL_SPI_Receive uses its buffer as the dummy TX data in 2-line master mode.
        for (uint32_t i = 0; i < size; ++i) {
            data[i] = 0;
        }
        status = HAL_SPI_Receive(&self.spi_, data, static_cast<uint16_t>(size), kTimeoutMs);
    }
    HAL_GPIO_WritePin(self.cs_port_, self.cs_pin_, GPIO_PIN_SET);
    return status == HAL_OK ? 0 : -1;
}

int Icm45686::write_reg(void *context, uint8_t reg, const uint8_t *data, uint32_t size)
{
    auto &self = *static_cast<Icm45686 *>(context);
    if (size == 0 || size > UINT16_MAX) {
        return -1;
    }
    const auto address = static_cast<uint8_t>(reg & 0x7f);
    HAL_GPIO_WritePin(self.cs_port_, self.cs_pin_, GPIO_PIN_RESET);
    auto status = HAL_SPI_Transmit(&self.spi_, &address, 1, kTimeoutMs);
    if (status == HAL_OK) {
        status = HAL_SPI_Transmit(&self.spi_, data, static_cast<uint16_t>(size), kTimeoutMs);
    }
    HAL_GPIO_WritePin(self.cs_port_, self.cs_pin_, GPIO_PIN_SET);
    return status == HAL_OK ? 0 : -1;
}

}  // namespace main1
