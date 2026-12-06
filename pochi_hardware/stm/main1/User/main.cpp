#include "main.hpp"

#include "app/cyclic_link.hpp"
#include "app/motor_bus.hpp"
#include "app/power_monitor.hpp"
#include "app/status_led.hpp"
#include "irq.hpp"
#include "lib/imu/icm45686.hpp"
#include "lib/imu/imu_attitude.hpp"
#include "lib/stm32/led_tape.hpp"

extern "C" {
extern SPI_HandleTypeDef hspi1, hspi2;
extern TIM_HandleTypeDef htim2, htim5;
extern FDCAN_HandleTypeDef hfdcan1, hfdcan2, hfdcan3;
}

namespace {

uint8_t imu_who_am_i = 0;
main1::Check imu_start = main1::Check::Pending;
main1::Icm45686 imu(hspi2, SPI_Master_NSS_GPIO_Port, SPI_Master_NSS_Pin);
main1::ImuAttitude attitude;
main1::Spi1SlaveDma spi_dma(hspi1, SPI_Slave_NSS_GPIO_Port, SPI_Slave_NSS_Pin);
main1::CyclicLink link(spi_dma);
main1::MotorBus motors(hfdcan1, hfdcan2);
static_assert(MAIN1_POWER_ID >= 0 && MAIN1_POWER_ID <= 0xff);
main1::PowerMonitor power_board(hfdcan3, MAIN1_POWER_ID);
main1::LedTape led_tape(htim2);
main1::StatusLed status_led;

void write_status_led(bool on)
{
    static bool last_on = false;  // CubeMX initializes PB2 low.
    if (on == last_on) return;
    HAL_GPIO_WritePin(LED_MCU_GPIO_Port, LED_MCU_Pin, on ? GPIO_PIN_SET : GPIO_PIN_RESET);
    last_on = on;
}

}  // namespace

void setup()
{
    led_tape.begin();
    HAL_Delay(10);  // Let the IMU finish power-on reset.
    main1::bind_imu_irqs(imu);
    if (HAL_TIM_Base_Start(&htim5) != HAL_OK) {
        Error_Handler();
    }
    imu_start = imu.begin(imu_who_am_i);
    motors.begin();
    power_board.begin();
    spi_dma.begin();
    status_led.begin();
    write_status_led(true);
}

void loop()
{
    static uint32_t last_pass_us = TIM5->CNT;
    const auto pass_us = TIM5->CNT;
    link.note_loop_time(pass_us - last_pass_us);
    last_pass_us = pass_us;
    imu.poll();
    main1::ImuSample sample;
    while (imu.pop_sample(sample)) {
        attitude.update(sample);
    }
    attitude.publish(TIM5->CNT);
    motors.poll(TIM5->CNT);
    power_board.poll(TIM5->CNT);
    link.poll(motors, attitude, power_board, TIM5->CNT);
    const auto now = TIM5->CNT;
    led_tape.set(link.led_levels(motors, now));
    const bool orin_alive = motors.command_fresh(now);
    write_status_led(status_led.update(now, orin_alive, orin_alive && motors.feedback_complete(now)));
}
