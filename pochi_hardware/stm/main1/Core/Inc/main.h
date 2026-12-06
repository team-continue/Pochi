/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.h
  * @brief          : Header for main.c file.
  *                   This file contains the common defines of the application.
  ******************************************************************************
  * @attention
  *
  * Copyright (c) 2026 STMicroelectronics.
  * All rights reserved.
  *
  * This software is licensed under terms that can be found in the LICENSE file
  * in the root directory of this software component.
  * If no LICENSE file comes with this software, it is provided AS-IS.
  *
  ******************************************************************************
  */
/* USER CODE END Header */

/* Define to prevent recursive inclusion -------------------------------------*/
#ifndef __MAIN_H
#define __MAIN_H

#ifdef __cplusplus
extern "C" {
#endif

/* Includes ------------------------------------------------------------------*/
#include "stm32g4xx_hal.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */

/* USER CODE END Includes */

/* Exported types ------------------------------------------------------------*/
/* USER CODE BEGIN ET */

/* USER CODE END ET */

/* Exported constants --------------------------------------------------------*/
/* USER CODE BEGIN EC */

/* USER CODE END EC */

/* Exported macro ------------------------------------------------------------*/
/* USER CODE BEGIN EM */

/* USER CODE END EM */

void HAL_TIM_MspPostInit(TIM_HandleTypeDef *htim);

/* Exported functions prototypes ---------------------------------------------*/
void Error_Handler(void);

/* USER CODE BEGIN EFP */

/* USER CODE END EFP */

/* Private defines -----------------------------------------------------------*/
#define LED_PWM_IN2_Pin GPIO_PIN_1
#define LED_PWM_IN2_GPIO_Port GPIOA
#define JTAG_TX_Pin GPIO_PIN_2
#define JTAG_TX_GPIO_Port GPIOA
#define JTAG_RX_Pin GPIO_PIN_3
#define JTAG_RX_GPIO_Port GPIOA
#define SPI_Slave_NSS_Pin GPIO_PIN_4
#define SPI_Slave_NSS_GPIO_Port GPIOA
#define SPI_Slave_SCK_Pin GPIO_PIN_5
#define SPI_Slave_SCK_GPIO_Port GPIOA
#define SPI_Slave_MISO_Pin GPIO_PIN_6
#define SPI_Slave_MISO_GPIO_Port GPIOA
#define SPI_Slave_MOSI_Pin GPIO_PIN_7
#define SPI_Slave_MOSI_GPIO_Port GPIOA
#define LED_MCU_Pin GPIO_PIN_2
#define LED_MCU_GPIO_Port GPIOB
#define TTL_TX_Pin GPIO_PIN_10
#define TTL_TX_GPIO_Port GPIOB
#define TTL_RX_Pin GPIO_PIN_11
#define TTL_RX_GPIO_Port GPIOB
#define SPI_Master_NSS_Pin GPIO_PIN_12
#define SPI_Master_NSS_GPIO_Port GPIOB
#define SPI_Master_SCK_Pin GPIO_PIN_13
#define SPI_Master_SCK_GPIO_Port GPIOB
#define SPI_Master_MISO_Pin GPIO_PIN_14
#define SPI_Master_MISO_GPIO_Port GPIOB
#define SPI_Master_MOSI_Pin GPIO_PIN_15
#define SPI_Master_MOSI_GPIO_Port GPIOB
#define SPI_Master_INT_Pin GPIO_PIN_8
#define SPI_Master_INT_GPIO_Port GPIOA
#define SPI_Master_INT_EXTI_IRQn EXTI9_5_IRQn
#define RS485_TX_Pin GPIO_PIN_9
#define RS485_TX_GPIO_Port GPIOA
#define RS485_RX_Pin GPIO_PIN_10
#define RS485_RX_GPIO_Port GPIOA
#define RS485_DE_Pin GPIO_PIN_12
#define RS485_DE_GPIO_Port GPIOA
#define LED_PWM_IN1_Pin GPIO_PIN_15
#define LED_PWM_IN1_GPIO_Port GPIOA
#define BOOT0_Pin GPIO_PIN_8
#define BOOT0_GPIO_Port GPIOB

/* USER CODE BEGIN Private defines */

/* USER CODE END Private defines */

#ifdef __cplusplus
}
#endif

#endif /* __MAIN_H */
