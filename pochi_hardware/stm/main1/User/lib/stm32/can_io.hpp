#pragma once

#include "main.h"
#include "lib/protocol/bytes.hpp"

namespace main1::can_io {

struct Frame {
    uint32_t id = 0;
    CanBytes data{};
};

inline bool begin(FDCAN_HandleTypeDef *bus, uint32_t id, uint32_t mask)
{
    FDCAN_FilterTypeDef filter{};
    filter.IdType = FDCAN_EXTENDED_ID;
    filter.FilterType = FDCAN_FILTER_MASK;
    filter.FilterConfig = FDCAN_FILTER_TO_RXFIFO0;
    filter.FilterID1 = id;
    filter.FilterID2 = mask;
    return bus->Init.Mode == FDCAN_MODE_NORMAL &&
           HAL_FDCAN_ConfigFilter(bus, &filter) == HAL_OK &&
           HAL_FDCAN_ConfigGlobalFilter(bus, FDCAN_REJECT, FDCAN_REJECT,
                                       FDCAN_REJECT_REMOTE, FDCAN_REJECT_REMOTE) == HAL_OK &&
           HAL_FDCAN_Start(bus) == HAL_OK;
}

inline bool healthy(FDCAN_HandleTypeDef *bus)
{
    return (READ_BIT(bus->Instance->PSR, FDCAN_PSR_BO) == 0);
}

inline bool send(FDCAN_HandleTypeDef *bus, uint32_t id, const CanBytes &payload)
{
    if (!healthy(bus) || HAL_FDCAN_GetTxFifoFreeLevel(bus) == 0) return false;
    FDCAN_TxHeaderTypeDef header{};
    header.Identifier = id;
    header.IdType = FDCAN_EXTENDED_ID;
    header.TxFrameType = FDCAN_DATA_FRAME;
    header.DataLength = FDCAN_DLC_BYTES_8;
    header.ErrorStateIndicator = FDCAN_ESI_ACTIVE;
    header.BitRateSwitch = FDCAN_BRS_OFF;
    header.FDFormat = FDCAN_CLASSIC_CAN;
    header.TxEventFifoControl = FDCAN_NO_TX_EVENTS;
    return HAL_FDCAN_AddMessageToTxFifoQ(bus, &header, payload.data()) == HAL_OK;
}

inline bool receive(FDCAN_HandleTypeDef *bus, Frame &frame)
{
    FDCAN_RxHeaderTypeDef rx{};
    uint8_t data[64];
    if (HAL_FDCAN_GetRxMessage(bus, FDCAN_RX_FIFO0, &rx, data) != HAL_OK ||
        rx.IdType != FDCAN_EXTENDED_ID || rx.RxFrameType != FDCAN_DATA_FRAME ||
        rx.FDFormat != FDCAN_CLASSIC_CAN || rx.DataLength != FDCAN_DLC_BYTES_8) {
        return false;
    }
    frame.id = rx.Identifier;
    std::memcpy(frame.data.data(), data, frame.data.size());
    return true;
}

inline bool take_rx_lost(FDCAN_HandleTypeDef *bus)
{
    if (!__HAL_FDCAN_GET_FLAG(bus, FDCAN_FLAG_RX_FIFO0_MESSAGE_LOST)) return false;
    __HAL_FDCAN_CLEAR_FLAG(bus, FDCAN_FLAG_RX_FIFO0_MESSAGE_LOST);
    return true;
}

}  // namespace main1::can_io
