#pragma once

#include "main.h"
#include "lib/protocol/bytes.hpp"

namespace main1::can_io {

struct Frame {
    uint32_t id = 0;
    CanBytes data{};
};

// Per-bus error bookkeeping. PSR is read in exactly one place (service), since
// reading it clears the last error code.
struct Monitor {
    bool started = false, bus_off = false, error_passive = false, warning = false;
    uint8_t last_error = 0;  // Last real LEC (1..6), 0 = none since start.
    uint16_t recoveries = 0, rx_lost = 0;
    uint32_t recover_us = 0;
};

constexpr uint32_t kRecoverSpacingUs = 200000;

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

inline void abort_tx(FDCAN_HandleTypeDef *bus)
{
    HAL_FDCAN_AbortTxRequest(bus, FDCAN_TX_BUFFER0 | FDCAN_TX_BUFFER1 | FDCAN_TX_BUFFER2);
}

// Sample the error state once per main-loop pass and leave bus-off on our own.
// The peripheral sets CCCR.INIT when it goes bus-off; clearing it starts the
// standard recovery (129 x 11 recessive bits). Queued frames are dropped first
// so that a stale motion command cannot go out when the bus comes back.
inline void service(FDCAN_HandleTypeDef *bus, Monitor &monitor, uint32_t now)
{
    if (!monitor.started) return;
    const auto psr = bus->Instance->PSR;
    if (const auto lec = psr & FDCAN_PSR_LEC; lec != 0 && lec != 7) {
        monitor.last_error = static_cast<uint8_t>(lec);
    }
    monitor.bus_off = (psr & FDCAN_PSR_BO) != 0;
    monitor.error_passive = (psr & FDCAN_PSR_EP) != 0;
    monitor.warning = (psr & FDCAN_PSR_EW) != 0;
    if (__HAL_FDCAN_GET_FLAG(bus, FDCAN_FLAG_RX_FIFO0_MESSAGE_LOST)) {
        __HAL_FDCAN_CLEAR_FLAG(bus, FDCAN_FLAG_RX_FIFO0_MESSAGE_LOST);
        ++monitor.rx_lost;
    }
    if (monitor.bus_off && (bus->Instance->CCCR & FDCAN_CCCR_INIT) != 0 &&
        now - monitor.recover_us >= kRecoverSpacingUs) {
        monitor.recover_us = now;
        abort_tx(bus);
        CLEAR_BIT(bus->Instance->CCCR, FDCAN_CCCR_INIT);
        ++monitor.recoveries;
    }
}

inline bool healthy(const Monitor &monitor) { return monitor.started && !monitor.bus_off; }

inline bool send(FDCAN_HandleTypeDef *bus, uint32_t id, const CanBytes &payload)
{
    // CCCR.INIT is set while bus-off; do not queue frames that cannot leave.
    if ((bus->Instance->CCCR & FDCAN_CCCR_INIT) != 0 || HAL_FDCAN_GetTxFifoFreeLevel(bus) == 0) {
        return false;
    }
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

}  // namespace main1::can_io
