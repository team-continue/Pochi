#pragma once

#include "main.h"
#include "lib/protocol/motor_types.hpp"
#include "lib/stm32/can_io.hpp"
#include "app/joint_layout.hpp"

namespace main1 {

class MotorBus {
public:
    struct Status {
        bool have_command, command_fresh, allow_mit, require_zero, hold;
        uint16_t accepted_sequence, enabled, selected, healthy_buses;
    };

    MotorBus(FDCAN_HandleTypeDef &a, FDCAN_HandleTypeDef &b) : buses_{&a, &b} {}

    void begin();
    void poll(uint32_t now);
    bool apply(uint16_t sequence, uint16_t enable, bool stop, bool hold, bool release,
               const std::array<motor::Target, layout::kMotors> &targets, uint32_t now);
    Status status(uint32_t now) const;
    // A copy with `valid` and `slow_valid` reduced to what is still fresh.
    motor::Feedback feedback(std::size_t slot, uint32_t now) const;
    FDCAN_HandleTypeDef *bus(std::size_t index) const { return buses_[index]; }
    const can_io::Monitor &monitor(std::size_t index) const { return monitors_[index]; }
    bool command_fresh(uint32_t now) const;
    bool feedback_complete(uint32_t now) const;
#ifdef MAIN1_CAN_SCAN
    // Reports 0-3: seen-ID bitmaps (bus 1 IDs 0-63, 64-127, then bus 2).
    // Reports 4-5: frame count (u16), last source ID, last type, four zero bytes.
    CanBytes scan_report(std::size_t index) const;
#endif

private:
    struct Joint {
        motor::Feedback state{};
        float raw_q = 0;
        float joint_q = 0;
        uint32_t mode_us = 0;
        std::array<uint32_t, 4> slow_us{};  // iq, voltage, velocity, rotation
        float hold_q = 0;
        uint32_t enabled_us = 0;
    };

    bool send(const Joint &joint, uint32_t id, const CanBytes &payload);
    bool read(const Joint &joint, uint16_t index);
    bool send_target(std::size_t index, motor::Target target);
    void receive(uint8_t bus, uint32_t id, const CanBytes &data, uint32_t now);
    uint16_t validity(const Joint &joint, uint32_t now) const;
    uint16_t bus_health() const;
    bool ready(std::size_t index, uint32_t now) const;
    void disarm();
    // Freeze the targets of the armed motors; the torque state is left alone.
    void hold();
    void service_joint(std::size_t index, uint32_t now);
    void next_enable(uint32_t now);
    const std::array<FDCAN_HandleTypeDef *, layout::kMotorBuses> buses_;
    std::array<can_io::Monitor, layout::kMotorBuses> monitors_{};
    std::array<Joint, layout::kMotors> joints_{};
    std::array<motor::Target, layout::kMotors> targets_{};
    uint16_t accepted_sequence_ = 0;
    uint16_t selected_ = 0, enabled_ = 0, stop_pending_ = layout::kAll;
    uint32_t accepted_us_ = 0, last_slot_us_ = 0, last_diag_us_ = 0;
    uint32_t enable_spacing_us_ = 0, preload_us_ = 0, attempt_us_ = 0;
    std::size_t slot_ = 0, diag_slot_ = 0;
    std::size_t enabling_ = layout::kMotors;
    uint8_t attempts_ = 0;
    bool have_command_ = false, command_fresh_ = false, require_zero_ = true, preloaded_ = false;
    bool hold_ = false;
#ifdef MAIN1_CAN_SCAN
    struct Scan {
        std::array<uint8_t, 16> seen{};
        uint16_t frames = 0;
        uint8_t last_source = 0, last_type = 0;
    };
    std::array<Scan, 2> scan_{};
    uint8_t scan_id_ = 0;
#endif
};

}  // namespace main1
