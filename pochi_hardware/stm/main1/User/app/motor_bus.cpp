#include "app/motor_bus.hpp"
#include "lib/protocol/robostride02.hpp"
#include "lib/stm32/can_io.hpp"

#include <algorithm>
#include <iterator>

namespace main1 {
namespace {

using namespace layout;
using namespace motor;
#if defined(MAIN1_CAN_SCAN) && defined(MAIN1_ALLOW_MIT)
#error "MAIN1_CAN_SCAN is a read-only diagnostic build; do not combine it with MAIN1_ALLOW_MIT"
#endif
#ifdef MAIN1_ALLOW_MIT
constexpr bool kAllowMit = true;
#else
constexpr bool kAllowMit = false;
#endif

// Background Type 17 reads, one every 10 ms: each parameter of each motor is
// refreshed every 0.6 s. The position is read by service_joint instead.
constexpr uint16_t kDiagParams[]{rs02::kMode, rs02::kIq, rs02::kVoltage,
                                 rs02::kVelocity, rs02::kRotation};
constexpr uint8_t kSlowBits[]{1, 2, 4, 8};  // iq, voltage, velocity, rotation
constexpr uint32_t kDiagTimeoutUs = 2000000;
constexpr uint32_t kSlotUs = 10000 / kSlotsPerBus;
constexpr uint32_t kEnableSpacingUs = 100000;
constexpr uint32_t kRetryUs = 10000;
constexpr uint32_t kStartupHoldUs = 100000;
constexpr uint8_t kMaxAttempts = 20;
constexpr uint16_t bit(std::size_t index) { return static_cast<uint16_t>(1u << index); }

}  // namespace

void MotorBus::begin()
{
    for (std::size_t i = 0; i < joints_.size(); ++i) {
        joints_[i].state.bus = motor_bus(i);
        joints_[i].state.id = motor_id(i);
    }
    for (std::size_t i = 0; i < buses_.size(); ++i) {
#ifdef MAIN1_CAN_SCAN
        const bool started = can_io::begin(buses_[i], 0, 0);  // Accept every extended ID.
#else
        const bool started = can_io::begin(buses_[i], rs02::kMaster, 0xff);
#endif
        monitors_[i].started = started;
    }
}

uint16_t MotorBus::bus_health() const
{
    uint16_t mask = 0;
    for (std::size_t i = 0; i < buses_.size(); ++i) {
        if (can_io::healthy(monitors_[i])) mask |= bit(i);
    }
    return mask;
}

bool MotorBus::send(const Joint &joint, uint32_t id, const CanBytes &payload)
{
    const std::size_t index = joint.state.bus - 1;
    return monitors_[index].started && can_io::send(buses_[index], id, payload);
}

bool MotorBus::read(const Joint &joint, uint16_t index)
{
    return send(joint, rs02::addressed(rs02::kRead, joint.state.id),
                rs02::read_parameter(index));
}

bool MotorBus::send_target(std::size_t index, Target target)
{
    const auto &joint = joints_[index];
    CanBytes payload{};
    const auto id = rs02::mit(joint.state.id, target, kZero[index], joint.raw_q, payload);
    return send(joint, id, payload);
}

void MotorBus::receive(uint8_t bus, uint32_t id, const CanBytes &data, uint32_t now)
{
#ifdef MAIN1_CAN_SCAN
    {
        auto &scan = scan_[bus - 1];
        const auto source = static_cast<uint8_t>(id >> 8);
        if (source < 128) scan.seen[source / 8] |= static_cast<uint8_t>(1u << (source % 8));
        ++scan.frames;
        scan.last_source = source;
        scan.last_type = static_cast<uint8_t>((id >> 24) & 0x1f);
    }
#endif
    const auto motor = motor_index(bus, static_cast<uint8_t>(id >> 8));
    if ((id & 0xff) != rs02::kMaster || motor >= joints_.size()) {
        return;
    }
    auto &joint = joints_[motor];
    auto &m = joint.state;
    const auto note_position = [&](float raw) {
        joint.raw_q = raw;
        joint.joint_q = rs02::joint_position(raw, kZero[motor]);
        m.position_us = now;
        m.valid |= Position;
    };
    switch ((id >> 24) & 0x1f) {
    case rs02::kFeedback:
        note_position(rs02::from_range(rs02::be16(data.data()), rs02::kRawPositionLimit));
        m.motion_data = data;
        m.mode = static_cast<uint8_t>((id >> 22) & 3);
        m.compact_faults = static_cast<uint8_t>((id >> 16) & 0x3f);
        m.motion_us = now;
        m.valid |= Motion;
        if (m.mode == rs02::kRun && enabling_ == motor && attempts_ &&
            m.compact_faults == 0 && m.faults == 0) {
            enabled_ |= bit(motor);
            joint.enabled_us = now;
            next_enable(now);
        }
        break;
    case rs02::kFault:
        m.faults = le::u32(data.data());
        m.fault_data = data;
        m.fault_us = now;
        m.valid |= FaultReport;
        break;
    case rs02::kRead: {
        const auto param = le::u16(data.data());
        if (((id >> 16) & 0xff) != 0) break;  // The motor rejected the read.
        const auto slow = [&](std::size_t index) {
            joint.slow_us[index] = now;
            m.slow_valid |= kSlowBits[index];
        };
        if (param == rs02::kIq) {
            m.iq_bits = le::u32(data.data() + 4);
            slow(0);
        } else if (param == rs02::kVoltage) {
            m.voltage_bits = le::u32(data.data() + 4);
            slow(1);
        } else if (param == rs02::kVelocity) {
            m.velocity_bits = le::u32(data.data() + 4);
            slow(2);
        } else if (param == rs02::kRotation) {
            m.rotation = le::u16(data.data() + 4);
            slow(3);
        } else if (param == rs02::kMode) {
            m.run_mode = data[4];
            joint.mode_us = now;
            m.valid |= MotorMode;
        } else if (param == rs02::kPosition) {
            const float value = le::f32(data.data() + 4);
            if (std::isfinite(value) && std::abs(value) < 10000) {
                note_position(value);
                m.mech_position_bits = le::u32(data.data() + 4);
                m.mech_position_us = now;
                m.valid |= MechPosition;
            }
        }
        break;
    }
    }
}

uint16_t MotorBus::validity(const Joint &joint, uint32_t now) const
{
    const auto &m = joint.state;
    uint16_t flags = m.valid;
    if (now - m.motion_us >= kFeedbackTimeoutUs) flags &= ~Motion;
    if (now - m.position_us >= kFeedbackTimeoutUs) flags &= ~Position;
    if (now - m.mech_position_us >= kFeedbackTimeoutUs) flags &= ~MechPosition;
    if (now - joint.mode_us >= kDiagTimeoutUs) flags &= ~MotorMode;
    return flags;
}

bool MotorBus::ready(std::size_t index, uint32_t now) const
{
    const auto &joint = joints_[index];
    const auto &m = joint.state;
    const auto flags = validity(joint, now);
    return (flags & (Position | MotorMode)) == (Position | MotorMode) &&
           m.run_mode == rs02::kMitMode && m.faults == 0 && m.compact_faults == 0 &&
           std::abs(joint.joint_q) <= kJointLimits[index] &&
           (bus_health() & bit(m.bus - 1)) != 0;
}

bool MotorBus::command_fresh(uint32_t now) const
{
    return command_fresh_ && now - accepted_us_ < kHostTimeoutUs;
}

bool MotorBus::feedback_complete(uint32_t now) const
{
    return bus_health() == 0x03 &&
           std::all_of(joints_.begin(), joints_.end(), [&](const Joint &joint) {
               // Type 17 readback counts even with torque disabled.
               return (validity(joint, now) & Position) != 0;
           });
}

void MotorBus::disarm()
{
    if (selected_) {
        for (std::size_t i = 0; i < buses_.size(); ++i) {
            if (monitors_[i].started) can_io::abort_tx(buses_[i]);
        }
    }
    stop_pending_ |= selected_;
    selected_ = enabled_ = 0;
    enabling_ = kMotors;
    require_zero_ = true;
    hold_ = false;
}

// Any error while the robot is armed (a motor that faults, goes silent or
// leaves RUN, a bus that goes off, the host falling silent, or the host asking
// for it) freezes the targets: every armed motor keeps receiving its last
// position and gains, without velocity or torque feed-forward, and no stop
// frame is sent. Cutting the torque would drop the robot; a motor that is
// really broken protects itself. The freeze stays until the host sends an
// explicit release (TORQUE OFF) or STOP.
// While the motors are still being enabled one by one the robot does not carry
// its weight yet, so there an error cancels the arming.
void MotorBus::hold()
{
    if (selected_ != enabled_) {
        disarm();
        return;
    }
    for (auto &t : targets_) t.dq = t.tau = 0;
    hold_ = true;
}

bool MotorBus::apply(uint16_t sequence, uint16_t enable, bool stop, bool hold_request,
                     bool release, const std::array<Target, kMotors> &targets, uint32_t now)
{
    if (!command_fresh(now)) require_zero_ = true;
    if (stop) disarm();  // STOP takes effect even if the command's sequence is rejected.
    if (have_command_ && !newer_command(sequence, accepted_sequence_) &&
        (command_fresh(now) || enable || stop)) {
        return false;
    }
    have_command_ = true;
    command_fresh_ = true;
    accepted_us_ = now;
    accepted_sequence_ = sequence;
    if (stop) {
        return true;
    }
    if (hold_) {
        // A plain zero command is also what a restarted host sends before it
        // knows anything, so it does not end the freeze.
        if (!enable && release) {
            disarm();
            require_zero_ = false;
        }
        return true;
    }
    targets_ = targets;
    if (!enable) {
        if (selected_) disarm();
        require_zero_ = false;
        return true;
    }
    if (!kAllowMit || require_zero_) {
        return true;
    }
    if (selected_) {
        if (selected_ != enable) {
            disarm();
        } else if (hold_request) {
            hold();
        }
        return true;
    }
    if (bus_health() != 0x03) {
        require_zero_ = true;
        return true;
    }
    for (std::size_t i = 0; i < joints_.size(); ++i) {
        if ((enable & bit(i)) && (!ready(i, now) || (stop_pending_ & bit(i)))) {
            require_zero_ = true;
            return true;
        }
    }
    selected_ = enable;
    next_enable(now - kEnableSpacingUs);
    return true;
}

void MotorBus::next_enable(uint32_t now)
{
    enabling_ = kMotors;
    const auto pending = selected_ & ~enabled_;
    for (std::size_t i = 0; i < joints_.size(); ++i) {
        if (pending & bit(i)) {
            enabling_ = i;
            break;
        }
    }
    preload_us_ = attempt_us_ = 0;
    attempts_ = 0;
    preloaded_ = false;
    enable_spacing_us_ = now;
}

void MotorBus::service_joint(std::size_t i, uint32_t now)
{
    auto &joint = joints_[i];
    joint.state.valid = validity(joint, now);
    for (std::size_t j = 0; j < joint.slow_us.size(); ++j) {
        if (now - joint.slow_us[j] >= kDiagTimeoutUs) joint.state.slow_valid &= ~kSlowBits[j];
    }
    const auto id = joint.state.id;
    const auto mask = bit(i);
    if (stop_pending_ & mask) {
        if (send(joint, rs02::addressed(rs02::kStop, id), {})) {
            stop_pending_ &= ~mask;
        }
    } else if (enabled_ & mask) {
        auto t = targets_[i];
        if (now - joint.enabled_us < kStartupHoldUs) {
            t = {joint.hold_q, 0, t.kp, t.kd, 0};
        }
        send_target(i, t);
    } else if (i == enabling_ && now - enable_spacing_us_ >= kEnableSpacingUs) {
        const auto &desired = targets_[i];
        const Target hold{preloaded_ ? joint.hold_q : joint.joint_q, 0, desired.kp, desired.kd, 0};
        if (!preloaded_) {
            if (send_target(i, hold)) {
                joint.hold_q = hold.q;
                preloaded_ = true;
                preload_us_ = now;
            }
        } else if (now - preload_us_ >= kRetryUs && (!attempts_ || now - attempt_us_ >= kRetryUs)) {
            if (attempts_ >= kMaxAttempts) {
                disarm();
            } else if (send(joint, rs02::addressed(rs02::kEnable, id), {})) {
                ++attempts_;
                attempt_us_ = now;
                send_target(i, hold);
            }
        }
    } else {
        read(joint, rs02::kPosition);  // Read-only feedback while stopped.
    }
}

void MotorBus::poll(uint32_t now)
{
    for (std::size_t i = 0; i < buses_.size(); ++i) {
        if (!monitors_[i].started) continue;
        auto *bus = buses_[i];
        can_io::service(bus, monitors_[i], now);
        for (unsigned budget = 0; budget < 3 && HAL_FDCAN_GetRxFifoFillLevel(bus, FDCAN_RX_FIFO0);
             ++budget) {
            can_io::Frame frame;
            if (can_io::receive(bus, frame)) {
                receive(static_cast<uint8_t>(i + 1), frame.id, frame.data, now);
            }
        }
    }
    if (!command_fresh(now)) {
        command_fresh_ = false;
        require_zero_ = true;
        if (selected_ && !hold_) hold();
    }
    if (selected_ && !hold_) {
        // ready() also fails for the six motors of a bus that went off.
        for (std::size_t i = 0; i < joints_.size(); ++i) {
            const auto &m = joints_[i].state;
            if ((selected_ & bit(i)) &&
                (!ready(i, now) || ((enabled_ & bit(i)) &&
                    (m.mode != rs02::kRun || (validity(joints_[i], now) & Motion) == 0)))) {
                hold();
                break;
            }
        }
    }
#ifdef MAIN1_CAN_SCAN
    // Read-only sweep of node IDs 0-127 on both buses: no stop, enable or motion frames.
    if (now - last_slot_us_ >= kSlotUs) {
        last_slot_us_ = now;
        for (std::size_t i = 0; i < buses_.size(); ++i) {
            if (monitors_[i].started) {
                can_io::send(buses_[i], rs02::addressed(rs02::kRead, scan_id_),
                             rs02::read_parameter(rs02::kPosition));
            }
        }
        scan_id_ = static_cast<uint8_t>((scan_id_ + 1) % 128);
    }
#else
    if (now - last_slot_us_ >= kSlotUs) {
        last_slot_us_ = now;
        for (const auto &slots : kBusSlots) service_joint(slots[slot_], now);
        slot_ = (slot_ + 1) % kSlotsPerBus;
    }
    if (now - last_diag_us_ >= 10000) {
        last_diag_us_ = now;
        const auto i = diag_slot_ % joints_.size();
        if (!(stop_pending_ & bit(i))) {
            read(joints_[i], kDiagParams[diag_slot_ / joints_.size()]);
        }
        diag_slot_ = (diag_slot_ + 1) % (joints_.size() * std::size(kDiagParams));
    }
#endif
}

#ifdef MAIN1_CAN_SCAN
CanBytes MotorBus::scan_report(std::size_t index) const
{
    CanBytes out{};
    if (index < 4) {
        const auto &seen = scan_[index / 2].seen;
        std::copy_n(seen.begin() + (index % 2) * 8, 8, out.begin());
        return out;
    }
    const auto &scan = scan_[(index - 4) % buses_.size()];
    out = {static_cast<uint8_t>(scan.frames), static_cast<uint8_t>(scan.frames >> 8),
           scan.last_source, scan.last_type};
    return out;
}
#endif

MotorBus::Status MotorBus::status(uint32_t now) const
{
    return {have_command_, command_fresh(now), kAllowMit, require_zero_, hold_,
            have_command_ ? accepted_sequence_ : uint16_t{0}, enabled_, selected_, bus_health()};
}

Feedback MotorBus::feedback(std::size_t slot, uint32_t now) const
{
    const auto &joint = joints_[slot];
    auto copy = joint.state;
    copy.valid = validity(joint, now);
    for (std::size_t j = 0; j < joint.slow_us.size(); ++j) {
        if (now - joint.slow_us[j] >= kDiagTimeoutUs) copy.slow_valid &= ~kSlowBits[j];
    }
    if (copy.valid & MotorMode) copy.slow_valid |= 16;
    return copy;
}

}  // namespace main1
