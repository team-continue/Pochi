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

constexpr uint16_t kDiagParams[]{rs02::kMode, rs02::kIq, rs02::kVelocity,
                                 rs02::kVoltage, rs02::kRotation, rs02::kPosition};
constexpr std::size_t kBackgroundQueries = std::size(kDiagParams) - 1;
constexpr std::size_t kSlotsPerBus = kMotors / 2;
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
        if (started) {
            started_ |= bit(i);
        }
    }
}

uint16_t MotorBus::bus_health() const
{
    uint16_t mask = started_;
    for (std::size_t i = 0; i < buses_.size(); ++i) {
        if (!can_io::healthy(buses_[i])) {
            mask &= ~bit(i);
        }
    }
    return mask;
}

bool MotorBus::send(const Joint &joint, uint32_t id, const CanBytes &payload)
{
    const std::size_t index = joint.state.bus - 1;
    return (started_ & bit(index)) && can_io::send(buses_[index], id, payload);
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
        if (!(m.valid & FaultReport) || data != m.fault_data) joint.fault_dirty = true;
        m.faults = le::u32(data.data());
        m.fault_data = data;
        m.fault_us = now;
        m.valid |= FaultReport;
        break;
    case rs02::kRead: {
        const auto param = le::u16(data.data());
        const bool error = ((id >> 16) & 0xff) != 0;
        for (std::size_t j = 0; j < std::size(kDiagParams); ++j) {
            if (kDiagParams[j] == param) {
                joint.parameters[j] = {data, now, true, error};
                break;
            }
        }
        if (error) break;
        if (param == rs02::kMode) {
            m.run_mode = data[4];
            joint.mode_us = now;
            m.valid |= MotorMode;
        } else if (param == rs02::kPosition) {
            const float value = le::f32(data.data() + 4);
            if (std::isfinite(value) && std::abs(value) < 10000) {
                note_position(value);
                m.mech_position_bits = le::u32(data.data() + 4);
                joint.mech_position_us = now;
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
    if (now - joint.mech_position_us >= kFeedbackTimeoutUs) flags &= ~MechPosition;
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
            if (started_ & bit(i)) {
                HAL_FDCAN_AbortTxRequest(buses_[i], FDCAN_TX_BUFFER0 | FDCAN_TX_BUFFER1 |
                                                   FDCAN_TX_BUFFER2);
            }
        }
    }
    stop_pending_ |= selected_;
    selected_ = enabled_ = 0;
    enabling_ = kMotors;
    require_zero_ = true;
}

bool MotorBus::apply(uint16_t sequence, uint16_t enable, bool stop,
                     const std::array<Target, kMotors> &targets, uint32_t now)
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
    targets_ = targets;
    accepted_sequence_ = sequence;
    if (stop) {
        return true;
    }
    if (!enable) {
        if (selected_) disarm();
        require_zero_ = false;
        return true;
    }
    if (!kAllowMit || require_zero_) {
        return true;
    }
    if (selected_) {
        if (selected_ != enable) disarm();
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
    for (auto &param : joint.parameters) {
        if (now - param.timestamp >= kDiagTimeoutUs) param.seen = false;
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
        if (!(started_ & bit(i))) continue;
        auto *bus = buses_[i];
#ifdef MAIN1_CAN_SCAN
        // Reading PSR clears LEC, so keep the last real error code.
        if (const auto lec = bus->Instance->PSR & FDCAN_PSR_LEC; lec != 0 && lec != 7) {
            scan_[i].last_error = static_cast<uint8_t>(lec);
        }
#endif
        if (can_io::take_rx_lost(bus)) ++rx_lost_;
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
        if (selected_) disarm();
    }
    if (selected_ && bus_health() != 0x03) disarm();
    if (selected_) {
        for (std::size_t i = 0; i < joints_.size(); ++i) {
            const auto &m = joints_[i].state;
            if ((selected_ & bit(i)) &&
                (!ready(i, now) || ((enabled_ & bit(i)) &&
                    (m.mode != rs02::kRun || (validity(joints_[i], now) & Motion) == 0)))) {
                disarm();
                break;
            }
        }
    }
#ifdef MAIN1_CAN_SCAN
    // Read-only sweep of node IDs 0-127 on both buses: no stop, enable or motion frames.
    if (now - last_slot_us_ >= kSlotUs) {
        last_slot_us_ = now;
        for (std::size_t i = 0; i < buses_.size(); ++i) {
            if (started_ & bit(i)) {
                can_io::send(buses_[i], rs02::addressed(rs02::kRead, scan_id_),
                             rs02::read_parameter(rs02::kPosition));
            }
        }
        scan_id_ = static_cast<uint8_t>((scan_id_ + 1) % 128);
    }
#else
    if (now - last_slot_us_ >= kSlotUs) {
        last_slot_us_ = now;
        service_joint(slot_, now);
        service_joint(slot_ + kSlotsPerBus, now);
        slot_ = (slot_ + 1) % kSlotsPerBus;
    }
    if (now - last_diag_us_ >= 10000) {
        last_diag_us_ = now;
        const auto i = diag_slot_ % joints_.size();
        if (!(stop_pending_ & bit(i))) {
            read(joints_[i], kDiagParams[diag_slot_ / joints_.size()]);
        }
        diag_slot_ = (diag_slot_ + 1) % (joints_.size() * kBackgroundQueries);
    }
#endif
}

MotorBus::Diagnostic MotorBus::take_diagnostic(uint32_t now, bool faults_only)
{
    using Kind = Diagnostic::Kind;
    for (std::size_t n = 0; n < joints_.size(); ++n) {
        const auto i = (fault_slot_ + n) % joints_.size();
        auto &joint = joints_[i];
        if (!joint.fault_dirty) continue;
        joint.fault_dirty = false;
        fault_slot_ = (i + 1) % joints_.size();
        return {Kind::Fault, static_cast<uint8_t>(i), joint.state.fault_us, joint.state.fault_data};
    }
    if (faults_only) return {};
    constexpr auto kinds = std::size(kDiagParams) + 1;
    constexpr auto slots = kMotors * kinds;
    for (std::size_t n = 0; n < slots; ++n) {
        const auto i = detail_slot_ / kinds;
        const auto kind = detail_slot_ % kinds;
        detail_slot_ = (detail_slot_ + 1) % slots;
        const auto &joint = joints_[i];
        if (kind == 0) {
            if (!(joint.state.valid & FaultReport)) continue;
            return {Kind::Fault, static_cast<uint8_t>(i), joint.state.fault_us,
                    joint.state.fault_data};
        } else {
            const auto &parameter = joint.parameters[kind - 1];
            if (!parameter.seen || now - parameter.timestamp >= kDiagTimeoutUs) continue;
            return {parameter.error ? Kind::ParameterError : Kind::Parameter,
                    static_cast<uint8_t>(i), parameter.timestamp, parameter.data};
        }
    }
    return {};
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
    const auto i = (index - 4) % buses_.size();
    const auto &scan = scan_[i];
    const auto ecr = buses_[i]->Instance->ECR;
    const auto psr = buses_[i]->Instance->PSR;
    out = {static_cast<uint8_t>(ecr), static_cast<uint8_t>((ecr >> 8) & 0x7f), scan.last_error,
           static_cast<uint8_t>(((psr >> 5) & 7) | ((started_ & bit(i)) ? 8 : 0)),
           static_cast<uint8_t>(scan.frames), static_cast<uint8_t>(scan.frames >> 8),
           scan.last_source, scan.last_type};
    return out;
}
#endif

MotorBus::Status MotorBus::status(uint32_t now) const
{
    return {have_command_, command_fresh(now), kAllowMit, require_zero_,
            have_command_ ? accepted_sequence_ : uint16_t{0}, enabled_, bus_health()};
}

MotorBus::JointFeedback MotorBus::feedback(std::size_t slot, uint32_t now) const
{
    const auto &joint = joints_[slot];
    return {joint.state, validity(joint, now), joint.mech_position_us};
}

}  // namespace main1
