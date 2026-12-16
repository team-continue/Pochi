// Python module pochi_client._main1_link: the only place Python touches the STM link.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "spi_link.hpp"

namespace py = pybind11;
using namespace main1;
using namespace main1::host;

namespace {

py::object number(float value)
{
    return std::isfinite(value) ? py::object(py::float_(value)) : py::object(py::none());
}

template <std::size_t N>
py::list numbers(const std::array<float, N> &values)
{
    py::list out;
    for (const auto value : values) out.append(number(value));
    return out;
}

py::dict to_dict(const State &state)
{
    py::dict out;
    out["sequence"] = state.sequence;
    out["accepted_command"] = state.accepted_command;
    out["stm_time_us"] = state.stm_time_us;
    out["enabled_mask"] = state.enabled;
    out["selected_mask"] = state.selected;
    out["have_command"] = (state.flags & cycle::kHaveCommand) != 0;
    out["command_fresh"] = (state.flags & cycle::kCommandFresh) != 0;
    out["allow_mit"] = (state.flags & cycle::kAllowMit) != 0;
    out["require_zero"] = (state.flags & cycle::kRequireZero) != 0;
    out["hold"] = (state.flags & cycle::kHold) != 0;
    out["scan_build"] = (state.flags & cycle::kScanBuild) != 0;

    py::list motors;
    for (std::size_t i = 0; i < state.motors.size(); ++i) {
        const auto &m = state.motors[i];
        py::dict row;
        row["motor_id"] = i;
        row["bus"] = layout::motor_bus(i);
        row["connected"] = m.connected;
        row["position"] = number(m.position);
        row["raw_position"] = number(m.raw_position);
        row["velocity"] = number(m.velocity);
        row["torque"] = number(m.torque);
        row["temperature"] = number(m.temperature);
        row["iq"] = number(m.iq);
        row["bus_voltage"] = number(m.bus_voltage);
        row["slow_velocity"] = number(m.slow_velocity);
        row["rotation"] = m.rotation;
        row["age_ms"] = number(m.age_ms);
        row["motion_age_ms"] = number(m.motion_age_ms);
        row["mode"] = m.mode;
        row["run_mode"] = m.run_mode;
        row["compact_faults"] = m.compact_faults;
        row["faults"] = m.faults;
        row["warnings"] = m.warnings;
        row["valid"] = m.valid;
        row["selected"] = m.selected;
        row["enabled"] = m.enabled;
        motors.append(row);
    }
    out["motors"] = motors;

    py::dict imu;
    imu["valid"] = state.imu.valid;
    imu["timestamp_us"] = state.imu.timestamp_us;
    imu["quaternion"] = numbers(state.imu.quaternion);
    imu["gyro"] = numbers(state.imu.gyro);
    imu["accel"] = numbers(state.imu.accel);
    imu["temperature"] = number(state.imu.temperature);
    imu["samples"] = state.imu.samples;
    out["imu"] = imu;

    static const char *const bus_names[]{"can1", "can2", "can3"};
    py::list buses;
    for (std::size_t i = 0; i < state.buses.size(); ++i) {
        const auto &bus = state.buses[i];
        py::dict row;
        row["name"] = bus_names[i];
        row["tec"] = bus.tec;
        row["rec"] = bus.rec;
        row["last_error"] = bus.last_error;
        row["started"] = (bus.flags & cycle::kBusStarted) != 0;
        row["bus_off"] = (bus.flags & cycle::kBusOff) != 0;
        row["error_passive"] = (bus.flags & cycle::kBusErrorPassive) != 0;
        row["warning"] = (bus.flags & cycle::kBusWarning) != 0;
        row["recoveries"] = bus.recoveries;
        row["rx_lost"] = bus.rx_lost;
        buses.append(row);
    }
    out["buses"] = buses;

    const auto &p = state.power;
    py::dict power;
    power["node_id"] = p.node_id;
    power["started"] = p.started;
    power["healthy"] = p.healthy;
    py::list frames;
    for (std::size_t i = 0; i < p.frames.size(); ++i) {
        const auto &f = p.frames[i];
        py::dict row;
        row["type"] = power::kKinds[i];
        row["id"] = f.id;
        row["data"] = py::bytes(reinterpret_cast<const char *>(f.data.data()), f.data.size());
        row["age_ms"] = number(f.age_ms);
        row["count"] = f.count;
        frames.append(row);
    }
    power["frames"] = frames;
    py::list params;
    for (const auto &param : p.params) {
        py::dict row;
        row["index"] = param.index;
        row["age_ms"] = number(param.age_ms);
        row["raw"] = py::bytes(reinterpret_cast<const char *>(param.raw.data()), param.raw.size());
        params.append(row);
    }
    power["params"] = params;
    power["battery_voltage"] = number(p.battery_voltage);
    power["motor_voltage"] = number(p.motor_voltage);
    power["total_current"] = number(p.total_current);
    power["temperature"] = number(p.temperature);
    power["fault_bits"] = p.fault_bits;
    power["branch_current"] = numbers(p.branch_current);
    power["version"] = p.version;
    out["power"] = power;

    py::dict counters;
    counters["rejected"] = state.counters.rejected;
    counters["transport_errors"] = state.counters.transport_errors;
    counters["loop_max_us"] = state.counters.loop_max_us;
    out["counters"] = counters;
    return out;
}

cycle::Frame to_frame(const py::bytes &data)
{
    const std::string view = data;
    if (view.size() != cycle::kFrameBytes) throw py::value_error("expected one cyclic frame");
    cycle::Frame frame{};
    std::memcpy(frame.data(), view.data(), frame.size());
    return frame;
}

py::bytes to_bytes(const cycle::Frame &frame)
{
    return py::bytes(reinterpret_cast<const char *>(frame.data()), frame.size());
}

Offsets to_offsets(const std::vector<float> &values)
{
    if (values.size() != cycle::kMotors) throw py::value_error("expected 12 offsets");
    Offsets offsets{};
    std::copy(values.begin(), values.end(), offsets.begin());
    return offsets;
}

SpiLink::Targets to_targets(const std::vector<std::array<float, 5>> &rows)
{
    if (rows.size() != cycle::kMotors) throw py::value_error("expected 12 targets");
    SpiLink::Targets targets{};
    for (std::size_t i = 0; i < rows.size(); ++i) {
        for (const auto value : rows[i]) {
            if (!std::isfinite(value)) throw py::value_error("targets must be finite");
        }
        targets[i] = {rows[i][0], rows[i][1], rows[i][2], rows[i][3], rows[i][4]};
    }
    return targets;
}

}  // namespace

PYBIND11_MODULE(_main1_link, m)
{
    m.doc() = "Cyclic SPI link to the main_1 STM32 (frame v5)";
    m.attr("FRAME_BYTES") = cycle::kFrameBytes;
    m.attr("VERSION") = cycle::kVersion;
    m.attr("MOTORS") = cycle::kMotors;
    m.attr("ZERO_RAD") = py::tuple(py::cast(layout::kZero));
    m.attr("JOINT_LIMITS_RAD") = py::tuple(py::cast(layout::kJointLimits));
    m.attr("POWER_PARAMS") = py::tuple(py::cast(power::kParams));

    m.def("decode_state", [](const py::bytes &frame, const std::vector<float> &offsets) -> py::object {
        State state{};
        if (!decode_state(to_frame(frame), to_offsets(offsets), state)) return py::none();
        return to_dict(state);
    }, py::arg("frame"), py::arg("offsets") = std::vector<float>(cycle::kMotors, 0.0f),
       "Decode one raw state frame; None if it is not a valid v5 state frame.");

    m.def("encode_command", [](uint16_t sequence, const std::vector<std::array<float, 5>> &targets,
                               uint16_t enable, bool stop) {
        cycle::Command command{};
        command.sequence = sequence;
        command.enable = enable & cycle::kAll;
        command.stop = stop;
        command.targets = to_targets(targets);
        cycle::Frame frame{};
        cycle::encode_command(frame, command, layout::kJointLimits);
        return to_bytes(frame);
    }, py::arg("sequence"), py::arg("targets"), py::arg("enable") = 0, py::arg("stop") = false);

    py::class_<SpiLink>(m, "SpiLink")
        .def(py::init([](const std::string &device, uint32_t speed_hz, double period_s,
                         int rt_priority, std::size_t frame_log) {
            Config config{};
            config.period_ns = static_cast<int64_t>(period_s * 1e9);
            config.min_idle_ns = config.period_ns / 2;
            config.rt_priority = rt_priority;
            config.frame_log = frame_log;
            return std::make_unique<SpiLink>(open_spidev(device, speed_hz), config);
        }), py::arg("device") = "/dev/spidev0.0", py::arg("speed_hz") = 4'000'000,
            py::arg("period_s") = 0.01, py::arg("rt_priority") = 0, py::arg("frame_log") = 1024)
        .def("start", &SpiLink::start)
        .def("stop", [](SpiLink &link) {
            py::gil_scoped_release release;
            link.stop();
        })
        .def("set_command", [](SpiLink &link, const std::vector<std::array<float, 5>> &targets,
                               uint16_t enable) {
            return link.set_command(to_targets(targets), enable);
        }, py::arg("targets"), py::arg("enable"),
           "targets: 12 x (q, dq, kp, kd, tau) in CAN-ID order. Returns the command revision.")
        .def("set_stop", &SpiLink::set_stop)
        .def("request_hold", &SpiLink::request_hold)
        .def("release", &SpiLink::release)
        .def("set_deadline", &SpiLink::set_deadline)
        .def_property_readonly("timeout_latched", &SpiLink::timeout_latched)
        .def("reset_timeout", &SpiLink::reset_timeout)
        .def("set_offsets", [](SpiLink &link, const std::vector<float> &offsets) {
            if (!link.set_offsets(to_offsets(offsets))) {
                throw py::value_error("turn torque off before changing joint offsets");
            }
        })
        .def_property_readonly("offsets", [](const SpiLink &link) { return py::tuple(py::cast(link.offsets())); })
        .def("set_leds", &SpiLink::set_leds)
        .def_property_readonly("requested_enable", &SpiLink::requested_enable)
        .def("latest", [](const SpiLink &link) -> py::object {
            State state{};
            int64_t received_ns = 0;
            cycle::Frame raw{};
            if (!link.latest(state, received_ns, &raw)) return py::none();
            auto out = to_dict(state);
            out["received_ns"] = received_ns;
            out["raw"] = to_bytes(raw);
            return out;
        }, "Newest valid state as a dict, or None before the first one.")
        .def("stats", [](const SpiLink &link) {
            const auto s = link.stats();
            py::dict out;
            out["cycles"] = s.cycles;
            out["valid_states"] = s.valid_states;
            out["invalid_states"] = s.invalid_states;
            out["transfer_errors"] = s.transfer_errors;
            out["late_cycles"] = s.late_cycles;
            out["dropped_states"] = s.dropped_states;
            out["dropped_frames"] = s.dropped_frames;
            out["state_hz"] = s.state_hz;
            out["rtt_ms"] = s.rtt_ms;
            out["max_late_ms"] = s.max_late_ms;
            out["last_state_ns"] = s.last_state_ns;
            out["realtime"] = s.realtime;
            out["last_error"] = s.last_error;
            return out;
        })
        .def("take_echoes", [](SpiLink &link) {
            py::list out;
            for (const auto &echo : link.take_echoes()) {
                out.append(py::make_tuple(echo.revision, echo.sent_ns, echo.echo_ns));
            }
            return out;
        }, "[(revision, sent_ns, echo_ns)] for commands the STM has accepted since the last call.")
        .def("take_frames", [](SpiLink &link) {
            py::list out;
            for (const auto &record : link.take_frames()) {
                out.append(py::make_tuple(record.wall_ns, record.received_ns, to_bytes(record.frame)));
            }
            return out;
        }, "[(wall_ns, received_ns, raw frame)] received since the last call.");
}
