"""Robot state as the rest of the host software sees it.

One ``RobotState`` is one cyclic SPI frame from the main_1 STM32, decoded by
the C++ link (``_main1_link``). Motors are indexed by CAN node ID 0..11, angles
are joint angles in radians after the firmware zero and the host calibration
offsets, and anything the robot did not report is NaN (never zero).
"""
from __future__ import annotations

import dataclasses
import math
import struct

NAN = math.nan
MODE_RESET, MODE_CALIBRATION, MODE_RUN = 0, 1, 2
MODE_NAMES = {MODE_RESET: "RESET", MODE_CALIBRATION: "CALIBRATION", MODE_RUN: "RUN"}

# RobStride Power Board manual V1.5. The uint8 parameters come back as the
# first byte of the 4-byte value, the float ones as little-endian float32.
POWER_PARAMS = {
    0x6001: ("canBaud", "u8"), 0x6002: ("comBaud", "u8"), 0x6004: ("remoteCtrl", "u8"),
    0x6005: ("fanSpeedCtrl", "u8"), 0x6006: ("powerId", "u8"), 0x6007: ("soundEffect", "u8"),
    0x8001: ("overCurrentA", "f32"), 0x8003: ("bleedVoltageV", "f32"),
    0x8004: ("autoReportMs", "f32"),
}
POWER_FAULTS = {
    0: "power IC over-current", 1: "power IC over-temperature", 2: "board over-temperature",
    3: "sampled over-current", 4: "VBUS over-voltage", 5: "VBUS under-voltage",
    6: "VMBUS over-voltage", 7: "VMBUS under-voltage", 8: "24V over-voltage",
    9: "24V under-voltage", 10: "12V over-voltage", 11: "12V under-voltage",
    12: "branch over-current", 13: "INA238 fault", 14: "pre-charge fault",
}
POWER_OUTPUTS = {20: "12V", 21: "softStart", 22: "VMBUS", 23: "24V"}
POWER_FRAME_NAMES = {3: "status", 4: "branches", 5: "version", 6: "autoReport",
                     7: "paramRead", 8: "paramReply"}
CAN_LAST_ERROR = {0: "none", 1: "stuff", 2: "form", 3: "no ACK", 4: "bit1", 5: "bit0", 6: "CRC"}


def _f(value) -> float:
    return NAN if value is None else float(value)


@dataclasses.dataclass(frozen=True, slots=True)
class MotorState:
    motor_id: int
    connected: bool = False          # a fresh encoder position is available
    position_rad: float = NAN
    velocity_rad_s: float = NAN      # only while the motor is driven (Type 2 feedback)
    torque_nm: float = NAN
    temperature_c: float = NAN
    iq_current_a: float = NAN        # slow read, about every 0.6 s
    bus_voltage_v: float = NAN       # slow read
    age_ms: float = math.inf         # age of position_rad inside the STM
    mode: int = 0xff                 # MODE_* from the motor's own feedback
    run_mode: int = 0xff             # 0 = MIT
    fault_code: int = 0              # Type 21 fault word
    compact_faults: int = 0          # fault bits of the Type 2 feedback
    selected: bool = False           # the STM is arming or driving this motor
    enabled: bool = False            # the motor confirmed RUN
    bus: int = 0

    @property
    def fault(self) -> bool:
        return bool(self.fault_code or self.compact_faults)

    @property
    def running(self) -> bool:
        return self.enabled and self.mode == MODE_RUN

    @property
    def enable_pending(self) -> bool:
        return self.selected and not self.enabled


@dataclasses.dataclass(frozen=True, slots=True)
class ImuState:
    connected: bool = False
    quaternion_w: float = NAN
    quaternion_x: float = NAN
    quaternion_y: float = NAN
    quaternion_z: float = NAN
    angular_velocity_x: float = NAN  # rad/s, sensor frame, mean over the last 10 ms
    angular_velocity_y: float = NAN
    angular_velocity_z: float = NAN
    acceleration_x: float = NAN      # m/s^2, sensor frame, mean over the last 10 ms
    acceleration_y: float = NAN
    acceleration_z: float = NAN
    temperature_c: float = NAN
    age_ms: float = math.inf
    sample_counter: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class BusState:
    name: str
    started: bool = False
    bus_off: bool = False
    error_passive: bool = False
    warning: bool = False
    tec: int = 0
    rec: int = 0
    last_error: int = 0
    recoveries: int = 0
    rx_lost: int = 0

    @property
    def healthy(self) -> bool:
        return self.started and not self.bus_off


@dataclasses.dataclass(frozen=True, slots=True)
class PowerFrame:
    type: int
    can_id: int = 0
    data: bytes = bytes(8)
    age_ms: float = math.inf  # inf = never received or expired
    count: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class PowerParam:
    index: int
    raw: bytes = bytes(4)
    age_ms: float = math.inf

    @property
    def name(self) -> str:
        return POWER_PARAMS.get(self.index, (f"0x{self.index:04X}", "u8"))[0]

    @property
    def value(self):
        if not math.isfinite(self.age_ms):
            return None
        kind = POWER_PARAMS.get(self.index, ("", "u8"))[1]
        return struct.unpack("<f", self.raw)[0] if kind == "f32" else self.raw[0]


@dataclasses.dataclass(frozen=True, slots=True)
class PowerState:
    node_id: int = 0
    started: bool = False
    healthy: bool = False
    frames: tuple[PowerFrame, ...] = ()
    params: tuple[PowerParam, ...] = ()
    battery_voltage_v: float = NAN
    motor_voltage_v: float = NAN
    total_current_a: float = NAN
    temperature_c: float = NAN
    fault_bits: int = 0
    branch_current_a: tuple[float, float, float, float] = (NAN, NAN, NAN, NAN)
    version: str = ""

    @property
    def connected(self) -> bool:
        return self.healthy and math.isfinite(self.battery_voltage_v)

    @property
    def faults(self) -> list[str]:
        return [name for bit, name in POWER_FAULTS.items() if self.fault_bits >> bit & 1]

    @property
    def outputs(self) -> dict[str, bool]:
        return {name: bool(self.fault_bits >> bit & 1) for bit, name in POWER_OUTPUTS.items()}


@dataclasses.dataclass(frozen=True, slots=True)
class RobotState:
    sequence: int = 0
    stm_time_us: int = 0
    received_ns: int = 0             # host CLOCK_MONOTONIC when the frame arrived
    accepted_command: int = 0
    have_command: bool = False
    command_fresh: bool = False
    allow_mit: bool = False          # the firmware was built with MAIN1_ALLOW_MIT
    rearm_required: bool = True      # the STM wants a zero command before arming
    hold: bool = False               # the STM froze the targets after an error
    enabled_mask: int = 0
    selected_mask: int = 0
    motors: tuple[MotorState, ...] = ()
    imu: ImuState = ImuState()
    buses: tuple[BusState, ...] = ()
    power: PowerState = PowerState()
    rejected_commands: int = 0
    transport_errors: int = 0
    loop_max_us: int = 0
    raw: bytes = b""

    @property
    def ready(self) -> bool:
        """Both motor buses are up; torque may be requested once feedback is valid."""
        return len(self.buses) >= 2 and all(bus.healthy for bus in self.buses[:2])

    @property
    def torque_active(self) -> bool:
        return self.enabled_mask != 0

    def with_motors(self, motors) -> "RobotState":
        return dataclasses.replace(self, motors=tuple(motors))


def from_wire(wire: dict) -> RobotState:
    """Build a RobotState from the dict returned by ``_main1_link``."""
    motors = tuple(MotorState(
        motor_id=m["motor_id"], connected=m["connected"], position_rad=_f(m["position"]),
        velocity_rad_s=_f(m["velocity"]), torque_nm=_f(m["torque"]),
        temperature_c=_f(m["temperature"]), iq_current_a=_f(m["iq"]),
        bus_voltage_v=_f(m["bus_voltage"]),
        age_ms=math.inf if m["age_ms"] is None else m["age_ms"], mode=m["mode"],
        run_mode=m["run_mode"], fault_code=m["faults"], compact_faults=m["compact_faults"],
        selected=m["selected"], enabled=m["enabled"], bus=m["bus"]) for m in wire["motors"])
    i = wire["imu"]
    q, gyro, accel = i["quaternion"], i["gyro"], i["accel"]
    imu = ImuState(
        connected=bool(i["valid"]) and all(v is not None for v in q),
        quaternion_w=_f(q[0]), quaternion_x=_f(q[1]), quaternion_y=_f(q[2]), quaternion_z=_f(q[3]),
        angular_velocity_x=_f(gyro[0]), angular_velocity_y=_f(gyro[1]), angular_velocity_z=_f(gyro[2]),
        acceleration_x=_f(accel[0]), acceleration_y=_f(accel[1]), acceleration_z=_f(accel[2]),
        temperature_c=_f(i["temperature"]),
        age_ms=((wire["stm_time_us"] - i["timestamp_us"]) & 0xffffffff) / 1000. if i["valid"] else math.inf,
        sample_counter=i["timestamp_us"])
    buses = tuple(BusState(name=b["name"], started=b["started"], bus_off=b["bus_off"],
                           error_passive=b["error_passive"], warning=b["warning"], tec=b["tec"],
                           rec=b["rec"], last_error=b["last_error"], recoveries=b["recoveries"],
                           rx_lost=b["rx_lost"]) for b in wire["buses"])
    p = wire["power"]
    age = lambda value: math.inf if value is None else value
    power = PowerState(
        node_id=p["node_id"], started=p["started"], healthy=p["healthy"],
        frames=tuple(PowerFrame(type=f["type"], can_id=f["id"], data=bytes(f["data"]),
                                age_ms=age(f["age_ms"]), count=f["count"]) for f in p["frames"]),
        params=tuple(PowerParam(index=q["index"], raw=bytes(q["raw"]), age_ms=age(q["age_ms"]))
                     for q in p["params"]),
        battery_voltage_v=_f(p["battery_voltage"]), motor_voltage_v=_f(p["motor_voltage"]),
        total_current_a=_f(p["total_current"]), temperature_c=_f(p["temperature"]),
        fault_bits=p["fault_bits"], branch_current_a=tuple(_f(v) for v in p["branch_current"]),
        version=p["version"])
    c = wire["counters"]
    return RobotState(
        sequence=wire["sequence"], stm_time_us=wire["stm_time_us"],
        received_ns=wire.get("received_ns", 0), accepted_command=wire["accepted_command"],
        have_command=wire["have_command"], command_fresh=wire["command_fresh"],
        allow_mit=wire["allow_mit"], rearm_required=wire["require_zero"],
        hold=wire.get("hold", False),
        enabled_mask=wire["enabled_mask"], selected_mask=wire["selected_mask"],
        motors=motors, imu=imu, buses=buses, power=power,
        rejected_commands=c["rejected"], transport_errors=c["transport_errors"],
        loop_max_us=c["loop_max_us"], raw=bytes(wire.get("raw", b"")))


def _json(value):
    return value if isinstance(value, (int, str, bool)) or math.isfinite(value) else None


def power_snapshot(power: PowerState) -> dict:
    """Browser/API view: the interpretation plus every raw frame."""
    return {
        "connected": power.connected, "nodeId": power.node_id, "canStarted": power.started,
        "canHealthy": power.healthy, "version": power.version or None,
        "batteryVoltageV": _json(power.battery_voltage_v),
        "motorVoltageV": _json(power.motor_voltage_v),
        "totalCurrentA": _json(power.total_current_a),
        "temperatureC": _json(power.temperature_c),
        "branchCurrentA": dict(zip(("AL", "AR", "LL", "LR"), map(_json, power.branch_current_a))),
        "faultBits": power.fault_bits, "faults": power.faults, "outputs": power.outputs,
        "params": [{"index": p.index, "name": p.name, "value": p.value, "rawHex": p.raw.hex(),
                    "ageMs": _json(p.age_ms)} for p in power.params],
        "frames": [{"type": f.type, "name": POWER_FRAME_NAMES.get(f.type, str(f.type)),
                    "canId": f.can_id, "dataHex": f.data.hex(), "ageMs": _json(f.age_ms),
                    "count": f.count} for f in power.frames],
    }


def buses_snapshot(buses) -> list[dict]:
    return [{"name": b.name, "healthy": b.healthy, "started": b.started, "busOff": b.bus_off,
             "errorPassive": b.error_passive, "warning": b.warning, "tec": b.tec, "rec": b.rec,
             "lastError": CAN_LAST_ERROR.get(b.last_error, str(b.last_error)),
             "recoveries": b.recoveries, "rxLost": b.rx_lost} for b in buses]
