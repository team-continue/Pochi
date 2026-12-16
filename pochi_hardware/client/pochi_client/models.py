from __future__ import annotations

import dataclasses


@dataclasses.dataclass(slots=True)
class ClientStats:
    cycles: int = 0
    received_packets: int = 0     # valid state frames
    invalid_packets: int = 0      # CRC/version failures plus failed SPI transfers
    dropped_packets: int = 0      # state sequence gaps
    late_cycles: int = 0
    state_hz: float = 0.0
    rtt_ms: float = 0.0           # command sent -> STM acknowledged
    max_late_ms: float = 0.0
    last_state_monotonic: float = 0.0
    realtime: bool = False
    last_error: str = ""

    @property
    def connected(self) -> bool:
        return self.last_state_monotonic > 0.0
