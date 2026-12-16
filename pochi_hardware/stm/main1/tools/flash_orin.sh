#!/usr/bin/env bash
# Flash main1 from the Orin through the STM32 UART ROM bootloader.
#
#   tools/flash_orin.sh build/bringup-release/main1.bin
#
# Orin 40-pin header wiring on main_1:
#   pin 29 -> R4 1k -> PB8/BOOT0 (R8 100k pull-down)
#   pin 12 -> R6 1k -> Q1 gate (R7 100k pull-down), Q1 drain pulls NRST low
#   pin  8 -> PA3 USART2_RX, pin 10 <- PA2 USART2_TX
#
# libgpiod v1 leaves a line undefined once gpioset exits, so BOOT0 is held by
# a background gpioset for the whole session, and both lines are written low
# before they are released (the board pull-downs are only a fallback).
#
# The Orin pads for pins 12 and 29 must have output enabled (tristate off) in
# the pinmux; otherwise gpioset "succeeds" but the pins never move.
#
# Keep motor torque off while flashing: the STM resets twice and stops
# answering the Orin until the new firmware boots.
set -euo pipefail

BIN=${1:-}
PORT=${STM32_UART_PORT:-/dev/ttyTHS1}
BAUD=${STM32_UART_BAUD:-115200}
CHIP=${STM32_GPIO_CHIP:-gpiochip0}
BOOT0_LINE=${STM32_BOOT0_LINE:-105}  # PQ.05, 40-pin header pin 29
NRST_LINE=${STM32_NRST_LINE:-50}     # PH.07, 40-pin header pin 12 (high = reset)
CLI=${STM32_PROGRAMMER_CLI:-STM32_Programmer_CLI}

die() { echo "flash_orin: $*" >&2; exit 1; }

[[ -n $BIN ]] || die "usage: $0 <firmware.bin>"
[[ -f $BIN ]] || die "firmware not found: $BIN"
[[ -r $PORT && -w $PORT ]] || die "cannot open $PORT (dialout group?)"
command -v gpioset >/dev/null || die "gpioset not found (apt install gpiod)"
command -v "$CLI" >/dev/null || die "$CLI not found (install STM32CubeProgrammer)"

boot0_pid=""

pulse_reset() {
    # Hold NRST low for 20 ms. Write 0 afterwards: a released Tegra line can
    # keep its last output value and would otherwise hold the MCU in reset.
    gpioset --mode=time --usec=20000 "$CHIP" "$NRST_LINE=1"
    gpioset "$CHIP" "$NRST_LINE=0"
    sleep 0.1
}

release_boot0() {
    if [[ -n $boot0_pid ]]; then
        kill "$boot0_pid" 2>/dev/null || true
        wait "$boot0_pid" 2>/dev/null || true
        boot0_pid=""
    fi
    gpioset "$CHIP" "$BOOT0_LINE=0"
}

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    release_boot0
    echo "flash_orin: booting application (BOOT0 low, reset)"
    pulse_reset || echo "flash_orin: reset pulse failed" >&2
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "flash_orin: entering ROM bootloader (BOOT0 high, reset)"
gpioset --mode=signal "$CHIP" "$BOOT0_LINE=1" &
boot0_pid=$!
sleep 0.05
kill -0 "$boot0_pid" 2>/dev/null || die "could not drive BOOT0 ($CHIP line $BOOT0_LINE)"
pulse_reset

echo "flash_orin: writing $BIN over $PORT at $BAUD baud"
"$CLI" -c port="$PORT" br="$BAUD" -w "$BIN" 0x08000000 -v
