#!/usr/bin/env bash
# One-time Orin setup for the main_1 STM32 link (UART flashing + cyclic SPI).
# Safe to re-run: every step is skipped when it is already done.
#
#   tools/orin/setup_orin.sh                 # steps 1-4, then reboot by hand
#   tools/orin/setup_orin.sh --check         # after the reboot: verify only
#   tools/orin/setup_orin.sh --cubeprog-deb stm32cubeprogrammer_X.Y.Z_arm64.deb \
#                            --accept-st-sla0048
#
# Steps
#   1. 40-pin header pinmux: compile pochi-main1-hdr40.dts, copy it to /boot and
#      register it with jetson-io (adds a "JetsonIO" entry to extlinux.conf and
#      makes it the default; the stock "primary" entry stays). Needs a reboot.
#   2. Add the user to the dialout (/dev/ttyTHS1) and gpio (spidev, gpiochip)
#      groups. Needs a new login.
#   3. python3-spidev for the diagnostics/legacy scripts (the cyclic link itself
#      is the C++ module in host/ and does not need it).
#   4. STM32CubeProgrammer CLI for tools/flash_orin.sh. The "Linux Arm" .deb
#      must be downloaded from st.com by hand; installing it accepts ST's
#      SLA0048 licence, so it only runs with --accept-st-sla0048.
#   5. Realtime priority limit (LimitRTPRIO=99) for the user services, so the
#      SPI thread of pochi-web-api.service can run as SCHED_FIFO.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DTS=$HERE/pochi-main1-hdr40.dts
DTBO=/boot/pochi-main1-hdr40.dtbo
OVERLAY_NAME="Pochi main1 STM link"
EXTLINUX=/boot/extlinux/extlinux.conf
JETSON_IO=/opt/nvidia/jetson-io/config-by-hardware.py
PINMUX=/sys/kernel/debug/pinctrl/2430000.pinmux
TARGET_USER=${SUDO_USER:-$USER}

cubeprog_deb=""
accept_sla=0
check_only=0
while (($#)); do
    case $1 in
        --cubeprog-deb) cubeprog_deb=${2:?--cubeprog-deb needs a path}; shift 2 ;;
        --accept-st-sla0048) accept_sla=1; shift ;;
        --check) check_only=1; shift ;;
        -h|--help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "setup_orin: unknown option $1" >&2; exit 2 ;;
    esac
done

say()  { echo "setup_orin: $*"; }
warn() { echo "setup_orin: WARNING: $*" >&2; }

pad() {  # print "pull tristate gpio-mode function" of one pin group
    sudo awk -v g="($1)" 'index($0,g){p=1;next} p&&/^[0-9]+ \(/{p=0} p' "$PINMUX/pinconf-groups" |
        awk -F= '/^\t(pull|tristate|gpio-mode|function)=/{gsub(/\t/,""); printf "%s ", $0}'
}

check() {
    local failed=0 group want got
    # group : expected "tristate gpio-mode function"
    while read -r group want; do
        got=$(pad "$group")
        if [[ $got == *"$want"* ]]; then
            say "ok    $group: $got"
        else
            say "WRONG $group: $got(want $want)"; failed=1
        fi
    done <<'EOF'
spi1_sck_pz3 tristate=0 gpio-mode=1 function=spi1
spi1_mosi_pz5 tristate=0 gpio-mode=1 function=spi1
spi1_cs0_pz6 tristate=0 gpio-mode=1 function=spi1
spi1_miso_pz4 tristate=1 gpio-mode=1 function=spi1
soc_gpio32_pq5 tristate=0
soc_gpio41_ph7 tristate=0
uart1_tx_pr2 tristate=0 gpio-mode=1 function=uarta
EOF
    for group in dialout gpio; do
        if id -nG | tr ' ' '\n' | grep -qx "$group"; then
            say "ok    this login is in group $group"
        else
            say "WRONG this login is not in group $group (log in again?)"; failed=1
        fi
    done
    if python3 -c 'import spidev' 2>/dev/null; then say "ok    python3 spidev"
    else say "WRONG python3 spidev missing"; failed=1; fi
    if command -v STM32_Programmer_CLI >/dev/null; then say "ok    STM32_Programmer_CLI"
    else say "WRONG STM32_Programmer_CLI missing"; failed=1; fi
    if systemctl is-active --quiet nvgetty 2>/dev/null ||
       systemctl is-active --quiet serial-getty@ttyTHS1 2>/dev/null; then
        say "WRONG a serial console is running on ttyTHS1 (disable nvgetty)"; failed=1
    else
        say "ok    no serial console on ttyTHS1"
    fi
    return "$failed"
}

if ((check_only)); then
    check && say "all checks passed" || { say "some checks failed"; exit 1; }
    exit 0
fi

[[ -f $DTS ]] || { echo "setup_orin: missing $DTS" >&2; exit 1; }
command -v dtc >/dev/null || { echo "setup_orin: dtc not found (apt install device-tree-compiler)" >&2; exit 1; }
[[ -f $JETSON_IO ]] || { echo "setup_orin: jetson-io not found at $JETSON_IO" >&2; exit 1; }
sudo true  # not `sudo -v`: that asks for a password even with NOPASSWD
reboot_needed=0

# 1. Pinmux overlay
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
dtc -@ -I dts -O dtb -o "$tmp/overlay.dtbo" "$DTS" 2>/dev/null
if sudo cmp -s "$tmp/overlay.dtbo" "$DTBO"; then
    say "overlay already in /boot"
else
    sudo install -m 644 "$tmp/overlay.dtbo" "$DTBO"
    say "installed $DTBO"
    reboot_needed=1
fi
if grep -qE "^\s*OVERLAYS\s.*$(basename "$DTBO")" "$EXTLINUX"; then
    say "overlay already registered in $EXTLINUX"
else
    backup=$EXTLINUX.before-pochi-main1
    [[ -e $backup ]] || sudo cp -p "$EXTLINUX" "$backup"
    sudo python3 "$JETSON_IO" -n 1="$OVERLAY_NAME" | sed 's/^/    /'
    grep -qE "^\s*OVERLAYS\s.*$(basename "$DTBO")" "$EXTLINUX" ||
        { echo "setup_orin: jetson-io did not register the overlay" >&2; exit 1; }
    say "registered overlay (backup: $backup)"
    reboot_needed=1
fi

# 2. Groups
for group in dialout gpio; do
    if id -nG "$TARGET_USER" | tr ' ' '\n' | grep -qx "$group"; then
        say "$TARGET_USER already in group $group"
    else
        sudo usermod -aG "$group" "$TARGET_USER"
        say "added $TARGET_USER to group $group (log in again to use it)"
        reboot_needed=1
    fi
done

# 3. python3-spidev
if python3 -c 'import spidev' 2>/dev/null; then
    say "python3 spidev already installed"
elif sudo DEBIAN_FRONTEND=noninteractive apt-get install -y python3-spidev >/dev/null 2>&1; then
    say "installed python3-spidev"
else
    warn "could not install python3-spidev (offline?). Copy the arm64 .deb over and run: sudo dpkg -i python3-spidev_*.deb"
fi

# 4. STM32CubeProgrammer CLI
if command -v STM32_Programmer_CLI >/dev/null; then
    say "STM32_Programmer_CLI already installed"
elif [[ -z $cubeprog_deb ]]; then
    warn "STM32_Programmer_CLI not installed. Download the 'Linux Arm' package from st.com and re-run with --cubeprog-deb <file> --accept-st-sla0048"
elif ((!accept_sla)); then
    warn "not installing $cubeprog_deb: pass --accept-st-sla0048 to accept ST's SLA0048 licence"
else
    [[ -f $cubeprog_deb ]] || { echo "setup_orin: not found: $cubeprog_deb" >&2; exit 1; }
    # The package's preinst asks for the licence answer on stdin.
    printf 'A\n' | sudo dpkg -i "$cubeprog_deb" >/dev/null
    command -v STM32_Programmer_CLI >/dev/null || { echo "setup_orin: CubeProgrammer install failed" >&2; exit 1; }
    say "installed STM32CubeProgrammer CLI"
fi

# 5. Realtime priority for the SPI thread of pochi-web-api.service. The thread
#    asks for SCHED_FIFO; without this limit the request is refused and the
#    100 Hz exchange competes with everything else on the Orin.
RTPRIO_DROPIN=/etc/systemd/system/user@.service.d/pochi-rtprio.conf
if [[ -f $RTPRIO_DROPIN ]]; then
    say "realtime priority limit already set"
else
    sudo install -d -m 755 "$(dirname "$RTPRIO_DROPIN")"
    printf '[Service]\nLimitRTPRIO=99\n' | sudo tee "$RTPRIO_DROPIN" >/dev/null
    sudo systemctl daemon-reload
    # Also for the user manager that is already running, so no reboot is needed.
    manager=$(systemctl show "user@$(id -u "$TARGET_USER").service" -p MainPID --value 2>/dev/null || true)
    [[ -n $manager && $manager != 0 ]] && sudo prlimit --pid "$manager" --rtprio=99:99
    say "realtime priority limit set (restart pochi-web-api.service to use it)"
fi

if systemctl is-active --quiet nvgetty 2>/dev/null; then
    warn "nvgetty is running on ttyTHS1; UART flashing needs: sudo systemctl disable --now nvgetty"
fi

if ((reboot_needed)); then
    say "done. Reboot (torque off), then run: $0 --check"
else
    say "done. Nothing changed that needs a reboot; run: $0 --check"
fi
