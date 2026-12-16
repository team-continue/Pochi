# Pochi hardware workflow

## Execution host

- Treat `/home/continue/Pochi` on the Orin host reached with `ssh pochi` as the source of truth for code edits.
- Edit, build, flash, test hardware, and restart services directly on the Orin host.
- Do not synchronize the Mac workspace to the Orin host with `rsync` unless the user explicitly requests it.
- Keep generated and machine-local directories local to each host: `.git/`, `.venv/`, `node_modules/`, `dist/`, `.vinext/`, `.next/`, and the CMake build directories under `pochi_hardware/stm/main1/` (`build/`, `host/build/`).

## STM32 and services

- The robot is driven by the Orin and the main_1 STM32G474 only. There is no Teensy, no USB bridge and no UDP 15000/15001 any more.
- The STM32 hangs on the Orin's 40-pin header: SPI1 (`/dev/spidev0.0`) is the 100 Hz cyclic link, `/dev/ttyTHS1` plus BOOT0/NRST GPIOs are used for flashing.
- `pochi-web-api.service` is the only process that may open the SPI link. Everything else (browser, walking scripts, other PCs) talks to it on port 8765 (`/ws`, `/control`, `/health`).
- Firmware: build in `/home/continue/Pochi/pochi_hardware/stm/main1` with `cmake --build build/bringup-release`, flash with `cmake --build build/bringup-release --target flash`. Stop `pochi-web-api.service` before flashing (it owns the SPI bus, and the ROM bootloader also listens on SPI1) and start it again afterwards.
- The SPI frame layout lives in one header, `pochi_hardware/stm/main1/User/lib/protocol/cyclic_protocol.hpp`, compiled into both the firmware and the host module. After changing it (or anything in `stm/main1/host/`), rebuild both: the firmware as above and the host module with `cmake --build pochi_hardware/stm/main1/host/build`, then flash and restart `pochi-web-api.service`.
- The default firmware build has `MAIN1_ALLOW_MIT=OFF` and cannot enable torque at all. Only build with `-DMAIN1_ALLOW_MIT=ON` when the user asks for a torque-capable firmware.
- Keep torque off while deploying, flashing, reconnecting, or restarting services.
- The remote user services are `pochi-web-api.service` and `pochi-web-ui.service`.
- After deployment, restart those services and verify `http://127.0.0.1:8765/health` on the remote host reports 12 motors and the IMU before enabling torque.
- Bind the Web GUI and torque-control API to `0.0.0.0` so trusted LAN hosts can access ports 3000 and 8765 directly. Do not expose either port to the public Internet.
