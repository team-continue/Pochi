# Pochi hardware workflow

## Execution host

- Treat `/home/continue/Pochi` on the Orin host (`continue@192.168.201.172`) as the source of truth for code edits.
- `ssh pochi` works only when the local SSH alias is configured. In the Linux workspace used on 2026-10-14, this alias did not resolve.
- Password authentication to `continue@192.168.201.172` was verified on 2026-10-14; the Linux workspace's RSA and ECDSA keys were rejected.
- Connect interactively with `ssh -o PreferredAuthentications=password -o PubkeyAuthentication=no continue@192.168.201.172`. Reuse credentials already supplied in the active session.
- Edit, build, flash, test hardware, and restart services directly on the Orin host.
- Do not synchronize the Mac workspace to the Orin host with `rsync` unless the user explicitly requests it.
- Keep generated and machine-local directories local to each host: `.git/`, `.venv/`, `node_modules/`, `.pio/`, `dist/`, `.vinext/`, and `.next/`.

## Teensy and services

- The Teensy is attached to the remote host, normally as `/dev/ttyACM0`. Re-detect `/dev/ttyACM*` before flashing if the path is absent.
- Build and upload the normal firmware from `/home/continue/Pochi/pochi_hardware/firmware/teensy41_test` with `/home/continue/.platformio/penv/bin/pio run -t upload`.
- Keep torque off while deploying, flashing, reconnecting, or restarting services.
- The remote user services are `pochi-teensy-bridge.service`, `pochi-web-api.service`, and `pochi-web-ui.service`.
- After deployment, restart those services and verify `http://127.0.0.1:8765/health` on the remote host reports 12 motors and the IMU before enabling torque.
- Bind the Web GUI and torque-control API to `0.0.0.0` so trusted LAN hosts can access ports 3000 and 8765 directly. Do not expose either port to the public Internet.

