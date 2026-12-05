# MK32 → Cube Orange → Jetson → ZR10 handoff

## Required finished behavior

**Current development uses the Jetson keyboard and mouse; that is intentional and supported.** Before an actual competition mission, all mission-time operations must eventually work from the SIYI MK32 without relying on a Jetson keyboard or mouse. This future milestone is *not* complete. Keep MK32 disabled until its telemetry link and mappings are verified.

| MK32 control | Expected RC | Required action | Implemented now? |
| --- | --- | --- | --- |
| Left index-finger dial (believed LD2) | RC13 | Manual pitch | RC parser present, unverified |
| Right index-finger dial (believed RD2) | RC14 | Optical zoom | RC parser present, unverified |
| RD1 | RC12 | Manual yaw | RC parser present, unverified |
| Additional available input | TBD | Select/lock centered detected person | **No** |
| Additional available input | TBD | Start/stop automatic tracking | **No** |
| Additional available input | TBD | Unlock/reset target | **No** |
| Additional available input | TBD | Capture evidence and export JSON | **No** |

**Roll is intentionally never commanded.** Do not interfere with any RC channel assigned to aircraft flight/navigation. Confirm unused switches with the flight-controller team before mapping them.

## Current wiring / remaining dependency

- Jetson Ethernet → ZR10, camera `192.168.144.25`, Jetson `192.168.144.30` (last bench configuration).
- MK32 air unit → Cube Orange, **no Cube→Jetson RC telemetry connection yet**.
- Pinging MK32 default IP addresses over the direct ZR10 cable does not establish a link to the MK32 receiver.
- Before using wheel input, configure and test a supported MAVLink telemetry link from a free Cube port to Jetson (USB for bench or verified UART for aircraft). **Do not assume voltage levels or pin assignments**; confirm official hardware documentation. Do not alter the other team's flight-critical wiring without coordination.

## Commissioning checklist (propellers removed)

1. Confirm which physical dial corresponds to which RC channel in Mission Planner **without changing RC calibration**.
2. Confirm those same channels appear in `RC_CHANNELS` messages on the Jetson.
3. Set `MK32_ENABLED=True` only after verifying live input and a fail-safe plan; use current `suas_settings.py` mappings or update them to observed channel numbers.
4. With the gimbal clear of obstacles, test neutral startup, inverted directions, deadzone, yaw/pitch speed, zoom direction, and stale-telemetry stop.
5. Add dedicated MK32 target-selection, mode, and capture input mappings; simulate them and write tests before a flight.
6. Ensure automatic and manual commands cannot fight: design input priority and require an explicit, predictable return to auto.
7. Test loss of video, loss of person ID, lost RC, sudden reset, and reconnect recovery on the bench.

See `README.txt` for existing `MK32Reader`, channel settings, and available camera controls.
