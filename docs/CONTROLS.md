# Controls: keyboard now, MK32 later

## Supported today (Jetson + ZR10 connected by Ethernet)

Run `python3 -u suas_zr10.py --dry-run` first. This leaves the SIYI motors untouched while checking the live image, object detection, selection and color workflow. Run without `--dry-run` only after a safe bench check with the gimbal securely mounted, freely movable, and aircraft propellers removed.

| Keyboard / mouse | Current action |
| --- | --- |
| Click detected person | Lock the specific BoT-SORT target ID |
| `T` | Toggle automatic target tracking |
| `R` | Clear selected target |
| `W` / `S` | Manual pitch; switches auto off |
| `A` / `D` | Manual yaw; switches auto off |
| `+` / `-` | Manual zoom in/out; temporary autozoom override |
| `1` then click | Point-sample shirt RGB |
| `2` then click | Point-sample pants RGB |
| `3` then click | Point-sample suitcase RGB
| `4` then click | Point-sample hat RGB (optional) |
| `0` | Reset clicked patches to automatic RGB sampling |
| `P` | Save evidence JPEG and draft JSON report |
| `Space` | Stop camera movement and turn auto off |
| `C` | Center gimbal and turn auto off |
| `Y` | Toggle detections |
| `F`, `[`, `]` | Autofocus / near focus / far focus |
| `Q`, `Esc` | Exit safely |

The automatic color regions are estimates, not precise clothing segmentation; verify results using a representative mannequin, shirt, pants, and suitcase. **Mannequin detection is not guaranteed by the pretrained model** and must be validated with footage.

## When the flight-controller team is ready

Keep the image-processing logic unchanged. Add/verify MK32 events at the input layer and have them invoke the same target, gimbal, and report operations used by the keyboard controls. Do not duplicate the color classifier or tracker.

1. Establish a verified **Cube Orange → Jetson** MAVLink telemetry connection. Existing Jetson → ZR10 Ethernet remains unchanged.
2. Verify actual RC channel numbers in Mission Planner and in the Jetson's `RC_CHANNELS` telemetry, without changing flight-critical assignments. Expected **RC12 = RD1 yaw**, **RC13 = left index-finger pitch**, **RC14 = right index-finger zoom**. These are provisional, not confirmed.
3. In `suas_settings.py`, adjust `MK32_*` channel, direction, deadzone and speed variables, and only then set `MK32_ENABLED = True`. The current `MK32Reader` handles *only* manual yaw, pitch, and zoom inputs; it cannot yet select targets, toggle tracking, or save reports.
4. Add MK32 switches/buttons for **select center person**, **unlock**, **auto/manual**, and **save JSON/evidence**. Channel numbers for these actions remain **TBD**, and must be coordinated with the flight team before coding; do not assume they are available.
5. Implement these additional actions alongside the existing keyboard handlers in `main()` (search for `cv2.waitKeyEx` and `mouse_callback`). If the control logic grows, extract shared functions such as `select_target`, `reset_target`, and `save_evidence` so keyboard/MK32 input share identical paths.
6. Test neutral startup, lost telemetry, manual/auto ownership, sudden input changes, and stale-input stops with props off. Roll must remain untouched.

## Relevant files / functions

- `suas_settings.py`: every expected MK32 channel and adjustable movement threshold.
- `suas_zr10.py` → `MK32Reader`: parses future Cube MAVLink `RC_CHANNELS` input; no data until Cube connectivity exists.
- `suas_zr10.py` → `normalize_pwm`: deadzone, center point and input normalization.
- `suas_zr10.py` → `ZR10.move`, `ZR10.set_zoom`: the same motor API for keyboard, automatic tracking and later MK32 inputs.
- `suas_zr10.py` → `TargetLock`: clicked target identity and qualification, future select-from-center.
- `suas_zr10.py` → `make_report`, `save_report`: same JSON paths usable from a future MK32 button.

There is no need to connect the Cube or enable MK32 mode to continue current camera development.

Color model setup and limitations: see [GARMENT_COLORS.md](GARMENT_COLORS.md).
