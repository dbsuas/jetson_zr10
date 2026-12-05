# SUAS 2027 — Jetson Orin + SIYI ZR10

Camera and reconnaissance software for the team’s SUAS 2027 aircraft. The goal is to find a **mannequin** (a `person` detection is acceptable), keep the selected target in view, estimate its shirt and pants colors and the nearby suitcase color (plus an optional hat), and save supporting imagery and a draft JSON report.

> **Keyboard/mouse development build — not flight-ready.** Keyboard and mouse are intentionally the supported controls right now. Reliable mannequin detection, color accuracy, and automatic movement still need real-camera validation. MK32-only operation is a future integration requirement. Do not use this code for aircraft flight control, obstacle avoidance, or unsupervised flight.

## Bench calibration update (December 2026)

- A known black shirt measured median RGB (32, 41, 62); the old blue-cast gray rule incorrectly called it gray. A configurable dark-cast black gate now handles that measured RGB and retains blue for the observed jeans RGB (37, 63, 97). These are regression tests on representative RGB triples, not validation of whole photographs. Dark navy and black can still be ambiguous.
- Garment sampling is now requested every 3 seconds instead of 0.8 seconds to reduce the extra inference workload. This has not been demonstrated to eliminate OC3 throttling. Monitor the hardware; stop if warnings recur. No changes to power mode, clocks, CUDA, or network settings.
- Misleading approximate clothing rectangles are hidden by default. The still-image inspector continues to save the actual garment masks. A live mask overlay remains future work.
- Keep this as a development baseline. Rescue-suit garment masks were incomplete and mixed-color garments may still report unknown. Test a mannequin wearing actual shirt and pants before flight readiness.

## Current status

| Capability | Status |
| --- | --- |
| ZR10 RTSP video + SIYI UDP camera commands | Implemented; requires live-device verification |
| YOLO person/mannequin + suitcase detection | Implemented; **must pass actual mannequin validation** |
| BoT-SORT track IDs and selected-ID lock | Implemented; requires real occlusion/crossing tests |
| Automatic **yaw, pitch, zoom** | Implemented; responsiveness needs bench tuning |
| Per-pixel RGB shirt/pants/suitcase estimates | **SegFormer enabled** for upper-clothes/pants/hat; YOLO suitcase mask; no guessed garment colors if missing |
| Optional hat color | `unknown` unless a trained garment mask or clicked sample exists |
| Evidence JPEG + **draft** JSON report | Implemented; final competition schema not established |
| MK32 RC12 yaw / RC13 pitch / RC14 zoom | Mapping in code, **disabled until Cube→Jetson MAVLink exists** |
| Keyboard/mouse target select, mode switch, evidence capture | Implemented for bench development |
| MK32-only target select, mode switch, evidence capture | Future work; **not implemented yet** |
| Geolocation, mapping, landing-zone selection | Not implemented here |
| Roll actuation | **Intentionally absent** |

## Repository layout

```text
suas_zr10.py           Main application: video, YOLO/BoT-SORT, gimbal, color, draft JSON
suas_settings.py       All editable tuning, IP, camera, model and MK32 settings
garment_parser.py      SegFormer / custom garment segmentation adapter (exact pixel masks)
inspect_garments.py    Inspect shirt/pants/hat mask overlays and raw RGB on a still photo
train_garments.py      Train optional garment instance segmentation with labeled polygons
docs/GARMENT_COLORS.md Garment-model setup and RGB accuracy limitations
validate_mannequin.py  Detection-rate check on recorded mannequin footage
train_mannequin.py     Optional custom model training helper (needs labeled data)
test_suas.py           Hardware-free unit tests
README.md              GitHub landing page / quick start
README.txt             Detailed explanation of settings, functions and controls
requirements.txt       Dependency inventory (JetPack warning below)
docs/MK32_HANDOFF.md   Future controller behavior and remaining integration tasks
docs/CONTROLS.md       Keyboard controls now and straightforward MK32 transition later
.gitignore             Prevents committing generated footage, weights and outputs
```

## Quick start on the Jetson

1. Confirm the camera is powered, Ethernet is connected, and its actual IP is in `suas_settings.py` (`CAMERA_IP` currently `192.168.144.25`). The Jetson Ethernet interface was previously configured as `192.168.144.30/24`; verify it on the **current** computer rather than assuming it.
2. **Keep the JetPack-compatible NVIDIA CUDA/PyTorch installation and OpenCV with GStreamer.** Do **not** blindly run `pip install -r requirements.txt`: generic PyPI builds can replace working Jetson packages. Review [requirements.txt](requirements.txt) and install only missing packages compatible with your JetPack release.
3. **Enable SegFormer dependencies safely in your EXISTING Jetson Python environment.**
   The project now has `GARMENT_MODEL_FILE = 'hf:mattmdjaga/segformer_b2_clothes'`
   in `suas_settings.py` by default. Verify your JetPack-compatible PyTorch first:

   ```bash
   python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   python3 -c "import transformers; print(transformers.__version__)"
   ```

   If Transformers is missing, see [the SegFormer setup notes](docs/GARMENT_COLORS.md).
   The first run downloads the public model weights (internet required), then
   caches them for later offline use. **Do not replace NVIDIA PyTorch or OpenCV.**
   If the model cannot load, the app reports an error rather than pretending the
   approximate rectangular sampling is an accurate garment detector.

4. From this folder, check the offline software logic:

   ```bash
   python3 -m unittest -v test_suas.py
   ```

5. Test video, model and tracking **without sending gimbal commands**:

   ```bash
   python3 -u suas_zr10.py --dry-run
   ```

6. With the **aircraft propellers removed**, camera securely mounted, and the ZR10 able to rotate freely, test live gimbal commands:

   ```bash
   python3 -u suas_zr10.py
   ```

7. Before claiming mannequin readiness, record a clip of the actual or representative mannequin at realistic distances, orientations and lighting:

   ```bash
   python3 validate_mannequin.py --video mannequin_test.mp4 --device 0
   ```

   This script tests sampled-frame detection frequency, **not** correct identity by itself. Review annotated frames. A standard pretrained model is **not guaranteed** to detect a mannequin.

For offline CPU testing with a recorded file:

```bash
python3 -u suas_zr10.py --source test_video.mp4 --device cpu --dry-run
```

## Verify the clothing model on ONE photo first

Capture a close, clearly visible full-body photo of a person or mannequin, then run:

```bash
python3 inspect_garments.py --image mannequin_photo.jpg --device 0
```

The `garment_check/` folder will contain `shirt_mask.png`, `pants_mask.png`,
`hat_mask.png` (if detected), `garment_overlay.jpg`, and measured RGB data.
If the mask is wrong, changing RGB thresholds will not fix it. Use `--box X1 Y1 X2 Y2`
for a photo containing multiple people or lots of background.

**This does not validate detection of the mannequin by YOLO.** The separate
`validate_mannequin.py` check is still required.

## Controls today: keyboard and mouse

**Use the keyboard/mouse version now.** You do not need to wire the Cube or turn on the MK32 to develop or bench-test this program. Keep `MK32_ENABLED = False` in `suas_settings.py`.

| Input | Action |
| --- | --- |
| Left-click a detected person | Select/lock its tracking ID |
| `T` | Toggle automatic pitch/yaw tracking and zoom |
| `R` | Release the current target |
| `W` / `S` | Manual pitch up/down (disables auto) |
| `A` / `D` | Manual yaw left/right (disables auto) |
| `+` / `-` | Manual zoom in/out (temporarily overrides autozoom) |
| `1`, `2`, `3`, `4`, then click | Manually sample shirt, pants, suitcase, optional hat colors |
| `0` | Return to automatic color sampling |
| `P` | Save the draft JSON report and evidence frame |
| `Space` | Stop movement and disable automatic mode |
| `C` | Center gimbal and disable automatic mode |
| `Y` | Toggle YOLO detections |
| `F`, `[`, `]` | Autofocus, nearer focus, farther focus |
| `Q` or `Esc` | Quit and stop controls |

For the future MK32 integration, read [docs/CONTROLS.md](docs/CONTROLS.md) and [docs/MK32_HANDOFF.md](docs/MK32_HANDOFF.md). **No current keyboard function needs to be removed** to add RC inputs later.

## Make changes safely

- **Edit `suas_settings.py` first.** It centralizes camera IP/codec, model path, thresholds, gimbal/zoom tuning, RGB thresholds/regions, output paths, and RC channel mappings, with inline descriptions. Consult [README.txt](README.txt) for every setting and function.
- Make isolated changes to `suas_zr10.py` only when changing behavior, and document why. Do not merge multiple new behaviors without running `test_suas.py`.
- Keep **yaw + pitch only**. Do not add roll commands.
- Avoid committing model weights (`.pt`, `.engine`), recorded videos, evidence images, or generated reports. These are ignored by `.gitignore`. Keep evaluation datasets and trained models in a separately approved team location, with access controls as needed.
- Before an aircraft test, check target loss/ID switching, stale RC shutdown, zoom stopping, and manual/automatic control ownership.

## MK32 controller handoff

Required physical layout (verify the actual channels in Mission Planner; these are **expected**, not confirmed):

| Control | Expected RC | Function |
| --- | --- | --- |
| Left index-finger wheel (LD2) | 13 | Pitch |
| Right index-finger wheel (RD2) | 14 | Optical zoom |
| RD1 | 12 | Yaw |

The Jetson currently reaches the ZR10 by direct Ethernet. The MK32 air unit is connected to the **Cube Orange**, not to the Jetson. The code only receives RC values after a **separate, verified Cube→Jetson MAVLink** connection exists. Do not enable `MK32_ENABLED` until that is connected and checked. Selection, switching modes, and report capture must also be mapped to MK32 controls before competition use. See [docs/MK32_HANDOFF.md](docs/MK32_HANDOFF.md).

## Clothing recognition: SegFormer enabled

The project is now configured to use
[`mattmdjaga/segformer_b2_clothes`](https://huggingface.co/mattmdjaga/segformer_b2_clothes)
for **Upper-clothes**, **Pants**, and optional **Hat**. RGB values come directly
from the **actual garment-labeled pixels** in the ZR10 video, rather than a
rectangle approximating a shirt or pants. The model's pixels are thresholded by
`GARMENT_CONFIDENCE`; background and uncertain pixels are excluded. A missing
article reports `unknown` by default—not a guessed color.

The model is a **separate additional inference workload**, so it may affect
Jetson GPU memory/YOLO FPS. Its real-world accuracy must be tested; it was
trained on people, not necessarily competition mannequins. Read
[docs/GARMENT_COLORS.md](docs/GARMENT_COLORS.md) and inspect an actual photo
before accepting the color reports. The public weights are downloaded on the
first run and are not included in GitHub.

## Project handoff / limitations

The classifier measures decoded camera RGB intensities (0–255 per channel).
The separate **SegFormer clothing parser is now the default**; the standard YOLO
person mask alone cannot identify individual garments. Model weights are **not
bundled** and Jetson compatibility/performance must be tested. If the pretrained
model fails on your mannequin, collect labeled images and train a custom garment
model. See [Garment colors and training](docs/GARMENT_COLORS.md).

The report is a **draft** JSON. The official SUAS submission schema and landing-zone/geolocation requirements are not completed in this program. Use this repository as a documented base for further development, not as evidence of final mission compliance.

For complete keyboard diagnostic controls, model-label details, RGB tuning, protocol functions, and testing procedure, read [README.txt](README.txt) and [docs/GARMENT_COLORS.md](docs/GARMENT_COLORS.md).
