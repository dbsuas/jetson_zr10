SEGFORMER ENABLED IN THIS VERSION (December 2026)
--------------------------------------------
Setting: GARMENT_MODEL_FILE = 'hf:mattmdjaga/segformer_b2_clothes'
The Jetson must have compatible Transformers and a cached/downloaded model.
Use inspect_garments.py on a still photo to inspect real shirt, pants, and hat
segmentation masks before running the live ZR10 program.
No automatic guessed shirt/pants fallback when model misses a garment.
SegFormer RGB analysis uses actual labeled pixels, including mask holes.
See README.md and docs/GARMENT_COLORS.md for installation and verification.


==================================================
COLOR IDENTIFICATION — SEGFORMER v5
==================================================
Competition primer p.17 calls for SHIRT, PANTS and nearby SUITCASE colors.
Hat is optional. The main YOLO person segmentation mask does NOT distinguish
shirt from pants; RGB cannot solve incorrect pixel selection by itself.

The public pretrained human parser is ENABLED by default:
GARMENT_MODEL_FILE = 'hf:mattmdjaga/segformer_b2_clothes'
(requires compatible transformers and separately downloaded weights). You can
alternatively supply a trained YOLO garment segmentation .pt model. The low-rate ColorWorker
calls garment_parser.create_garment_parser, which isolates exact shirt/
pants/hat pixels. No clothing model weights are bundled. See docs/GARMENT_COLORS.md.

If you explicitly disable garment weights, the older fallback samples small
person-masked body regions for shirt/pants (not advised for competition). It leaves hat
UNKNOWN unless you press 4 and select a clear hat region. Suitcase needs its
own instance mask. Every accepted pixel uses actual OpenCV BGR data swapped
to R,G,B (0-255). Low-confidence / absent articles age out, so stale colors
do not persist indefinitely. Change the two fallback ROI settings in
suas_settings.py, not the inner analysis function.

EXTRA KEY: 4 + click = sample hat; 0 clears all clicked sample points.
The screen labels MASK vs APPROX vs POINT for color data source.

Files: garment_parser.py, inspect_garments.py, train_garments.py,
docs/GARMENT_COLORS.md.
New settings: GARMENT_MODEL_FILE, GARMENT_CONFIDENCE, GARMENT_IMAGE_SIZE,
GARMENT_ALLOW_FALLBACK. Read docs/GARMENT_COLORS.md for configuration.

SUAS 2027 | Jetson Orin + SIYI ZR10 | Camera and Reconnaissance Software
======================================================================

PURPOSE
-------
This project reads ZR10 video on a Jetson Orin, detects and locks a
person-shaped target (including a mannequin IF the loaded YOLO model detects
it), follows with pitch and yaw, adjusts optical zoom, estimates shirt/pants/
suitcase colors, and writes a DRAFT JSON report. It also contains prepared
MK32 manual-control mapping for later MAVLink integration with the Cube Orange.

IMPORTANT: REAL MANNEQUIN DETECTION IS A MANDATORY ACCEPTANCE TEST.
No pretrained model can be guaranteed to identify a specific mannequin. You
must collect representative test footage and validate it. If the pretrained
model misses the mannequin, train a custom model on the actual mannequin and
the clothing/angles/altitudes you expect. This code can load custom weights
without changing the camera-control program. Do not claim competition readiness
until the mannequin detection AND correct tracking have been demonstrated.

Only pitch and yaw are commanded. Roll is never commanded.
Do not treat this software as collision avoidance or flight control.

FILES
-----
suas_settings.py         - All field-adjustable settings with inline comments.
suas_zr10.py             - Main camera/vision/controller program.
validate_mannequin.py   - Tests real mannequin footage; saves annotated frames.
train_mannequin.py      - Optional training helper after a dataset is labeled.
test_suas.py             - Automated tests; no gimbal or Jetson GPU needed.
README.txt              - This guide, for the team's GitHub repository.

CURRENT HARDWARE / NETWORK
--------------------------
- ZR10 camera Ethernet: 192.168.144.25 (SIYI default; confirm on hardware).
- Jetson Ethernet: 192.168.144.30/24 on enP8p1s0 (configured previously).
- Video: rtsp://192.168.144.25:8554/main.264.
- Camera commands: SIYI UDP port 37260.
- MK32 -> air unit -> Cube Orange. NOT YET CONNECTED TO THE JETSON.
- Consequently MK32_ENABLED remains False. Do not turn it on until a valid
  Cube MAVLink connection is present and channels are verified in Mission Planner.

GET STARTED ON JETSON
--------------------
1. Preserve the JetPack-provided CUDA/PyTorch and the OpenCV build with
   GStreamer support. Do not blindly pip-install a new torch or opencv-python;
   doing so can break Jetson acceleration or RTSP capture.
2. Verify that python3 can import ultralytics, numpy, cv2, yaml, torch.
   Install missing components using instructions for YOUR JetPack version.
3. In this project folder, run offline tests:

     python3 -m unittest -v test_suas.py

4. Verify ZR10 reachability:

     ping -c 4 192.168.144.25

5. Start with the safe DRY RUN (video is live, but no gimbal packets are sent):

     python3 -u suas_zr10.py --dry-run

6. Once detections, direction signs, output, and camera clearance are checked,
   run with real gimbal commands, WITH PROPELLERS REMOVED:

     python3 -u suas_zr10.py

To analyze a recorded video (never commands the gimbal):

     python3 -u suas_zr10.py --source test_video.mp4 --dry-run --device cpu

To specify custom weights, use e.g.:

     python3 -u suas_zr10.py --model best.pt

For TensorRT engine models, use --task segment or --task detect if necessary.
The model must contain a person or mannequin class. To report suitcase color,
it must also contain a suitcase class. See MODEL LABELS below.

CONTROLS
--------
Left click a bounding box = lock that exact person's BoT-SORT track ID.
1 then LEFT CLICK the middle of the SHIRT = sample RGB from a small shirt patch.
2 then LEFT CLICK the middle of the PANTS = sample RGB from a small pants patch.
3 then LEFT CLICK the SUITCASE = lock that suitcase and sample a small RGB patch.
0 = clear clicked color samples; return to automatic garment/suitcase masks.
Move the mouse over the video to read exact R,G,B (0-255) at that pixel.
T = toggle automatic gimbal control (vision remains available).
R = clear target selection and its color-history readings.
Y = toggle YOLO detections.
W/S or arrow up/down = manual pitch; A/D or left/right = manual yaw.
+ / - = zoom in/out manually (short pulses).
C = center gimbal; F = autofocus; [ or ] = manual focus.
Space = stop camera movement and leave automatic control off.
P = save a JPEG evidence frame and the current JSON draft.
    If RGB_EXPORT_CSV_ON_SAVE=True, P also saves one R,G,B CSV row for EVERY
    pixel used in each sampled article ROI (may be large).
Q or Esc = quit and stop camera commands.

The program never automatically chooses a different person when the locked ID
is lost. It pauses gimbal movement and zoom. Reacquisition must be the SAME ID;
a new ID requires another click. Appearance ReID is optional and may be slower.
Two-second GRACE_SECONDS and RECOVERY_SECONDS govern missing-ID handling.

MANNEQUIN DETECTION (REQUIRED BEFORE FIELD USE)
----------------------------------------------
The model's name 'person' is acceptable for the actual mannequin. Also
supported: a custom YOLO class literally named 'mannequin' or 'hiker'.
Custom models use class names, not assumed COCO numerical class IDs.

Record mannequin-only footage at realistic ranges, clothing, orientations,
backgrounds, camera zoom levels, movement speeds and altitudes. Then run:

     python3 validate_mannequin.py --video mannequin_test.mp4 --device 0

By default the check samples every 20th frame, saves annotated frames in
mannequin_check/, and fails with exit status 2 if <95% of sampled frames have
a person/mannequin detection. The 95% threshold is a configurable TEAM
acceptance gate, NOT a published SUAS performance requirement.

IMPORTANT: The rate alone is NOT proof. Other people in the same video can
produce false passes. Review the saved annotated frames and confirm that the
BOX IS ON THE MANNEQUIN. Test difficult occlusions separately: the tracker
should pause safely and recover the original ID, or require another click.
Test false positives by filming similar non-person objects without the target.

If the model misses mannequin frames: label real training images of mannequins
as 'person' (class 0) and suitcases as 'suitcase' (class 1), train custom
YOLO segmentation weights, rerun validation, and deploy best.pt. A detection-
only custom model also works but garment colors then use approximate box crops.
See train_mannequin.py and the dataset example below.

Suggested segmentation dataset layout:
  data/mannequin/images/train/*.jpg
  data/mannequin/images/val/*.jpg
  data/mannequin/labels/train/*.txt   (Ultralytics polygon labels)
  data/mannequin/labels/val/*.txt
  data/mannequin/dataset.yaml

Example dataset.yaml:
  path: /absolute/path/to/data/mannequin
  train: images/train
  val: images/val
  names:
    0: person
    1: suitcase

The training labels for a segmentation dataset must have mask polygons, not
just bounding-box annotations. Include real environmental negatives. Training
may be faster on a separate GPU workstation, then copy best.pt to the Jetson.

RGB GRAY / BLUE CAST FIX (V3)
-----------------------------
A real gray shirt can look blue-tinted in ZR10 video due to exposure and
white balance. V2 allowed slightly blue pixels to fall through the neutral
threshold; blue became the nearest RGB color reference. V3 checks ORIGINAL
R,G,B differences BEFORE matching a colored pixel to a reference.

For blue-cast gray (R <= G <= B), the pixel is treated as neutral if ALL are
true: (B - R) <= RGB_BLUE_GRAY_MAX_SPREAD, (B - G) <=
RGB_BLUE_GRAY_MAX_BG_DIFF, and (G - R) <= RGB_BLUE_GRAY_MAX_GR_DIFF.
The exact camera RGB values are still preserved in the JSON and CSV; the fix
changes only the NAMED category. Strong blue remains blue by default.

If gray is still labeled blue:
  1. Press 1 then click the center of the actual gray shirt (not a seam, logo,
     shadow, or blue background). Wait for at least 3 color observations.
  2. Look for SHIRT AUTO (automatic box) or SHIRT POINT (your clicked patch)
     in the preview. Read the Pixel RGB(R,G,B) under the mouse, or enable CSV.
  3. Compare the camera values with the 3 settings above; tune thresholds using
     known gray and blue fabric samples under the same lighting conditions.
  4. If click sampling fixes it, the default shirt rectangle is contaminated;
     correct SHIRT_REGION or use garment segmentation instead.

Increasing gray tolerances may falsely classify pale blue as gray; NEVER
claim all gray/blue shades are distinguishable in uncontrolled lighting.

DIRECT RGB PIXEL COLOR IDENTIFICATION (DECEMBER 2026 UPDATE)
-------------------------------------------------------------
The program now evaluates EACH pixel of the selected garment or suitcase crop,
using its actual RGB intensities R,G,B in the interval 0..255. OpenCV's camera
buffer is stored in B,G,R order, so the program explicitly swaps channels to
R,G,B. It DOES NOT use HSV. There is no pixel subsampling/stride for color.

For EVERY pixel in each article crop:
  1) Read R,G,B (integer 0..255) from the original camera image.
  2) Determine if the pixel is black, white or gray from RGB brightness and
     differences between its three channels.
  3) Otherwise compare the pixel's normalized RGB proportions to configurable
     RGB_COLOR_REFERENCES, such as red, green, blue, brown and tan. Each pixel
     receives a color label; the number of pixels for each label is counted.
  4) If one color dominates by at least COLOR_MIN_DOMINANCE, name the article
     that color; otherwise report UNKNOWN rather than making a confident guess.
  5) Report dominant_rgb (actual median [R,G,B] from winning camera pixels),
     median_rgb (median of entire sampled crop), pixel_counts, and pixels.
     These are measured camera intensities, NOT fabricated color constants.
  6) COLOR_HISTORY votes across several observations to reject unstable frames.

Example (fictional): a red shirt may report dominant_rgb [220,32,46]. This is
not a fixed 'red' lookup: it comes from actual pixels measured by your camera.

Where the pixel is matters as much as its RGB. Standard YOLO person masks
separate a person from background but do NOT separately identify shirts and
pants. The auto body regions are only approximate. To avoid skin, arms, logos,
background and other garments, perform one-time POINT CALIBRATION:
  A. Click the person's detection box to lock their BoT-SORT ID.
  B. Press 1 then click a CLEAN, PLAIN part of their SHIRT.
  C. Press 2 then click a CLEAN, PLAIN part of their PANTS.
  D. Press 3 then click a CLEAN part of the detected SUITCASE.
  E. Wait for three valid observations (default ~2.4 seconds) to build up.
  F. Look at the RGB values and labels on the live display and the JSON.
  G. Press 0 to clear patches and use automatic rough ROIs again.

The clicked spot is stored relative to its tracked box and follows that object
as it moves and zooms. The actual patch width/height is controlled by
COLOR_POINT_PATCH_FRACTION. A crosshair marks a selected sample point. A new
person lock clears previous clicked samples; a suitcase click locks a tracked
suitcase ID, rather than freely switching to the nearest different suitcase.
The script rejects older color-worker results after switching sample points.

The GUI also shows the raw R,G,B of the exact pixel under your mouse pointer,
so you can independently check what the camera is producing.

Optional AUDIT CSV:
  Set RGB_EXPORT_CSV_ON_SAVE = True in suas_settings.py. Then press P to
  export CSV files named rgb_shirt_*.csv, rgb_pants_*.csv, etc. Their columns
  are R,G,B. Each row contains one actual sampled camera pixel, 0..255.
  This can create large files; leave False for normal operation.

V3 settings in suas_settings.py:
  RGB_BLUE_GRAY_MAX_SPREAD = 54  # max B-R in weakly blue-tinted gray
  RGB_BLUE_GRAY_MAX_BG_DIFF = 29 # max B-G in weakly blue-tinted gray
  RGB_BLUE_GRAY_MAX_GR_DIFF = 28 # max G-R in weakly blue-tinted gray

IMPORTANT LIMITATIONS:
  - Camera auto exposure, lighting, white balance, compression and reflections
    change measured RGB values. Color naming is a calibrated estimate, NOT a
    guarantee merely because raw RGB is used.
  - The official 2027 task asks for mannequin shirt, pants and suitcase colors;
    test actual mannequin clothing under competition-like conditions.
  - A person instance mask is not a shirt/pants segmentation model. Correct
    automated separation needs a dedicated clothing segmentation model.
  - If the suitcase is not detected, that field stays unknown. RGB cannot
    recover the color of an object that hasn't been located.
  - More precision may require known-color calibration cards and camera
    exposure/white-balance adjustments during development.


JSON OUTPUT
-----------
Written automatically to OUTPUT_DIRECTORY/REPORT_FILENAME when new color
results arrive; P also saves the current frame. Output contains shirt_color,
shirt_rgb, pants_color, pants_rgb, nearby_suitcase_color, suitcase_rgb,
per-region RGB pixel_counts and sample details/times. This is NOT the
official SUAS 2027 submission schema (not available in the provided primer).
Latitude/longitude are intentionally null until Cube telemetry and camera
geolocation are implemented; NEVER fabricate target GPS coordinates.

MK32 PLAN (FUTURE; NOT LIVE UNTIL CUBE CONNECTED)
------------------------------------------------
  RD1 / expected RC12                 -> YAW
  Left index-finger wheel / RC13     -> PITCH
  Right index-finger wheel / RC14    -> ZOOM

These RC numbers are PROVISIONAL until individually verified in Mission
Planner. The MK32 air unit is wired to the Cube, NOT to the Jetson Ethernet;
turning on the controller alone cannot forward RC telemetry to this script.
A Cube -> Jetson MAVLink UART/USB/UDP feed is needed. Configure this with the
aircraft team. Do not connect unknown voltage pins or remove existing wires.
Set MK32_ENABLED True only when the MAVLink connection and neutral position
are confirmed; this software reads RC_CHANNELS but changes no Cube params.

Manual RC motion overrides the corresponding automatic yaw/pitch or zoom loop,
then automatic control resumes after the adjustable neutral delay. An RC link
loss stops manual motion and requires neutral re-arming. Bench test WITHOUT
propellers before any aircraft test. Do not simultaneously command the ZR10
from separate direct-SBUS and UDP systems.

SETTINGS GUIDE
--------------
Edit suas_settings.py. All top-level settings are listed below with their
CURRENT DEFAULTS and comments. After any changes, rerun the unit tests.

NAME                               DEFAULT                                    MEANING
-------------------------------------------------------------------------------------------------------------------
CAMERA_IP                          '192.168.144.25'                           ZR10's Ethernet address.
VIDEO_CODEC                        'h265'                                     'h265' or 'h264'; check the actual RTSP codec.
VIDEO_WIDTH                        960                                        Display AND inference input width in pixels.
RTSP_LATENCY_MS                    100                                        GStreamer network buffering; lower = less delay.
MODEL_FILE                         'yolo11n-seg.pt'                           Default person/suitcase segmentation model; swap with trained best.pt.
IMAGE_SIZE                         640                                        YOLO inference resolution (multiple of 32).
DEVICE                             '0'                                        '0' = Jetson CUDA GPU, 'cpu' = offline development.
DETECTION_FLOOR                    0.15                                       Low threshold helps detect mannequin-like people.
PERSON_LABELS                      ('person', 'mannequin', 'hiker')           YOLO class names treated as the target.
SUITCASE_LABELS                    ('suitcase', 'luggage')                    YOLO class names treated as suitcase.
REID_ENABLED                       False                                      True adds appearance matching but may slow inference.
BOT_TRACK_BUFFER                   60                                         Number of processed frames to remember old tracks.
BOT_HIGH_THRESHOLD                 0.35                                       BoT-SORT primary association confidence threshold.
BOT_LOW_THRESHOLD                  0.10                                       BoT-SORT secondary association threshold.
BOT_NEW_THRESHOLD                  0.32                                       Minimum threshold to create a new track.
ACQUIRE_CONFIDENCE                 0.40                                       Confidence to qualify a clicked person.
HOLD_CONFIDENCE                    0.22                                       Confidence to follow an already qualified person.
QUALIFY_SECONDS                    3.0                                        Time the selected ID must be seen before movement.
GRACE_SECONDS                      2.0                                        Stop moving if ID is missing/weak; hold identity.
RECOVERY_SECONDS                   8.0                                        Extra time to recover SAME ID; otherwise re-click.
MAX_RESULT_AGE                     0.65                                       Never move from inference older than this (seconds).
AUTO_MAX_SPEED                     22                                         Max SIYI speed command magnitude, 1 to 100.
AUTO_MIN_SPEED                     7                                          Minimum speed when correction is needed.
AUTO_SPEED_GAIN                    27                                         Error-to-speed gain (higher = more aggressive).
CONTROL_INTERVAL                   0.10                                       Minimum interval between automatic commands.
CONTROL_PULSE                      0.14                                       Watchdog stops each command after this many seconds.
YAW_DEADZONE                       0.055                                      Fractional screen error before yaw engages.
PITCH_SCALE                        0.42                                       Reduces vertical movement relative to horizontal.
PITCH_FILTER_ALPHA                 0.18                                       Larger = responds faster but more vibration.
PITCH_ENGAGE                       0.16                                       Fractional vertical error required to start pitch.
PITCH_RELEASE                      0.09                                       Fractional error at which pitch stops.
PITCH_REVERSE_DELAY                0.50                                       Seconds between opposite pitch directions.
INVERT_YAW                         False                                      Flip physical yaw direction if needed.
INVERT_PITCH                       False                                      Flip physical pitch direction if needed.
ZOOM_TARGET_FILL                   0.75                                       Target width/height fraction of the screen.
ZOOM_HYSTERESIS                    0.08                                       Prevent zoom in/out oscillation around target fill.
ZOOM_CENTER_TOLERANCE              0.15                                       Zoom IN only when target center is near center.
ZOOM_INTERVAL                      0.32                                       Minimum seconds between autozoom commands.
ZOOM_PULSE                         0.20                                       Zoom motor run duration per command.
COLOR_INTERVAL                     3.00                                       Run color analysis at most this often (seconds).
COLOR_HISTORY                      8                                          Frames to vote across for each article.
COLOR_MIN_OBSERVATIONS             3                                          Minimum valid frames to call a color stable.
COLOR_VOTE_FRACTION                0.60                                       Require majority votes before naming article color.
COLOR_MIN_PIXELS                   90                                         At least this many interior pixels per article.
COLOR_MIN_DOMINANCE                0.45                                       Leading color must occupy this fraction of samples.
RGB_BLACK_MAX                      43                                         Brightest RGB channel below this is black.
RGB_WHITE_MIN                      203                                        Neutral pixel mean >= this is white.
RGB_NEUTRAL_SPREAD                 24                                         RGB max-minus-min below this is neutral.
RGB_NEUTRAL_RATIO                  0.15                                       Relative RGB channel spread for gray/white.
RGB_COLOR_REFERENCES              configurable RGB tuples                    Reference colors, multiple shades/name permitted.
COLOR_POINT_PATCH_FRACTION         0.18                                       Clicked RGB sample patch fraction of object box.
SHIRT_REGION                       (0.25, 0.23, 0.75, 0.52)                   Relative bbox (left,top,right,bottom) for upper clothing.
PANTS_REGION                       (0.23, 0.56, 0.77, 0.90)                   Relative bbox region for trousers/shorts.
SUITCASE_MAX_PERSON_HEIGHTS        1.8                                        Max relative center distance to associate luggage.
SUITCASE_AMBIGUITY_RATIO           1.20                                       Skip if 2 suitcases are almost equally close.
OUTPUT_DIRECTORY                   'suas_output'                              Relative to the folder you run the program in.
REPORT_FILENAME                    'reconnaissance_draft.json'                Saved JSON draft filename.
RGB_EXPORT_CSV_ON_SAVE             False                                      Optional full per-pixel RGB CSV when P is pressed.
MK32_ENABLED                       False                                      Leave False until Cube telemetry reaches Jetson.
MAVLINK_CONNECTION                 'udp:0.0.0.0:14550'                        Change to your future Cube MAVLink port.
MK32_YAW_CHANNEL                   12                                         RD1 knob, subject to Mission Planner verification.
MK32_PITCH_CHANNEL                 13                                         Left index-finger dial (LD2), verify RC mapping.
MK32_ZOOM_CHANNEL                  14                                         Right index-finger dial (RD2), verify RC mapping.
MK32_REVERSE_YAW                   False                                      Reverse yaw input from RD1 if needed.
MK32_REVERSE_PITCH                 False                                      Reverse pitch from left wheel if needed.
MK32_REVERSE_ZOOM                  False                                      Reverse zoom from right wheel if needed.
MK32_PWM_LOW                       1000                                       Expected minimum RC PWM.
MK32_PWM_CENTER                    1500                                       Expected middle RC PWM; RD1 must be centered.
MK32_PWM_HIGH                      2000                                       Expected maximum RC PWM.
MK32_DEADZONE_PWM                  65                                         Ignore minor RC jitter near the center.
MK32_INPUT_TIMEOUT                 0.5                                        Stop manual movement if RC values go stale.
MK32_MAX_YAW_SPEED                 22                                         Maximum manual yaw command.
MK32_MAX_PITCH_SPEED               16                                         Maximum manual pitch command.
MK32_UPDATE_INTERVAL               0.10                                       How often fresh RC data can issue motor commands.
MK32_ZOOM_PULSE                    0.18                                       Manual zoom command duration.
MK32_RESUME_DELAY                  0.8                                        Auto control resumes after wheel returns neutral.
DRAW_COLOR_REGIONS                 False                                       Outline shirt/pants sample zones on the preview.

FUNCTION GUIDE
--------------
Every function/method in the main script is listed below. Team members should
normally change SETTINGS, not these implementations. Private _functions are
internal helpers. Changing protocol/threads requires targeted tests.


Detection CLASS: One tracked box; polygon is an optional segmentation mask outline.
  area() - Bounding-box area, used for selecting overlapping click targets.
  center() - Bounding-box center in camera-frame pixels.

VisionResult CLASS: Latest completed YOLO inference; sampled image only when colors are due.
siyi_packet()
  Build the SIYI UDP packet, including the CRC16 required by the SDK.

ZR10 CLASS: Single owner for the ZR10's yaw, pitch, zoom and focus commands.
  __init__() - Open the camera UDP connection and start a motor pulse watchdog.
  _send() - Send a packet while holding self.lock; increment the sequence safely.
  move() - Command yaw and pitch speeds (-100..100); roll is never sent.
  _stop_axes_locked() - Internal stop for the watchdog (call only with lock held).
  stop_axes() - Stop yaw/pitch without interrupting an independent zoom pulse.
  set_zoom() - Zoom in (+1), zoom out (-1), or stop (0). Repeated pulses extend zoom.
  _stop_zoom_locked() - Internal zoom stop used by the watchdog.
  stop_zoom() - Stop optical zoom without interrupting yaw/pitch.
  stop_all() - Immediately stop all movement and lens operations.
  center() - Ask SIYI firmware to return yaw/pitch to its neutral orientation.
  autofocus() - Trigger the camera autofocus command.
  focus() - Briefly move optical focus; normally use autofocus instead.
  _watchdog() - Stop movement independently of camera frame rate or YOLO completion.
  close() - Stop motors, terminate the watchdog and release the UDP socket.

TargetLock CLASS: Click-select a PERSON ID and refuse to substitute a different person's ID.
  __init__() - Start without a selected person; generation prevents old color leaks.
  clear() - Forget the selected target and its qualification/recovery history.
  select() - Lock a clicked person; refuse a suitcase or untracked detection.
  mark_missing() - Pause target motion. Keep identity during grace/recovery, never switch ID.
  update() - Accept only SAME-ID person at the appropriate confidence threshold.
  status() - Human-readable target status for the on-screen overlay.
pick_clicked_person()
  Choose the smallest person detection under the clicked screen coordinate.

PitchFilter CLASS: Smooth vertical corrections with hysteresis and reversal lockout.
  __init__() - Start with an empty filtered pitch error and no motion direction.
  reset() - Remove old pitch error after losing/choosing a target.
  update() - Return -1 (down), +1 (up), or 0 (hold).
auto_axis_command()
  Convert target screen error to a bounded (yaw_speed, pitch_speed) tuple.
auto_zoom_direction()
  Only zoom in near image center; always allow zoom-out of oversized target.
make_tracker_yaml()
  Copy Ultralytics' installed BoT-SORT defaults with explicit local tuning.

VisionWorker CLASS: Run YOLO/BoT-SORT on the newest frame; never accumulate a frame backlog.
  __init__() - Prepare asynchronous model inference and class-name interpretation.
  submit() - Replace the pending image with the newest frame instead of queueing.
  snapshot() - Read a completed detection result without blocking on GPU inference.
  _work() - Perform GPU inference, preserve target IDs, and sample masks occasionally.
  close() - Stop the GPU worker after current inference finishes.
parse_yolo_result()
  Convert Ultralytics Results into simple Detection objects.
model_class_roles()
  Return {model_class_id: internal_role} using readable YOLO class labels.
analyze_rgb_pixels()
  Classify EVERY BGR input pixel using its real R,G,B channels, output measured
  dominant_rgb, median_rgb, per-color pixel counts and agreement fraction.
classify_color()
  Backwards-compatible wrapper returning only RGB color name and fraction.
point_patch_region()
  Build the small sample rectangle around a manually clicked clothing point.
normalized_box_point()
  Convert a click into relative tracked-box coordinates for following motion.
article_pixels()
  Get pixels from a garment/luggage ROI, intersected with an instance mask.
nearest_suitcase()
  Associate a suitcase only if near the selected person and unambiguous.
measure_colors()
  Classify every RGB pixel of three article crops on the SAME inference frame,
  optionally using user-clicked sample patches instead of broad body regions.
export_article_rgb_csv()
  Write an OPTIONAL raw RGB CSV containing every sampled pixel for one item.

ColorHistory CLASS: Combine several color readings to suppress lighting/glare changes.
  __init__() - Initialize per-article rolling color-vote history.
  clear() - Clear color readings when the operator selects a different person.
  add() - Append this inference frame's valid per-article readings.
  summary() - Return the most repeated color only after enough consistent samples.

ColorWorker CLASS: Analyze occasional frames on CPU without delaying GPU inference or gimbal.
  __init__() - Start a low-rate CPU color worker independent of camera control.
  submit() - Keep the newest analysis, tagged with its operator-selection generation.
  snapshot() - Get the last completed color sample, once per serial number.
  _work() - Read and classify direct RGB values on a background CPU thread.
  close() - Stop CPU color processing.
iso_utc_now()
  Create a timezone-explicit UTC timestamp for the draft JSON report.
make_report()
  Build a REVIEW-REQUIRED draft, not the unpublished official SUAS schema.
save_report()
  Atomically replace JSON to avoid partial files if the program stops.
normalize_pwm()
  Map an MK32 RC PWM value to [-1,+1], with a neutral deadzone.

MK32Reader CLASS: Read RC_CHANNELS from a FUTURE Cube MAVLink connection (never from RTSP).
  __init__() - Connect to a future Cube telemetry stream and start RC receiver.
  _work() - Receive RC channels in the background; do not change Cube parameters.
  values() - Return fresh normalized yaw/pitch/zoom, else None and disarm on loss.
  close() - Stop reading and close the MAVLink connection.
open_video()
  Open a local test video or ZR10 low-latency GStreamer RTSP pipeline.
validate_settings()
  Fail early on settings that could crash, drift, or create wrong RC mappings.
main()
  Coordinate video, target lock, auto/manual movement, and color reporting.

TROUBLESHOOTING / INTEGRATION NOTES
-----------------------------------
- Cannot open video: check ping, RTSP port 8554, and VIDEO_CODEC h264/h265.
  The RTSP URL suffix .264 alone does not conclusively tell you the codec.
- No IDs on boxes: lower acquisition threshold only after checking false
  positives; verify the tracker sees your selected person as a valid track.
- Mannequin missing: run validate_mannequin.py; collect/label real examples;
  retrain. Do not solve this only by making the gimbal faster.
- Zoom wrong direction: swap MK32_REVERSE_ZOOM for MK32 input when connected.
  Auto zoom direction is determined by target fill; check SIYI command response.
- Pitch moves opposite: change INVERT_PITCH (not roll control).
- Yaw moves opposite: change INVERT_YAW.
- Jerky gimbal: check YOLO inference FPS, latency, CONTROL_INTERVAL,
  CONTROL_PULSE, PITCH_FILTER_ALPHA, PITCH_ENGAGE and PITCH_SCALE. Measure,
  don't simultaneously crank all speed settings.
- Colors incorrect: inspect DRAW_COLOR_REGIONS on-screen, revise
  SHIRT_REGION/PANTS_REGION, increase observations, or use garment segmentation.
- No MAVLink data: keep MK32_ENABLED False until a physical telemetry link
  exists; RTSP/Ethernet access to the ZR10 does not expose RC_CHANNELS.
- Crash or unexpected behavior: run test_suas.py, read traceback, and test
  with --dry-run before reenabling physical gimbal commands.

VALIDATION SUMMARY / HONEST LIMITS
---------------------------------
The automated unit tests check packet encoding, camera stop commands, ID
lock behavior, pitch/yaw, zoom, pixel-color logic, reporting and expected RC
channel mapping. They do NOT measure real ZR10 speed/latency, field accuracy,
false-positive rate, mannequin detection performance or physical MK32 inputs.
Those MUST be tested on the Jetson and actual hardware by the next team.

This is the camera/reconnaissance subsystem. The primer's area-map creation,
helicopter landing-zone evaluation, aircraft GPS target geolocation, final
official JSON schema, and supply delivery are separate integrations NOT yet
implemented in this program.

BENCH CALIBRATION UPDATE
RGB_DARK_CAST_MEAN_MAX = 50: upper mean RGB for dark blue-cast black.
RGB_DARK_CAST_CHANNEL_MAX = 75: maximum single-channel RGB for this rule.
A known black shirt measured (32,41,62). Repeated-pixel tests use that value; complete garment results still require validation.
COLOR_INTERVAL = 3.0 seconds; reduces frequency but does not guarantee no over-current events. DRAW_COLOR_REGIONS=False hides approximate rectangles.
