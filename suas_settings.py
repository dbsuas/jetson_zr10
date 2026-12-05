"""SUAS ZR10 settings: change values HERE, not inside the tracking code.

Units: seconds for time; PWM microseconds for RC; pixels for image sizes.
The MK32 is deliberately disabled until a MAVLink path to the Cube is connected.
Roll is NOT commanded anywhere in the project.
"""

# ---------------- CAMERA / VIDEO ----------------
CAMERA_IP = '192.168.144.25'       # ZR10's Ethernet address.
VIDEO_CODEC = 'h265'               # 'h265' or 'h264'; check the actual RTSP codec.
VIDEO_WIDTH = 960                 # Display AND inference input width in pixels.
RTSP_LATENCY_MS = 100             # GStreamer network buffering; lower = less delay.

# ---------------- YOLO + BoT-SORT ----------------
# A segmentation model provides person/suitcase masks for better color estimates.
# If you only have yolo11n.pt, it will run but color estimates use bounding-box ROIs.
MODEL_FILE = 'yolo11n-seg.pt'  # Default person/suitcase segmentation model; swap with trained best.pt.
IMAGE_SIZE = 640                  # YOLO inference resolution (multiple of 32).
DEVICE = '0'                      # '0' = Jetson CUDA GPU, 'cpu' = offline development.
DETECTION_FLOOR = 0.15           # Low threshold helps detect mannequin-like people.
# Model labels are discovered by NAME, so custom 'mannequin' models also work.
PERSON_LABELS = ('person', 'mannequin', 'hiker')  # YOLO class names treated as the target.
SUITCASE_LABELS = ('suitcase', 'luggage')  # YOLO class names treated as suitcase.
# A custom model should detect BOTH person/mannequin and suitcase.
REID_ENABLED = False             # True adds appearance matching but may slow inference.
BOT_TRACK_BUFFER = 60            # Number of processed frames to remember old tracks.
BOT_HIGH_THRESHOLD = 0.35        # BoT-SORT primary association confidence threshold.
BOT_LOW_THRESHOLD = 0.10         # BoT-SORT secondary association threshold.
BOT_NEW_THRESHOLD = 0.32         # Minimum threshold to create a new track.

# ---------------- TARGET ID LOCK ----------------
ACQUIRE_CONFIDENCE = 0.40        # Confidence to qualify a clicked person.
HOLD_CONFIDENCE = 0.22           # Confidence to follow an already qualified person.
QUALIFY_SECONDS = 3.0            # Time the selected ID must be seen before movement.
GRACE_SECONDS = 2.0              # Stop moving if ID is missing/weak; hold identity.
RECOVERY_SECONDS = 8.0           # Extra time to recover SAME ID; otherwise re-click.
MAX_RESULT_AGE = 0.65            # Never move from inference older than this (seconds).

# ---------------- AUTO PITCH + YAW ----------------
AUTO_MAX_SPEED = 22              # Max SIYI speed command magnitude, 1 to 100.
AUTO_MIN_SPEED = 7               # Minimum speed when correction is needed.
AUTO_SPEED_GAIN = 27             # Error-to-speed gain (higher = more aggressive).
CONTROL_INTERVAL = 0.10          # Minimum interval between automatic commands.
CONTROL_PULSE = 0.14             # Watchdog stops each command after this many seconds.
YAW_DEADZONE = 0.055             # Fractional screen error before yaw engages.
PITCH_SCALE = 0.42               # Reduces vertical movement relative to horizontal.
PITCH_FILTER_ALPHA = 0.18        # Larger = responds faster but more vibration.
PITCH_ENGAGE = 0.16              # Fractional vertical error required to start pitch.
PITCH_RELEASE = 0.09             # Fractional error at which pitch stops.
PITCH_REVERSE_DELAY = 0.50       # Seconds between opposite pitch directions.
INVERT_YAW = False               # Flip physical yaw direction if needed.
INVERT_PITCH = False             # Flip physical pitch direction if needed.

# ---------------- AUTO ZOOM ----------------
ZOOM_TARGET_FILL = 0.75          # Target width/height fraction of the screen.
ZOOM_HYSTERESIS = 0.08          # Prevent zoom in/out oscillation around target fill.
ZOOM_CENTER_TOLERANCE = 0.15     # Zoom IN only when target center is near center.
ZOOM_INTERVAL = 0.32            # Minimum seconds between autozoom commands.
ZOOM_PULSE = 0.20               # Zoom motor run duration per command.

# ---------------- OPTIONAL GARMENT SEGMENTATION ----------------
# For actual shirt/pants/hat isolation, train a YOLO **segmentation** model
# whose labels include shirt, pants, hat (or names in garment_parser.py).
# Empty = use conservative person-mask + body-zone fallback (NOT garment parsing).
GARMENT_MODEL_FILE = 'hf:mattmdjaga/segformer_b2_clothes'  # Separate upper-clothes, pants, hat semantic masks.
GARMENT_CONFIDENCE = 0.35         # Minimum pixel probability for SegFormer; YOLO garment minimum box confidence.
GARMENT_IMAGE_SIZE = 512          # SegFormer processing size (square); smaller may be faster but less accurate.
# If an installed garment model misses an item, use body zones for shirt/pants?
# False avoids a wrong fallback label, but may report unknown more often.
GARMENT_ALLOW_FALLBACK = False  # DO NOT silently use bounding-box colors if the model misses clothing.

# ---------------- COLOR IDENTIFICATION ----------------
COLOR_INTERVAL = 3.00            # Run color analysis at most this often (seconds).
COLOR_HISTORY = 8                # Frames to vote across for each article.
COLOR_MIN_OBSERVATIONS = 3       # Minimum valid frames to call a color stable.
COLOR_VOTE_FRACTION = 0.60       # Require majority votes before naming article color.
COLOR_MIN_PIXELS = 90           # At least this many interior pixels per article.
COLOR_MIN_DOMINANCE = 0.55      # Fraction of garment pixels required for a named color.
# RGB (not HSV): all values are red/green/blue intensities from 0 to 255.
# Tune these against real camera footage and known-color test cards.
RGB_BLACK_MAX = 43              # A pixel whose brightest RGB channel is below this is black.
RGB_DARK_CAST_MEAN_MAX = 50      # Dark blue-tinted camera black: maximum mean RGB.
RGB_DARK_CAST_CHANNEL_MAX = 75   # Cap the brightest channel; brighter blue stays blue.
RGB_WHITE_MIN = 203             # Neutral pixels this bright are white; others are gray.
RGB_NEUTRAL_SPREAD = 24         # RGB max-min below this counts as neutral.
RGB_NEUTRAL_RATIO = 0.15        # Or max-min below this fraction of brightness.
# Camera white balance often gives GREY fabric a subtle blue tint. The following
# three limits recognize a WEAK blue cast as gray BEFORE color-reference matching.
# Increase these only with measured R,G,B examples; too high hides true pale blue.
RGB_BLUE_GRAY_MAX_SPREAD = 54    # Maximum B-R difference (R <= G <= B).
RGB_BLUE_GRAY_MAX_BG_DIFF = 29   # Maximum B-G difference for blue-tinted gray.
RGB_BLUE_GRAY_MAX_GR_DIFF = 28   # Maximum G-R difference for blue-tinted gray.
# Reference RGB triples used to label each individual colored pixel.
# Multiple references may share a name (e.g. pale blue and navy blue -> blue).
# Edit/add entries only after testing their appearance on the ZR10.
RGB_COLOR_REFERENCES = (
    ('brown',  (125, 76, 39)),
    ('tan',    (196, 161, 124)),
    ('red',    (225, 45, 45)),
    ('orange', (238, 125, 27)),
    ('yellow', (235, 218, 35)),
    ('green',  (42, 164, 60)),
    ('blue',   (45, 92, 217)),
    ('blue',   (135, 175, 225)),  # Pale blue clothing should still report BLUE.
    ('cyan',   (42, 185, 207)),
    ('purple', (124, 64, 174)),
    ('pink',   (237, 144, 183)),
)
# Optional manual sample point follows a tracked object's bounding box.
# A patch of this width and height (fraction of box) is sampled around the click.
COLOR_POINT_PATCH_FRACTION = 0.18
# Conservative fallback sampling: use SMALL CENTERED body patches, not the
# entire bounding box. Reduce skin/background contamination, but still approximate.
# Hat is intentionally UNKNOWN unless a hat mask is detected; hair is not a hat.
# Shirt/pants regions, relative to the person's full bounding box:
# (left_frac, top_frac, right_frac, bottom_frac). Tweak for your mannequin pose.
SHIRT_REGION = (0.35, 0.27, 0.65, 0.48)  # Relative bbox (left,top,right,bottom) for upper clothing.
PANTS_REGION = (0.29, 0.60, 0.71, 0.84)  # Relative bbox region for trousers/shorts.
SUITCASE_MAX_PERSON_HEIGHTS = 1.8  # Max relative center distance to associate luggage.
SUITCASE_AMBIGUITY_RATIO = 1.20   # Skip if 2 suitcases are almost equally close.

# ---------------- JSON / EVIDENCE ----------------
OUTPUT_DIRECTORY = 'suas_output'  # Relative to the folder you run the program in.
REPORT_FILENAME = 'reconnaissance_draft.json'  # Saved JSON draft filename.
RGB_EXPORT_CSV_ON_SAVE = False  # True: P also writes every sampled pixel's R,G,B (large CSVs).

# ---------------- MK32 via Cube MAVLink (FUTURE) ----------------
# Leave False while Jetson is connected ONLY to ZR10 Ethernet.
MK32_ENABLED = False  # Leave False until Cube telemetry reaches Jetson.
MAVLINK_CONNECTION = 'udp:0.0.0.0:14550'  # Change to your future Cube MAVLink port.
MK32_YAW_CHANNEL = 12             # RD1 knob, subject to Mission Planner verification.
MK32_PITCH_CHANNEL = 13           # Left index-finger dial (LD2), verify RC mapping.
MK32_ZOOM_CHANNEL = 14            # Right index-finger dial (RD2), verify RC mapping.
MK32_REVERSE_YAW = False  # Reverse yaw input from RD1 if needed.
MK32_REVERSE_PITCH = False  # Reverse pitch from left wheel if needed.
MK32_REVERSE_ZOOM = False  # Reverse zoom from right wheel if needed.
MK32_PWM_LOW = 1000               # Expected minimum RC PWM.
MK32_PWM_CENTER = 1500            # Expected middle RC PWM; RD1 must be centered.
MK32_PWM_HIGH = 2000              # Expected maximum RC PWM.
MK32_DEADZONE_PWM = 65            # Ignore minor RC jitter near the center.
MK32_INPUT_TIMEOUT = 0.5         # Stop manual movement if RC values go stale.
MK32_MAX_YAW_SPEED = 22           # Maximum manual yaw command.
MK32_MAX_PITCH_SPEED = 16         # Maximum manual pitch command.
MK32_UPDATE_INTERVAL = 0.10      # How often fresh RC data can issue motor commands.
MK32_ZOOM_PULSE = 0.18            # Manual zoom command duration.
MK32_RESUME_DELAY = 0.8          # Auto control resumes after wheel returns neutral.
DRAW_COLOR_REGIONS = False          # Outline shirt/pants sample zones on the preview.
