#!/usr/bin/env python3
"""SUAS 2027: ZR10 tracking, pitch/yaw/zoom, and draft color reporting.

Edit suas_settings.py, not this file, to tune the aircraft-side behavior.
Run with: python3 -u suas_zr10.py
Offline test: python3 -u suas_zr10.py --source path/to/video.mp4 --dry-run

KEYS: click person=lock | 1/2/3/4 then click shirt/pants/suitcase/hat sample | 0 reset
      T=auto toggle | R=unlock | Y=YOLO toggle
      arrows/WASD=manual pitch/yaw | +/-=manual zoom | C=center
      F=autofocus | P=save image/report | Space=stop | Q/Esc=exit

Only pitch and yaw are commanded. There is NO roll control here.
The RGB color estimator needs visible clothing and is an ESTIMATE, not a
competition-validated garment parser. Reports are DRAFTS for review.
"""

import argparse
import binascii
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time

import suas_settings as cfg
from garment_parser import create_garment_parser


# Keyboard scan codes vary between Linux/OpenCV/Qt builds.
KEY_DIRECTIONS = {}
for codes, direction in (
    ((65361, 0x01000012, 2424832, 1113937, ord('a')), (-1, 0)),
    ((65363, 0x01000014, 2555904, 1113939, ord('d')), (1, 0)),
    ((65362, 0x01000013, 2490368, 1113938, ord('w')), (0, 1)),
    ((65364, 0x01000015, 2621440, 1113940, ord('s')), (0, -1)),
):
    for code in codes:
        KEY_DIRECTIONS[code] = direction


@dataclass
class Detection:
    """One tracked box; polygon is an optional segmentation mask outline."""
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    label: str
    confidence: float
    track_id: object = None
    polygon: object = None

    @property
    def area(self):
        """Bounding-box area, used for selecting overlapping click targets."""
        return max(1, (self.x2 - self.x1) * (self.y2 - self.y1))

    @property
    def center(self):
        """Bounding-box center in camera-frame pixels."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass
class VisionResult:
    """Latest completed YOLO inference; sampled image only when colors are due."""
    timestamp: float = 0.0
    detections: list = field(default_factory=list)
    fps: float = 0.0
    color_frame: object = None


def siyi_packet(command, data=b'', sequence=0):
    """Build the SIYI UDP packet, including the CRC16 required by the SDK."""
    body = b'\x55\x66\x01' + struct.pack('<HHB', len(data), sequence, command) + data
    return body + struct.pack('<H', binascii.crc_hqx(body, 0))


class ZR10:
    """Single owner for the ZR10's yaw, pitch, zoom and focus commands.

    The watchdog stops finite motion/zoom pulses even if video capture hangs.
    dry_run=True creates packets in memory rather than moving hardware.
    """

    def __init__(self, ip, dry_run=False):
        """Open the camera UDP connection and start a motor pulse watchdog."""
        self.dry_run = dry_run
        self.sock = None if dry_run else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if self.sock is not None:
            self.sock.connect((ip, 37260))
        self.sequence = 0
        self.sent_packets = []              # Useful for offline diagnostics/tests.
        self.lock = threading.Lock()         # Ensures one UDP command at a time.
        self.axis_deadline = 0.0             # End of current yaw/pitch pulse.
        self.zoom_deadline = 0.0             # End of current optical zoom pulse.
        self.axis_active = False
        self.zoom_direction = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._watchdog, daemon=True)
        self.thread.start()

    def _send(self, command, payload=b''):
        """Send a packet while holding self.lock; increment the sequence safely."""
        data = siyi_packet(command, payload, self.sequence)
        self.sequence = (self.sequence + 1) & 0xFFFF
        if self.dry_run:
            self.sent_packets.append((command, payload))
        else:
            self.sock.send(data)

    def move(self, yaw, pitch, duration):
        """Command yaw and pitch speeds (-100..100); roll is never sent."""
        yaw = max(-100, min(100, int(round(yaw))))
        pitch = max(-100, min(100, int(round(pitch))))
        if cfg.INVERT_YAW:
            yaw = -yaw
        if cfg.INVERT_PITCH:
            pitch = -pitch
        if not yaw and not pitch:
            self.stop_axes()
            return
        with self.lock:
            self._send(0x07, struct.pack('<bb', yaw, pitch))
            self.axis_active = True
            self.axis_deadline = time.monotonic() + duration

    def _stop_axes_locked(self):
        """Internal stop for the watchdog (call only with lock held)."""
        if self.axis_active:
            for _ in range(3):  # Repetition helps if a UDP packet is dropped.
                self._send(0x07, b'\x00\x00')
        self.axis_active = False
        self.axis_deadline = 0.0

    def stop_axes(self):
        """Stop yaw/pitch without interrupting an independent zoom pulse."""
        with self.lock:
            self._stop_axes_locked()

    def set_zoom(self, direction, duration=None):
        """Zoom in (+1), zoom out (-1), or stop (0). Repeated pulses extend zoom."""
        direction = 1 if direction > 0 else -1 if direction < 0 else 0
        with self.lock:
            if direction == 0:
                self._stop_zoom_locked()
                return
            if self.zoom_direction != direction and self.zoom_direction:
                self._stop_zoom_locked()
            self._send(0x05, struct.pack('<b', direction))
            self.zoom_direction = direction
            self.zoom_deadline = time.monotonic() + (cfg.ZOOM_PULSE if duration is None else duration)

    def _stop_zoom_locked(self):
        """Internal zoom stop used by the watchdog."""
        if self.zoom_direction:
            for _ in range(3):
                self._send(0x05, b'\x00')
        self.zoom_direction = 0
        self.zoom_deadline = 0.0

    def stop_zoom(self):
        """Stop optical zoom without interrupting yaw/pitch."""
        with self.lock:
            self._stop_zoom_locked()

    def stop_all(self):
        """Immediately stop all movement and lens operations."""
        with self.lock:
            self._stop_axes_locked()
            self._stop_zoom_locked()
            # Focus is also an independent motor; stop it just in case.
            self._send(0x06, b'\x00')

    def center(self):
        """Ask SIYI firmware to return yaw/pitch to its neutral orientation."""
        with self.lock:
            self._stop_axes_locked()
            self._send(0x08, b'\x01')

    def autofocus(self):
        """Trigger the camera autofocus command."""
        with self.lock:
            self._stop_zoom_locked()
            self._send(0x04, b'\x01')

    def focus(self, direction, duration=0.20):
        """Briefly move optical focus; normally use autofocus instead."""
        direction = 1 if direction > 0 else -1
        with self.lock:
            self._stop_zoom_locked()
            self._send(0x06, struct.pack('<b', direction))
        # No indefinite focus: the caller should use a brief key pulse.
        time.sleep(max(0.02, min(0.30, duration)))
        with self.lock:
            self._send(0x06, b'\x00')

    def _watchdog(self):
        """Stop movement independently of camera frame rate or YOLO completion."""
        while not self.done.wait(0.02):
            try:
                with self.lock:
                    now = time.monotonic()
                    if self.axis_active and now >= self.axis_deadline:
                        self._stop_axes_locked()
                    if self.zoom_direction and now >= self.zoom_deadline:
                        self._stop_zoom_locked()
            except OSError as exc:
                print('ZR10 watchdog network error:', exc, flush=True)

    def close(self):
        """Stop motors, terminate the watchdog and release the UDP socket."""
        self.done.set()
        self.thread.join(timeout=1.0)
        try:
            self.stop_all()
        finally:
            if self.sock is not None:
                self.sock.close()


class TargetLock:
    """Click-select a PERSON ID and refuse to substitute a different person's ID."""

    def __init__(self):
        """Start without a selected person; generation prevents old color leaks."""
        self.generation = 0  # Incremented to reject color results from old selections.
        self.clear()

    def clear(self):
        """Forget the selected target and its qualification/recovery history."""
        self.generation += 1
        self.target_id = None
        self.last_box = None
        self.first_qualified_frame = None
        self.last_seen = None
        self.qualified = False
        self.missing_since = None
        self.expired = False

    def select(self, detection, now):
        """Lock a clicked person; refuse a suitcase or untracked detection."""
        if detection.class_id != 0 or detection.track_id is None:
            return False
        self.clear()
        self.target_id = detection.track_id
        self.last_box = detection
        self.first_qualified_frame = now if detection.confidence >= cfg.ACQUIRE_CONFIDENCE else None
        self.last_seen = now
        print('TARGET: locked person ID', self.target_id, flush=True)
        return True

    def mark_missing(self, now):
        """Pause target motion. Keep identity during grace/recovery, never switch ID."""
        if self.target_id is None:
            return
        if self.missing_since is None:
            self.missing_since = now
            print('TARGET: missing/low confidence; gimbal paused', flush=True)
        if not self.qualified:
            self.first_qualified_frame = None
        if now - self.missing_since > cfg.GRACE_SECONDS + cfg.RECOVERY_SECONDS:
            self.expired = True

    def update(self, detections, now):
        """Accept only SAME-ID person at the appropriate confidence threshold."""
        if self.target_id is None or self.expired:
            return None
        item = next((d for d in detections
                     if d.track_id == self.target_id and d.class_id == 0), None)
        min_conf = cfg.HOLD_CONFIDENCE if self.qualified else cfg.ACQUIRE_CONFIDENCE
        if item is None or item.confidence < min_conf:
            self.mark_missing(now)
            return None
        if self.missing_since is not None:
            if now - self.missing_since > cfg.GRACE_SECONDS + cfg.RECOVERY_SECONDS:
                self.expired = True
                return None
            if not self.qualified:
                self.first_qualified_frame = None
            print('TARGET: same ID recovered', flush=True)
        self.missing_since = None
        self.last_seen = now
        self.last_box = item
        if self.first_qualified_frame is None:
            self.first_qualified_frame = now
        if not self.qualified and now - self.first_qualified_frame >= cfg.QUALIFY_SECONDS:
            self.qualified = True
            print('TARGET: qualified for automatic tracking', flush=True)
        return item if self.qualified else None

    def status(self, now):
        """Human-readable target status for the on-screen overlay."""
        if self.target_id is None:
            return 'CLICK A PERSON'
        if self.expired:
            return 'TARGET LOST - CLICK AGAIN'
        if self.missing_since is not None:
            missing = now - self.missing_since
            return ('GRACE %.1fs' % max(0, cfg.GRACE_SECONDS - missing)
                    if missing <= cfg.GRACE_SECONDS else 'WAITING FOR SAME ID')
        if not self.qualified:
            elapsed = 0 if self.first_qualified_frame is None else now - self.first_qualified_frame
            return 'QUALIFY %.1f/%.1fs' % (elapsed, cfg.QUALIFY_SECONDS)
        return 'LOCKED ID %s' % self.target_id


def pick_clicked_person(detections, x, y):
    """Choose the smallest person detection under the clicked screen coordinate."""
    matches = [d for d in detections if d.class_id == 0 and d.track_id is not None
               and d.x1 <= x <= d.x2 and d.y1 <= y <= d.y2]
    return min(matches, key=lambda d: d.area) if matches else None


class PitchFilter:
    """Smooth vertical corrections with hysteresis and reversal lockout."""

    def __init__(self):
        """Start with an empty filtered pitch error and no motion direction."""
        self.reset()

    def reset(self):
        """Remove old pitch error after losing/choosing a target."""
        self.filtered_error = None
        self.direction = 0
        self.last_change = 0.0

    def update(self, vertical_error, now):
        """Return -1 (down), +1 (up), or 0 (hold)."""
        alpha = cfg.PITCH_FILTER_ALPHA
        self.filtered_error = (vertical_error if self.filtered_error is None else
                               alpha * vertical_error + (1 - alpha) * self.filtered_error)
        error = self.filtered_error
        proposed = 0
        if self.direction == 0:
            if error > cfg.PITCH_ENGAGE:
                proposed = -1
            elif error < -cfg.PITCH_ENGAGE:
                proposed = 1
        elif (self.direction == -1 and error > cfg.PITCH_RELEASE or
              self.direction == 1 and error < -cfg.PITCH_RELEASE):
            proposed = self.direction
        elif abs(error) < cfg.PITCH_RELEASE:
            proposed = 0
        elif abs(error) > cfg.PITCH_ENGAGE:
            proposed = -self.direction
        if proposed != self.direction:
            if self.last_change and now - self.last_change < cfg.PITCH_REVERSE_DELAY:
                proposed = 0
            self.last_change = now
        self.direction = proposed
        return proposed


def auto_axis_command(detection, frame_width, frame_height, pitch_filter, now):
    """Convert target screen error to a bounded (yaw_speed, pitch_speed) tuple."""
    cx, cy = detection.center
    dx = (cx - frame_width / 2) / (frame_width / 2)
    dy = (cy - frame_height / 2) / (frame_height / 2)
    yaw_direction = 0 if abs(dx) < cfg.YAW_DEADZONE else (1 if dx > 0 else -1)
    pitch_direction = pitch_filter.update(dy, now)
    speed = min(cfg.AUTO_MAX_SPEED, max(cfg.AUTO_MIN_SPEED,
                                       round(cfg.AUTO_MIN_SPEED + max(abs(dx), abs(dy)) * cfg.AUTO_SPEED_GAIN)))
    pitch_speed = round(pitch_direction * speed * cfg.PITCH_SCALE)
    if pitch_direction and pitch_speed == 0:
        pitch_speed = pitch_direction
    return (yaw_direction * speed, pitch_speed, dx, dy)


def auto_zoom_direction(detection, width, height, dx, dy):
    """Only zoom in near image center; always allow zoom-out of oversized target."""
    fill = max((detection.x2 - detection.x1) / width,
               (detection.y2 - detection.y1) / height)
    if fill > cfg.ZOOM_TARGET_FILL + cfg.ZOOM_HYSTERESIS:
        return -1
    if (abs(dx) <= cfg.ZOOM_CENTER_TOLERANCE and
            abs(dy) <= cfg.ZOOM_CENTER_TOLERANCE and
            fill < cfg.ZOOM_TARGET_FILL - cfg.ZOOM_HYSTERESIS):
        return 1
    return 0


def make_tracker_yaml(reid):
    """Copy Ultralytics' installed BoT-SORT defaults with explicit local tuning."""
    import yaml
    import ultralytics
    original = Path(ultralytics.__file__).resolve().parent / 'cfg' / 'trackers' / 'botsort.yaml'
    if not original.is_file():
        raise RuntimeError('Could not find installed BoT-SORT config: %s' % original)
    with original.open('r', encoding='utf-8') as fh:
        options = yaml.safe_load(fh)
    options.update(track_buffer=cfg.BOT_TRACK_BUFFER,
                   track_high_thresh=cfg.BOT_HIGH_THRESHOLD,
                   track_low_thresh=cfg.BOT_LOW_THRESHOLD,
                   new_track_thresh=cfg.BOT_NEW_THRESHOLD,
                   with_reid=bool(reid), model='auto')
    temp = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', prefix='suas_botsort_', delete=False)
    with temp:
        yaml.safe_dump(options, temp)
    return temp.name


class VisionWorker:
    """Run YOLO/BoT-SORT on the newest frame; never accumulate a frame backlog."""

    def __init__(self, model, tracker_yaml, device):
        """Prepare asynchronous model inference and class-name interpretation."""
        self.model = model
        self.tracker_yaml = tracker_yaml
        self.device = device
        self.class_roles = model_class_roles(model.names)
        self.model_classes = sorted(self.class_roles)
        self.condition = threading.Condition()
        self.pending = None
        self.latest = VisionResult()
        self.error = None
        self.closed = False
        self.last_color_sample = 0.0
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def submit(self, frame):
        """Replace the pending image with the newest frame instead of queueing."""
        with self.condition:
            self.pending = (time.monotonic(), frame.copy())
            self.condition.notify()

    def snapshot(self):
        """Read a completed detection result without blocking on GPU inference."""
        with self.condition:
            return self.latest, self.error

    def _work(self):
        """Perform GPU inference, preserve target IDs, and sample masks occasionally."""
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.pending is not None)
                    if self.closed:
                        return
                    timestamp, frame = self.pending
                    self.pending = None
                start = time.monotonic()
                prediction = self.model.track(
                    source=frame, device=self.device, imgsz=cfg.IMAGE_SIZE,
                    conf=cfg.DETECTION_FLOOR, classes=self.model_classes,
                    tracker=self.tracker_yaml, persist=True, verbose=False,
                    save=False, show=False)[0]
                sampled = (start - self.last_color_sample >= cfg.COLOR_INTERVAL)
                items = parse_yolo_result(prediction, include_polygons=sampled,
                                          class_roles=self.class_roles)
                if sampled:
                    self.last_color_sample = start
                fps = 1 / max(0.00001, time.monotonic() - start)
                with self.condition:
                    self.latest = VisionResult(timestamp, items, fps,
                                               frame if sampled else None)
        except Exception:
            import traceback
            with self.condition:
                self.error = traceback.format_exc()

    def close(self):
        """Stop the GPU worker after current inference finishes."""
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify()
        self.thread.join(timeout=3.0)


def parse_yolo_result(result, include_polygons, class_roles=None):
    """Convert Ultralytics Results into simple Detection objects.

    Instance mask polygons have the same index as their corresponding box.
    """
    items = []
    if result.boxes is None or len(result.boxes) == 0:
        return items
    boxes = result.boxes
    coords = boxes.xyxy.cpu().tolist()
    scores = boxes.conf.cpu().tolist()
    classes = boxes.cls.int().cpu().tolist()
    ids = (boxes.id.int().cpu().tolist() if boxes.is_track and boxes.id is not None
           else [None] * len(coords))
    polygons = None
    if include_polygons and result.masks is not None:
        polygons = result.masks.xy
    for idx, (xyxy, score, class_id, track_id) in enumerate(zip(coords, scores, classes, ids)):
        x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
        polygon = polygons[idx] if polygons is not None and idx < len(polygons) else None
        internal_role = (class_roles or {}).get(int(class_id), int(class_id))
        items.append(Detection(x1, y1, x2, y2, internal_role,
                               result.names[int(class_id)], float(score), track_id, polygon))
    return items


def model_class_roles(names):
    """Return {model_class_id: internal_role} using readable YOLO class labels.

    The rest of our code always uses role 0 for a PERSON/MANNEQUIN and 28 for
    a SUITCASE. The underlying model can instead call its class 'mannequin',
    and that class may be any numeric ID in a custom-trained model.
    """
    roles = {}
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for model_id, label in items:
        label = str(label).strip().lower()
        if label in cfg.PERSON_LABELS:
            roles[int(model_id)] = 0
        elif label in cfg.SUITCASE_LABELS:
            roles[int(model_id)] = 28
    if 0 not in roles.values():
        raise ValueError('YOLO model has no person/mannequin/hiker class. '
                         'Train a suitable model or update PERSON_LABELS.')
    if 28 not in roles.values():
        print('WARNING: YOLO model has no suitcase class. Suitcase-color reporting '
              'will remain unknown until a model with that class is used.', flush=True)
    return roles


# The camera frame is BGR (OpenCV's storage convention). Every pixel is
# explicitly converted to RGB before color naming. No HSV or hue thresholds.

def analyze_rgb_pixels(bgr_pixels):
    """Classify EVERY pixel using its R, G, and B (0-255) intensities.

    Returns color name, percentage of pixels supporting it, and ACTUAL camera
    RGB measurements. The template RGB values only help name colored pixels;
    the 'dominant_rgb' output is measured from the camera, NOT a template.

    Note: RGB reflects the camera's exposure, white balance and lighting. This
    algorithm is reproducible, but color names still need real-world validation.
    """
    import numpy as np

    pixels = np.asarray(bgr_pixels, dtype=np.uint8).reshape(-1, 3)
    count = len(pixels)
    empty = dict(color='unknown', fraction=0.0, dominant_rgb=None,
                 median_rgb=None, pixel_counts={}, pixels=count)
    if count < cfg.COLOR_MIN_PIXELS:
        return empty

    # Explicit channel swap: OpenCV [B,G,R] -> normal [R,G,B].
    rgb = pixels[:, [2, 1, 0]]
    channels = rgb.astype(np.float32)
    maximum = channels.max(axis=1)
    minimum = channels.min(axis=1)
    spread = maximum - minimum

    # Black/white/gray are defined from absolute RGB brightness and spread.
    # These conditions use only the original 0-255 RGB channels.
    near_black = maximum < cfg.RGB_BLACK_MAX
    neutral = ((spread < cfg.RGB_NEUTRAL_SPREAD) |
               (spread <= maximum * cfg.RGB_NEUTRAL_RATIO))

    # A gray shirt may look slightly bluish after automatic white balance.
    # Check how much B exceeds G and G exceeds R, rather than treating any
    # pixel with B as the largest channel as a blue pixel. ALL THREE bounds
    # must hold; strong/pale blue with a larger channel gap remains blue.
    # We inspect the ORIGINAL R/G/B numbers, not HSV or an invented pixel value.
    red, green, blue = channels[:, 0], channels[:, 1], channels[:, 2]
    weak_blue_cast = (
        (blue >= green) & (green >= red) &
        (blue - red <= cfg.RGB_BLUE_GRAY_MAX_SPREAD) &
        (blue - green <= cfg.RGB_BLUE_GRAY_MAX_BG_DIFF) &
        (green - red <= cfg.RGB_BLUE_GRAY_MAX_GR_DIFF)
    )
    # ZR10 bench calibration: a known black shirt measured RGB (32,41,62).
    # Keep this correction restricted to dark pixels with a weak blue cast;
    # do not turn bright jeans or saturated dark colored fabric into black.
    dark_cast_black = (weak_blue_cast &
                       (channels.mean(axis=1) <= cfg.RGB_DARK_CAST_MEAN_MAX) &
                       (maximum <= cfg.RGB_DARK_CAST_CHANNEL_MAX))
    near_black = near_black | dark_cast_black
    neutral = neutral | weak_blue_cast
    near_white = neutral & (channels.mean(axis=1) >= cfg.RGB_WHITE_MIN)
    gray = neutral & ~near_white & ~near_black
    colored = ~(near_black | near_white | gray)

    # Match colored pixels by the *proportions* of their RGB channels.
    # Dividing by the largest channel makes a red shirt recognizable even in
    # darker lighting; no HSV conversion or average-blended garment color.
    # Brown/tan/orange can still be ambiguous under different illumination.
    labels = np.full(count, 'gray', dtype='<U12')
    labels[near_black] = 'black'
    labels[near_white] = 'white'
    labels[gray] = 'gray'
    refs = cfg.RGB_COLOR_REFERENCES
    if np.any(colored):
        values = channels[colored]
        scale = np.maximum(values.max(axis=1, keepdims=True), 1)
        normalized = values / scale
        templates = np.asarray([entry[1] for entry in refs], dtype=np.float32)
        templates /= np.maximum(templates.max(axis=1, keepdims=True), 1)
        # Squared Euclidean distance in normalized RGB coordinates.
        # Compute a [number of colored pixels, number of colors] matrix.
        distances = ((normalized[:, None, :] - templates[None, :, :]) ** 2).sum(axis=2)
        choices = np.argmin(distances, axis=1)
        labels[colored] = np.asarray([entry[0] for entry in refs])[choices]

    names, counts = np.unique(labels, return_counts=True)
    histogram = {str(name): int(n) for name, n in zip(names, counts)}
    best = str(names[int(np.argmax(counts))])
    fraction = float(histogram[best] / count)

    # Report real 0-255 RGB readings for the most common pixel class.
    # Median is robust to a few reflections, shadows and edge pixels.
    matching = rgb[labels == best]
    dominant_rgb = [int(round(float(x))) for x in np.median(matching, axis=0)]
    median_rgb = [int(round(float(x))) for x in np.median(rgb, axis=0)]
    return dict(color=best if fraction >= cfg.COLOR_MIN_DOMINANCE else 'unknown',
                fraction=round(fraction, 4), dominant_rgb=dominant_rgb,
                median_rgb=median_rgb, pixel_counts=histogram, pixels=count)


def classify_color(bgr_pixels):
    """Compatibility helper: return (named RGB color, agreeing pixel fraction)."""
    result = analyze_rgb_pixels(bgr_pixels)
    return result['color'], result['fraction']


def point_patch_region(point):
    """Make a small, clamped ROI around a point relative to a detection box."""
    u, v = point
    half = cfg.COLOR_POINT_PATCH_FRACTION / 2
    return (max(0.0, u - half), max(0.0, v - half),
            min(1.0, u + half), min(1.0, v + half))


def normalized_box_point(detection, x, y):
    """Convert a click to [0,1] coordinates following the tracked box."""
    if not (detection.x1 <= x < detection.x2 and
            detection.y1 <= y < detection.y2):
        return None
    width = max(1, detection.x2 - detection.x1)
    height = max(1, detection.y2 - detection.y1)
    return ((x - detection.x1) / width, (y - detection.y1) / height)


def article_pixels(frame, detection, region):
    """Get pixels from a garment/luggage ROI, intersected with an instance mask.

    A mask removes background, but YOLO's 'person' mask DOES NOT identify shirt
    vs pants. Regions are body-position heuristics and require field validation.
    """
    import cv2
    import numpy as np
    height, width = frame.shape[:2]
    left, top, right, bottom = region
    box_w, box_h = detection.x2 - detection.x1, detection.y2 - detection.y1
    x1 = max(0, min(width, int(detection.x1 + box_w * left)))
    x2 = max(0, min(width, int(detection.x1 + box_w * right)))
    y1 = max(0, min(height, int(detection.y1 + box_h * top)))
    y2 = max(0, min(height, int(detection.y1 + box_h * bottom)))
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 3), dtype=np.uint8), 'invalid_roi'
    crop = frame[y1:y2, x1:x2]
    # SegFormer produces a precise label for every pixel. Use that exact mask
    # rather than filling its outline, which would include skin/background
    # inside holes and worsen color recognition.
    exact = getattr(detection, 'pixel_mask', None)
    if exact is not None:
        exact = np.asarray(exact, dtype=np.uint8)
        expected = (detection.y2 - detection.y1, detection.x2 - detection.x1)
        if exact.shape != expected:
            return np.empty((0, 3), dtype=np.uint8), 'invalid_semantic_mask'
        oy, ox = y1 - detection.y1, x1 - detection.x1
        roi_mask = exact[oy:oy + (y2 - y1), ox:ox + (x2 - x1)]
        if roi_mask.shape != crop.shape[:2]:
            return np.empty((0, 3), dtype=np.uint8), 'invalid_semantic_mask'
        # Avoid edge pixels at clothing boundaries if the region is large.
        # Do not erode tiny distant garments into nothing.
        if min(roi_mask.shape) >= 14:
            eroded = cv2.erode(roi_mask, np.ones((3, 3), dtype=np.uint8),
                               iterations=1)
            if np.count_nonzero(eroded) >= cfg.COLOR_MIN_PIXELS:
                roi_mask = eroded
        return crop[roi_mask > 0], 'semantic_pixel_mask'
    if detection.polygon is None or len(detection.polygon) < 3:
        return crop.reshape(-1, 3), 'box_roi_no_mask'
    poly = np.asarray(detection.polygon, dtype=np.int32).copy()
    poly[:, 0] -= x1
    poly[:, 1] -= y1
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    # Erode border pixels: minimizes contaminated shirt/pants/background edges.
    if min(mask.shape) >= 9:
        mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return crop[mask > 0], 'instance_mask_and_body_roi'


def nearest_suitcase(person, detections):
    """Associate a suitcase only if near the selected person and unambiguous."""
    px, py = person.center
    height = max(1, person.y2 - person.y1)
    candidates = []
    for item in detections:
        if item.class_id != 28:
            continue
        sx, sy = item.center
        distance = math.hypot(sx - px, sy - py) / height
        if distance <= cfg.SUITCASE_MAX_PERSON_HEIGHTS:
            candidates.append((distance, item))
    candidates.sort(key=lambda pair: pair[0])
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[1][0] < max(0.01, candidates[0][0]) * cfg.SUITCASE_AMBIGUITY_RATIO:
        return None
    return candidates[0][1]


def measure_colors(frame, person, suitcase, sample_points=None, garment_masks=None):
    """Estimate the visible color of *separately selected* clothing articles.

    Priority for shirt/pants/hat:
      1. Operator's clicked patch (debug/bench mode only).
      2. Actual garment polygon from the optional trained clothes model.
      3. Small conservative body regions for shirt/pants ONLY when no
         garment model is installed, or fallback was explicitly enabled.

    Suitcase uses its own YOLO instance mask, never the mannequin's pixels.
    The actual RGB values come from the original decoded camera pixels.
    Unknown is better than labeling a different garment/background as fabric.
    """
    sample_points = sample_points or {}
    garment_masks = garment_masks or {}
    results = {}
    for name in ('shirt', 'pants', 'hat', 'suitcase'):
        target = suitcase if name == 'suitcase' else person
        if target is None:
            continue
        point = sample_points.get(name)
        if point is not None:
            region = point_patch_region(point)
            method_prefix = 'clicked_patch_'
        elif name in garment_masks and name != 'suitcase':
            target = garment_masks[name]
            region = (0.0, 0.0, 1.0, 1.0)
            method_prefix = 'garment_mask_'
        elif name == 'suitcase':
            region = (0.12, 0.12, 0.88, 0.88)
            method_prefix = 'suitcase_'
        elif name in ('shirt', 'pants') and (
                not cfg.GARMENT_MODEL_FILE or cfg.GARMENT_ALLOW_FALLBACK):
            region = cfg.SHIRT_REGION if name == 'shirt' else cfg.PANTS_REGION
            method_prefix = 'approx_body_zone_'
        else:
            # A hat must never be inferred from the person's head/hair.
            continue
        pixels, mask_method = article_pixels(frame, target, region)
        # Refuse automatic body-box colors if person segmentation is missing.
        # A clicked patch can still be analyzed because the operator picked it.
        if (mask_method == 'box_roi_no_mask' and point is None and
                method_prefix in ('approx_body_zone_', 'suitcase_')):
            continue
        analysis = analyze_rgb_pixels(pixels)
        analysis['method'] = method_prefix + mask_method
        results[name] = analysis
    return results


def export_article_rgb_csv(frame, detection, region, filename):
    """Optional audit file: one row per sampled pixel with EXACT (R,G,B).

    Uses the same crop/mask as automatic classification and does NOT modify
    camera tracking. Large high-resolution crops can produce large CSV files.
    """
    import csv
    pixels, method = article_pixels(frame, detection, region)
    with Path(filename).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('R', 'G', 'B'))
        for blue, green, red in pixels:
            writer.writerow((int(red), int(green), int(blue)))
    return len(pixels), method


class ColorHistory:
    """Combine several color readings to suppress lighting/glare changes."""

    def __init__(self):
        """Initialize per-article rolling color-vote history."""
        self.clear()

    def clear(self):
        """Clear color readings when the operator selects a different person."""
        self.readings = {name: deque(maxlen=cfg.COLOR_HISTORY)
                         for name in ('shirt', 'pants', 'hat', 'suitcase')}

    def add(self, new_readings):
        """Append this inference frame's valid per-article readings."""
        # Record missing observations as unknown so an old shirt/hat/suitcase
        # reading eventually expires when the item is no longer visible.
        for name in self.readings:
            value = new_readings.get(name, {'color': 'unknown', 'fraction': 0.0,
                                            'method': 'not_visible'})
            self.readings[name].append(value)

    def summary(self):
        """Return the most repeated color only after enough consistent samples."""
        report = {}
        for name, recent in self.readings.items():
            votes = Counter(item['color'] for item in recent if item['color'] != 'unknown')
            most_common = votes.most_common(1)
            if (not most_common or most_common[0][1] < cfg.COLOR_MIN_OBSERVATIONS
                    or most_common[0][1] / len(recent) < cfg.COLOR_VOTE_FRACTION):
                report[name] = dict(color='unknown', observations=len(recent),
                                    method='not_enough_consistent_frames')
                continue
            color, count = most_common[0]
            matching = [item for item in recent if item['color'] == color]
            rgb_values = [x['dominant_rgb'] for x in matching
                          if x.get('dominant_rgb') is not None]
            # Older unit tests use minimal readings without RGB; support those too.
            import numpy as np
            rgb = ([int(round(float(v))) for v in np.median(rgb_values, axis=0)]
                   if rgb_values else None)
            whole_region_values = [x['median_rgb'] for x in matching
                                   if x.get('median_rgb') is not None]
            median_rgb = ([int(round(float(v))) for v in np.median(whole_region_values, axis=0)]
                          if whole_region_values else None)
            report[name] = dict(color=color, observations=count,
                                dominant_rgb=rgb,
                                median_rgb=median_rgb,
                                pixel_agreement=round(sum(x['fraction'] for x in matching) / count, 3),
                                method=matching[-1]['method'],
                                pixels=matching[-1].get('pixels'),
                                pixel_counts=matching[-1].get('pixel_counts', {}))
        return report


class ColorWorker:
    """Analyze occasional frames on a separate worker (CPU or optional GPU)."""

    def __init__(self, device=cfg.DEVICE):
        """Start a low-rate color worker independent of camera control.

        Optional second GPU model is loaded only when GARMENT_MODEL_FILE is set.
        It runs on this worker, never blocking the gimbal-control loop.
        """
        self.parser = None
        if cfg.GARMENT_MODEL_FILE:
            self.parser = create_garment_parser(cfg.GARMENT_MODEL_FILE, device,
                                                cfg.GARMENT_IMAGE_SIZE,
                                                cfg.GARMENT_CONFIDENCE)
        self.condition = threading.Condition()
        self.pending = None
        self.latest = None
        self.serial = 0
        self.closed = False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def submit(self, frame, person, suitcase, selection_generation, sample_points=None):
        """Keep the newest analysis, tagged with its operator-selection generation."""
        with self.condition:
            self.pending = (frame, person, suitcase, selection_generation, dict(sample_points or {}))
            self.condition.notify()

    def snapshot(self):
        """Get the last completed color sample, once per serial number."""
        with self.condition:
            return self.serial, self.latest

    def _work(self):
        """Parse garments and classify RGB pixels without blocking the main loop."""
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    return
                frame, person, suitcase, selection_generation, sample_points = self.pending
                self.pending = None
            try:
                garment_masks = (self.parser.identify(frame, person)
                                 if self.parser is not None else {})
                colors = measure_colors(frame, person, suitcase, sample_points,
                                        garment_masks=garment_masks)
            except Exception as exc:
                print('COLOR warning:', exc, flush=True)
                colors = {}
            with self.condition:
                self.latest = (selection_generation, colors)
                self.serial += 1

    def close(self):
        """Request shutdown of the separate color-processing worker."""
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify()
        self.thread.join(timeout=2.0)


def iso_utc_now():
    """Create a timezone-explicit UTC timestamp for the draft JSON report."""
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def make_report(target_lock, history, last_person):
    """Build a REVIEW-REQUIRED draft, not the unpublished official SUAS schema."""
    data = history.summary()
    return {
        'schema_note': 'INTERNAL_DRAFT_NOT_OFFICIAL_SUAS_2027_SCHEMA',
        'generated_at_utc': iso_utc_now(),
        'status': 'requires_human_review',
        'identification': {
            # The model sees a person-shaped object; mission context says mannequin.
            # Detection alone cannot establish that it is a mannequin.
            'object': 'person_class_detection_mannequin_not_proven',
            'model_label': last_person.label if last_person is not None else None,
            'tracking_id': target_lock.target_id,
            'shirt_color': data['shirt']['color'],
            'shirt_rgb': data['shirt'].get('dominant_rgb'),
            'pants_color': data['pants']['color'],
            'pants_rgb': data['pants'].get('dominant_rgb'),
            'hat_color_optional': data['hat']['color'],
            'hat_rgb_optional': data['hat'].get('dominant_rgb'),
            'nearby_suitcase_color': data['suitcase']['color'],
            'suitcase_rgb': data['suitcase'].get('dominant_rgb'),
            'color_details': data,
            'last_person_box_pixels': (
                [last_person.x1, last_person.y1, last_person.x2, last_person.y2]
                if last_person is not None else None),
            'latitude': None,  # Requires flight-controller GPS + camera georeferencing.
            'longitude': None,
        },
        'warning': ('All reported RGB values are direct 0-255 camera pixel measurements. '
                    'Body-zone colors are approximate; proper garment parsing requires trained masks. '
                    'Check colors under representative lighting.'),
    }


def save_report(report, output_folder):
    """Atomically replace JSON to avoid partial files if the program stops."""
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / cfg.REPORT_FILENAME
    temporary = folder / (cfg.REPORT_FILENAME + '.tmp')
    with temporary.open('w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2)
        fh.write('\n')
    os.replace(str(temporary), str(target))
    return target


def normalize_pwm(value, reverse=False):
    """Map an MK32 RC PWM value to [-1,+1], with a neutral deadzone."""
    if value is None or value <= 0 or value == 65535:
        return 0.0
    error = float(value) - cfg.MK32_PWM_CENTER
    if abs(error) <= cfg.MK32_DEADZONE_PWM:
        return 0.0
    span = (cfg.MK32_PWM_HIGH - cfg.MK32_PWM_CENTER if error > 0 else
            cfg.MK32_PWM_CENTER - cfg.MK32_PWM_LOW)
    magnitude = max(0.0, min(1.0, (abs(error) - cfg.MK32_DEADZONE_PWM) /
                                   max(1.0, span - cfg.MK32_DEADZONE_PWM)))
    return magnitude * (1 if error > 0 else -1) * (-1 if reverse else 1)


class MK32Reader:
    """Read RC_CHANNELS from a FUTURE Cube MAVLink connection (never from RTSP).

    Does nothing until cfg.MK32_ENABLED=True AND a valid MAVLink path exists.
    To avoid unexpected motion at startup, all three controls must first be neutral.
    """

    def __init__(self, connection_string):
        """Connect to a future Cube telemetry stream and start RC receiver."""
        from pymavlink import mavutil
        self.connection = mavutil.mavlink_connection(connection_string)
        self.channels = {}
        self.last_received = 0.0
        self.armed = False
        self.error = None
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def _work(self):
        """Receive RC channels in the background; do not change Cube parameters."""
        while not self.done.is_set():
            try:
                message = self.connection.recv_match(type='RC_CHANNELS', blocking=True, timeout=0.1)
                if message is None:
                    continue
                numbers = (cfg.MK32_YAW_CHANNEL, cfg.MK32_PITCH_CHANNEL, cfg.MK32_ZOOM_CHANNEL)
                values = {n: getattr(message, 'chan%d_raw' % n, None) for n in numbers}
                # Reject invalid telemetry so the camera never moves on 0/65535.
                if any(v is None or v <= 0 or v == 65535 for v in values.values()):
                    continue
                with self.lock:
                    self.channels = values
                    self.last_received = time.monotonic()
                    if not self.armed and all(normalize_pwm(v) == 0 for v in values.values()):
                        self.armed = True
                        print('MK32: neutral seen; controls enabled', flush=True)
            except Exception as exc:
                self.error = str(exc)
                print('MK32 telemetry warning:', exc, flush=True)
                return

    def values(self, now):
        """Return fresh normalized yaw/pitch/zoom, else None and disarm on loss."""
        with self.lock:
            if now - self.last_received > cfg.MK32_INPUT_TIMEOUT:
                self.armed = False
                return None
            if not self.armed:
                return None
            values = self.channels.copy()
        return (
            normalize_pwm(values[cfg.MK32_YAW_CHANNEL], cfg.MK32_REVERSE_YAW),
            normalize_pwm(values[cfg.MK32_PITCH_CHANNEL], cfg.MK32_REVERSE_PITCH),
            normalize_pwm(values[cfg.MK32_ZOOM_CHANNEL], cfg.MK32_REVERSE_ZOOM),
        )

    def close(self):
        """Stop reading and close the MAVLink connection."""
        self.done.set()
        self.thread.join(timeout=1.0)
        self.connection.close()


def open_video(source):
    """Open a local test video or ZR10 low-latency GStreamer RTSP pipeline."""
    import cv2
    if source is not None:
        return cv2.VideoCapture(source)
    codec = cfg.VIDEO_CODEC.lower()
    if codec not in ('h264', 'h265'):
        raise ValueError("VIDEO_CODEC must be 'h264' or 'h265'")
    depay = 'rtph265depay ! h265parse' if codec == 'h265' else 'rtph264depay ! h264parse'
    pipe = (
        'rtspsrc location=rtsp://%s:8554/main.264 protocols=tcp latency=%d ! '
        '%s ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! '
        'videoconvert ! video/x-raw,format=BGR ! '
        'appsink max-buffers=1 drop=true sync=false'
    ) % (cfg.CAMERA_IP, cfg.RTSP_LATENCY_MS, depay)
    return cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)


def validate_settings():
    """Fail early on settings that could crash, drift, or create wrong RC mappings."""
    if cfg.IMAGE_SIZE < 32 or cfg.IMAGE_SIZE % 32:
        raise ValueError('IMAGE_SIZE must be a multiple of 32 (at least 32)')
    if not (0 < cfg.DETECTION_FLOOR < cfg.HOLD_CONFIDENCE <= cfg.ACQUIRE_CONFIDENCE <= 1):
        raise ValueError('Expected DETECTION_FLOOR < HOLD_CONFIDENCE <= ACQUIRE_CONFIDENCE <= 1')
    if not (0 < cfg.AUTO_MIN_SPEED <= cfg.AUTO_MAX_SPEED <= 100):
        raise ValueError('Automatic gimbal speeds must be between 1 and 100')
    if not 0 < cfg.CONTROL_INTERVAL <= 1 or not 0 < cfg.CONTROL_PULSE <= 1:
        raise ValueError('Gimbal timing must be 0..1 seconds')
    if not 0 < cfg.ZOOM_TARGET_FILL < 1 or not 0 <= cfg.ZOOM_HYSTERESIS < 0.2:
        raise ValueError('Invalid zoom framing/hysteresis')
    if not 0 < cfg.COLOR_POINT_PATCH_FRACTION <= 0.5:
        raise ValueError('COLOR_POINT_PATCH_FRACTION must be in (0, 0.5]')
    if not 0 < cfg.COLOR_MIN_DOMINANCE <= 1:
        raise ValueError('COLOR_MIN_DOMINANCE must be in (0, 1]')
    if not 0 <= cfg.RGB_BLACK_MAX < cfg.RGB_WHITE_MIN <= 255:
        raise ValueError('Invalid RGB black/white thresholds')
    if not 0 <= cfg.RGB_NEUTRAL_SPREAD <= 255 or not 0 <= cfg.RGB_NEUTRAL_RATIO <= 1:
        raise ValueError('Invalid RGB neutral thresholds')
    if not (0 <= cfg.RGB_BLUE_GRAY_MAX_BG_DIFF <= cfg.RGB_BLUE_GRAY_MAX_SPREAD <= 255
            and 0 <= cfg.RGB_BLUE_GRAY_MAX_GR_DIFF <= cfg.RGB_BLUE_GRAY_MAX_SPREAD):
        raise ValueError('Invalid blue-tinted gray RGB thresholds')
    if not 0 <= cfg.RGB_DARK_CAST_MEAN_MAX <= cfg.RGB_DARK_CAST_CHANNEL_MAX <= 255:
        raise ValueError('Invalid dark blue-cast black thresholds')
    names = [name for name, rgb in cfg.RGB_COLOR_REFERENCES]
    if not names or any(
            not name or len(rgb) != 3 or any(not 0 <= value <= 255 for value in rgb)
            for name, rgb in cfg.RGB_COLOR_REFERENCES):
        raise ValueError('Invalid RGB_COLOR_REFERENCES')
    if not 0.0 < cfg.GARMENT_CONFIDENCE <= 1.0:
        raise ValueError('GARMENT_CONFIDENCE must be in (0,1]')
    if cfg.GARMENT_IMAGE_SIZE < 32 or cfg.GARMENT_IMAGE_SIZE % 32:
        raise ValueError('GARMENT_IMAGE_SIZE must be >=32 and a multiple of 32')
    if cfg.COLOR_HISTORY < cfg.COLOR_MIN_OBSERVATIONS or cfg.COLOR_MIN_OBSERVATIONS < 1:
        raise ValueError('COLOR_HISTORY must be >= COLOR_MIN_OBSERVATIONS')
    for name, region in (('SHIRT_REGION', cfg.SHIRT_REGION), ('PANTS_REGION', cfg.PANTS_REGION)):
        x1, y1, x2, y2 = region
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError('Invalid ' + name)
    channels = (cfg.MK32_YAW_CHANNEL, cfg.MK32_PITCH_CHANNEL, cfg.MK32_ZOOM_CHANNEL)
    if len(set(channels)) != 3 or any(not 1 <= n <= 18 for n in channels):
        raise ValueError('MK32 channels must be 3 different valid MAVLink channel numbers')
    if not cfg.MK32_PWM_LOW < cfg.MK32_PWM_CENTER < cfg.MK32_PWM_HIGH:
        raise ValueError('Invalid MK32 PWM min/center/max')


def main():
    """Coordinate video, target lock, auto/manual movement, and color reporting."""
    import cv2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', help='Local video file for offline testing; requires --dry-run')
    parser.add_argument('--dry-run', action='store_true', help='No SIYI UDP commands (safe video test)')
    parser.add_argument('--model', default=cfg.MODEL_FILE, help='YOLO detection or segmentation weights')
    parser.add_argument('--task', choices=('auto', 'detect', 'segment'), default='auto',
                        help='Set detect/segment only if model auto-detection fails (e.g. some engines)')
    parser.add_argument('--device', default=cfg.DEVICE, help='CUDA 0 (Jetson) or cpu (offline)')
    parser.add_argument('--reid', action='store_true', default=cfg.REID_ENABLED,
                        help='Enable slower appearance re-identification in BoT-SORT')
    parser.add_argument('--mavlink', default=cfg.MAVLINK_CONNECTION,
                        help='Cube MAVLink connection string; requires enabling in suas_settings.py')
    args = parser.parse_args()
    validate_settings()
    if args.source and not args.dry_run:
        parser.error('--source VIDEO_FILE requires --dry-run (do not steer from playback)')

    from ultralytics import YOLO
    if args.device != 'cpu':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Try --device cpu with --dry-run test video.')
    print('Loading model:', args.model, '| device:', args.device, flush=True)
    print('Mannequin detection must be verified on real footage; pretrained models are not guaranteed.', flush=True)
    print('Garment analysis:', 'segmentation weights ' + cfg.GARMENT_MODEL_FILE if cfg.GARMENT_MODEL_FILE else 'APPROXIMATE body zones; hat unknown unless manually sampled', flush=True)
    model = YOLO(args.model) if args.task == 'auto' else YOLO(args.model, task=args.task)
    track_cfg = make_tracker_yaml(args.reid)
    camera = ZR10(cfg.CAMERA_IP, dry_run=args.dry_run)
    reader = None
    cap = None
    vision = None
    colors = None
    window = 'SUAS 2027 | ZR10 YOLO + BoT-SORT'
    try:
        if cfg.MK32_ENABLED:
            reader = MK32Reader(args.mavlink)
        cap = open_video(args.source)
        if not cap.isOpened():
            raise RuntimeError('Cannot open video. Check ZR10 IP, RTSP port 8554 and VIDEO_CODEC.')
        vision = VisionWorker(model, track_cfg, args.device)
        colors = ColorWorker(device=args.device)
        target = TargetLock()
        pitch_filter = PitchFilter()
        history = ColorHistory()
        auto_enabled = True
        detection_enabled = True
        latest_stamp = 0.0
        latest_color_serial = 0
        last_axis_command = 0.0
        last_zoom_command = 0.0
        last_rc_command = 0.0
        manual_axis_until = 0.0
        manual_zoom_until = 0.0
        rc_axes_active = False
        rc_zoom_active = False
        rc_was_active = False
        rc_needs_neutral = reader is not None
        clicks = []
        color_click_mode = None  # 1/2/3/4 + click: shirt/pants/suitcase/hat patch.
        sample_points = {}      # Article -> relative sample point on the tracked box.
        suitcase_id = None      # Optional explicitly selected suitcase tracking ID.
        color_revision = 0      # Reject in-flight color samples after a change.
        cursor_position = [None, None]
        window_frame = None
        latest_detections = []
        latest_target = None
        last_saved = None
        last_sampled_color_frame = None  # Cached SAME image used for article color ROI.
        last_sampled_detections = []
        last_sampled_generation = None
        output_dir = Path(cfg.OUTPUT_DIRECTORY)
        output_dir.mkdir(parents=True, exist_ok=True)

        def mouse_callback(event, x, y, flags, userdata):
            """Only enqueue a click. Main thread handles target selection safely."""
            if event == cv2.EVENT_MOUSEMOVE:
                cursor_position[:] = [x, y]
            elif event == cv2.EVENT_LBUTTONDOWN:
                clicks.append((x, y))

        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, mouse_callback)
        print('CLICK person | 1 shirt, 2 pants, 3 suitcase, 4 hat + click sample | 0 clear', flush=True)
        print('MK32:', 'enabled (must receive Cube MAVLink)' if cfg.MK32_ENABLED else
              'disabled until the Cube is connected', flush=True)
        while True:
            ok, raw = cap.read()
            if not ok:
                if args.source:
                    print('End of offline video.', flush=True)
                    break
                raise RuntimeError('Live video stopped. Check ZR10 link and RTSP stream.')
            height, width = raw.shape[:2]
            width_new = cfg.VIDEO_WIDTH
            frame = cv2.resize(raw, (width_new, round(height * width_new / width)))
            height, width = frame.shape[:2]
            now = time.monotonic()
            window_frame = frame.copy()     # Save unannotated evidence, not overlays.
            if detection_enabled:
                vision.submit(frame)
            result, worker_error = vision.snapshot()
            if worker_error:
                raise RuntimeError('YOLO worker failed:\n' + worker_error)
            fresh = (detection_enabled and result.timestamp > latest_stamp and
                     now - result.timestamp <= cfg.MAX_RESULT_AGE)
            stale = (not detection_enabled or not result.timestamp or
                     now - result.timestamp > cfg.MAX_RESULT_AGE)
            if fresh:
                latest_stamp = result.timestamp
                latest_detections = result.detections
                # Keep validating the selected target for color reporting even
                # when the operator temporarily disables automatic gimbal motion.
                latest_target = target.update(result.detections, now)
                # Use EXACT SAME camera image and corresponding detection mask for color.
                if result.color_frame is not None and target.qualified and not target.expired:
                    person_for_color = next((d for d in result.detections
                                             if d.class_id == 0 and d.track_id == target.target_id), None)
                    if person_for_color is not None and person_for_color.confidence >= cfg.HOLD_CONFIDENCE:
                        if suitcase_id is not None:
                            suitcase = next((d for d in result.detections
                                             if d.class_id == 28 and d.track_id == suitcase_id), None)
                        else:
                            suitcase = nearest_suitcase(person_for_color, result.detections)
                        last_sampled_color_frame = result.color_frame
                        last_sampled_detections = result.detections
                        last_sampled_generation = (target.generation, color_revision)
                        colors.submit(result.color_frame, person_for_color, suitcase,
                                      last_sampled_generation, sample_points)
            elif stale and target.target_id is not None:
                target.mark_missing(now)
                latest_target = None

            # Normal click locks a person. 1/2/3/4 + click instead calibrates
            # a clean RGB sample patch which follows the tracked object.
            if clicks:
                click_x, click_y = clicks[-1]
                clicks.clear()
                if color_click_mode is not None:
                    article = color_click_mode
                    if stale or target.target_id is None:
                        print('COLOR: lock a person and wait for fresh detection first', flush=True)
                    else:
                        detections = result.detections
                        if article == 'suitcase':
                            selected = next((d for d in detections if d.class_id == 28 and
                                             d.track_id is not None and
                                             normalized_box_point(d, click_x, click_y) is not None), None)
                        else:
                            selected = next((d for d in detections if d.class_id == 0 and
                                             d.track_id == target.target_id and
                                             normalized_box_point(d, click_x, click_y) is not None), None)
                        if selected is None:
                            print('COLOR: click INSIDE the selected person or a tracked suitcase', flush=True)
                        else:
                            sample_points[article] = normalized_box_point(selected, click_x, click_y)
                            if article == 'suitcase':
                                suitcase_id = selected.track_id
                            color_revision += 1
                            history.clear()
                            latest_color_serial = colors.snapshot()[0]
                            r, g, b = (int(v) for v in window_frame[click_y, click_x, ::-1])
                            print(f'COLOR {article}: raw clicked pixel RGB=({r},{g},{b}); '
                                  'sampling nearby garment pixels on next frame', flush=True)
                            color_click_mode = None
                else:
                    candidate = (pick_clicked_person(result.detections, click_x, click_y)
                                 if not stale else None)
                    if candidate is not None:
                        camera.stop_all()
                        pitch_filter.reset()
                        if target.select(candidate, now):
                            history.clear()
                            sample_points.clear()
                            suitcase_id = None
                            color_revision += 1
                            latest_color_serial = colors.snapshot()[0]
                            latest_target = None
                            auto_enabled = True
                            print('AUTO: enabled for clicked person only', flush=True)
                    else:
                        print('CLICK: no fresh tracked person at that position', flush=True)

            color_serial, color_sample = colors.snapshot()
            if color_serial > latest_color_serial:
                latest_color_serial = color_serial
                if color_sample is not None and target.target_id is not None:
                    selection_generation, color_reading = color_sample
                    if selection_generation == (target.generation, color_revision) and color_reading:
                        history.add(color_reading)
                        last_saved = save_report(make_report(target, history, target.last_box), output_dir)

            # Manual controls are optional. We do not infer RC channels over RTSP.
            rc_values = reader.values(now) if reader is not None else None
            if reader is not None:
                if rc_values is None:
                    if rc_was_active or rc_axes_active or rc_zoom_active:
                        camera.stop_axes()
                        camera.stop_zoom()
                        rc_axes_active = False
                        rc_zoom_active = False
                        rc_needs_neutral = True  # Do not automatically retake control.
                    rc_was_active = False
                else:
                    yaw_input, pitch_input, zoom_input = rc_values
                    neutral = not (yaw_input or pitch_input or zoom_input)
                    if rc_needs_neutral and neutral:
                        rc_needs_neutral = False
                        print('MK32: neutral confirmed after signal loss', flush=True)
                    if not rc_needs_neutral:
                        has_axes = bool(yaw_input or pitch_input)
                        has_zoom = bool(zoom_input)
                        if has_axes:
                            manual_axis_until = now + cfg.MK32_RESUME_DELAY
                            if now - last_rc_command >= cfg.MK32_UPDATE_INTERVAL:
                                camera.move(round(yaw_input * cfg.MK32_MAX_YAW_SPEED),
                                            round(pitch_input * cfg.MK32_MAX_PITCH_SPEED),
                                            max(cfg.CONTROL_PULSE, cfg.MK32_UPDATE_INTERVAL * 1.2))
                                last_rc_command = now
                            rc_axes_active = True
                        elif rc_axes_active:
                            camera.stop_axes()
                            rc_axes_active = False
                        if has_zoom:
                            manual_zoom_until = now + cfg.MK32_RESUME_DELAY
                            if now - last_zoom_command >= cfg.MK32_UPDATE_INTERVAL:
                                camera.set_zoom(1 if zoom_input > 0 else -1,
                                                cfg.MK32_ZOOM_PULSE)
                                last_zoom_command = now
                            rc_zoom_active = True
                        elif rc_zoom_active:
                            camera.stop_zoom()
                            rc_zoom_active = False
                        rc_was_active = has_axes or has_zoom

            # Do NOT stop between ordinary display frames. Only stale data/actual
            # disappearance stops camera; finite motion pulses end in the watchdog.
            target_valid = (auto_enabled and target.target_id is not None and
                            target.qualified and not target.expired and
                            target.missing_since is None and not stale)
            if not target_valid:
                # In MANUAL keyboard mode let each brief key pulse finish naturally.
                # On actual lost/stale auto-target data, stop any unsupervised motion.
                if auto_enabled and not rc_axes_active:
                    camera.stop_axes()
                if auto_enabled and not rc_zoom_active and now >= manual_zoom_until:
                    camera.stop_zoom()
                pitch_filter.reset()
            elif fresh and latest_target is not None:
                if now >= manual_axis_until and not rc_axes_active and not rc_needs_neutral:
                    if now - last_axis_command >= cfg.CONTROL_INTERVAL:
                        yaw, pitch, dx, dy = auto_axis_command(latest_target, width, height,
                                                               pitch_filter, now)
                        camera.move(yaw, pitch, cfg.CONTROL_PULSE)
                        last_axis_command = now
                else:
                    pitch_filter.reset()
                    cx, cy = latest_target.center
                    dx = (cx - width / 2) / (width / 2)
                    dy = (cy - height / 2) / (height / 2)
                if now >= manual_zoom_until and not rc_zoom_active and not rc_needs_neutral:
                    if now - last_zoom_command >= cfg.ZOOM_INTERVAL:
                        direction = auto_zoom_direction(latest_target, width, height, dx, dy)
                        if direction:
                            camera.set_zoom(direction, cfg.ZOOM_PULSE)
                            last_zoom_command = now

            # Overlay is diagnostic only; inference always sees the unmodified frame.
            if not stale:
                for det in result.detections:
                    selected = (target.target_id is not None and det.class_id == 0 and
                                det.track_id == target.target_id)
                    color = (0, 255, 0) if selected else (0, 200, 255)
                    cv2.rectangle(frame, (det.x1, det.y1), (det.x2, det.y2), color, 2)
                    track_text = '?' if det.track_id is None else str(det.track_id)
                    label = '%s ID:%s %.2f' % (det.label, track_text, det.confidence)
                    if selected:
                        label += ' SELECTED'
                        # Draw approximate shirt and pants ROIs for team calibration.
                        # The real color computation uses the unmodified inference frame.
                        if cfg.DRAW_COLOR_REGIONS:
                            for item_name, region, region_color in (
                                ('shirt', cfg.SHIRT_REGION, (255, 100, 0)),
                                ('pants', cfg.PANTS_REGION, (255, 0, 255)),
                            ):
                                x1 = int(det.x1 + (det.x2 - det.x1) * region[0])
                                y1 = int(det.y1 + (det.y2 - det.y1) * region[1])
                                x2 = int(det.x1 + (det.x2 - det.x1) * region[2])
                                y2 = int(det.y1 + (det.y2 - det.y1) * region[3])
                                cv2.rectangle(frame, (x1, y1), (x2, y2), region_color, 1)
                                cv2.putText(frame, item_name, (x1, max(12, y1 - 3)),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, region_color, 1)
                    if selected:
                        for article in ('shirt', 'pants', 'hat'):
                            point = sample_points.get(article)
                            if point:
                                px = int(det.x1 + (det.x2 - det.x1) * point[0])
                                py = int(det.y1 + (det.y2 - det.y1) * point[1])
                                cv2.drawMarker(frame, (px, py), (0, 255, 255),
                                               cv2.MARKER_CROSS, 14, 2)
                    elif det.class_id == 28 and det.track_id == suitcase_id:
                        point = sample_points.get('suitcase')
                        if point:
                            px = int(det.x1 + (det.x2 - det.x1) * point[0])
                            py = int(det.y1 + (det.y2 - det.y1) * point[1])
                            cv2.drawMarker(frame, (px, py), (0, 255, 255),
                                           cv2.MARKER_CROSS, 14, 2)
                    cv2.putText(frame, label, (det.x1, max(75, det.y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
            summaries = history.summary()
            def show_color(article):
                data = summaries[article]
                rgb = data.get('dominant_rgb')
                value = ('%d,%d,%d' % tuple(rgb)) if rgb is not None else '---'
                # Show whether we used the automatic rectangle or a user-clicked
                # clean patch. The RGB values are camera measurements, not palette
                # references. Hover over the garment to see an exact pixel RGB.
                method = data.get('method', '')
                source = ('POINT' if method.startswith('clicked_') else
                          'MASK' if method.startswith(('garment_mask_', 'suitcase_')) else
                          'APPROX' if method.startswith('approx_body_zone_') else '---')
                return '%s %s: %s RGB(%s)' % (
                    article.title(), source, data['color'], value)
            color_lines = [show_color(a) for a in ('shirt', 'pants', 'hat', 'suitcase')]
            cv2.putText(frame, 'CLICK person | 1 shirt 2 pants 3 suitcase 4 hat -> CLICK | 0 reset',
                        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
            cv2.putText(frame, 'WASD/arrows pitch+yaw | +/- zoom | F focus | C center',
                        (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
            for index, line in enumerate(color_lines):
                cv2.putText(frame, line, (12, height - 120 + index * 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)
            mx, my = cursor_position
            if mx is not None and 0 <= mx < width and 0 <= my < height:
                r, g, b = (int(v) for v in window_frame[my, mx, ::-1])
                cv2.putText(frame, f'Pixel ({mx},{my}) RGB({r},{g},{b})',
                            (12, height - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 255, 0), 1)
            if color_click_mode:
                cv2.putText(frame, 'CLICK CLEAN ' + color_click_mode.upper() + ' AREA',
                            (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            status = target.status(now) if auto_enabled else 'MANUAL KEYBOARD MODE'
            if stale:
                status = status + ' / NO FRESH INFERENCE'
            cv2.putText(frame, '%s | YOLO %.1f FPS%s' % (
                status, result.fps, ' | DRY RUN' if args.dry_run else ''),
                (12, height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1)
            cv2.imshow(window, frame)
            key = cv2.waitKeyEx(1)
            if key != -1 and (key & 0xffff) < 128:
                key &= 0xffff
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('t'), ord('T')):
                auto_enabled = not auto_enabled
                camera.stop_all()
                pitch_filter.reset()
                print('AUTO:', 'ON' if auto_enabled else 'OFF', flush=True)
            elif key in (ord('r'), ord('R')):
                target.clear()
                history.clear()
                sample_points.clear()
                suitcase_id = None
                color_revision += 1
                color_click_mode = None
                camera.stop_all()
                print('TARGET: selection cleared', flush=True)
            elif key in (ord('y'), ord('Y')):
                detection_enabled = not detection_enabled
                camera.stop_all()
                print('YOLO:', 'ON' if detection_enabled else 'OFF', flush=True)
            elif key in KEY_DIRECTIONS:
                auto_enabled = False
                yaw_sign, pitch_sign = KEY_DIRECTIONS[key]
                camera.move(yaw_sign * cfg.MK32_MAX_YAW_SPEED,
                            pitch_sign * cfg.MK32_MAX_PITCH_SPEED, 0.18)
            elif key == 32:  # Space
                auto_enabled = False
                camera.stop_all()
            elif key == ord('c'):
                auto_enabled = False
                camera.center()
            elif key in (ord('+'), ord('='), 65451):
                manual_zoom_until = now + cfg.MK32_RESUME_DELAY
                camera.set_zoom(1, cfg.ZOOM_PULSE)
            elif key in (ord('-'), ord('_'), 65453):
                manual_zoom_until = now + cfg.MK32_RESUME_DELAY
                camera.set_zoom(-1, cfg.ZOOM_PULSE)
            elif key in (ord('f'), ord('F')):
                camera.autofocus()
            elif key == ord('['):
                camera.focus(-1)
            elif key == ord(']'):
                camera.focus(1)
            elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
                color_click_mode = {'1': 'shirt', '2': 'pants', '3': 'suitcase', '4': 'hat'}[chr(key)]
                print('COLOR: click a clean', color_click_mode, 'pixel patch', flush=True)
            elif key == ord('0'):
                color_click_mode = None
                sample_points.clear()
                suitcase_id = None
                color_revision += 1
                history.clear()
                latest_color_serial = colors.snapshot()[0]
                print('COLOR: cleared clicked sampling points; using automatic ROIs', flush=True)
            elif key in (ord('p'), ord('P')):
                report = make_report(target, history, target.last_box)
                last_saved = save_report(report, output_dir)
                path = output_dir / ('evidence_%d.jpg' % round(time.time() * 1000))
                cv2.imwrite(str(path), window_frame)
                print('SAVED:', path, 'and', last_saved, flush=True)
                if cfg.RGB_EXPORT_CSV_ON_SAVE:
                    # Keep the exact original image + masks from one inference.
                    raw_color_frame = (last_sampled_color_frame if
                                       last_sampled_generation ==
                                       (target.generation, color_revision) else None)
                    sample_detections = (last_sampled_detections if
                                         raw_color_frame is not None else [])
                    person = next((d for d in sample_detections if
                                   d.class_id == 0 and d.track_id == target.target_id), None)
                    if raw_color_frame is None or person is None:
                        print('RGB CSV: no sampled frame/person ready; wait and press P again',
                              flush=True)
                    else:
                        suitcase = (next((d for d in sample_detections if
                                          d.class_id == 28 and d.track_id == suitcase_id), None)
                                    if suitcase_id is not None else
                                    nearest_suitcase(person, sample_detections))
                        for article, det, default in (
                            ('shirt', person, cfg.SHIRT_REGION),
                            ('pants', person, cfg.PANTS_REGION),
                            ('suitcase', suitcase, (0.12, 0.12, 0.88, 0.88)),
                        ):
                            if det is None:
                                continue
                            point = sample_points.get(article)
                            region = point_patch_region(point) if point is not None else default
                            csv_file = output_dir / (f'rgb_{article}_{int(time.time() * 1000)}.csv')
                            count, _ = export_article_rgb_csv(raw_color_frame, det, region,
                                                              csv_file)
                            print(f'RGB CSV: {article}: {count} pixels -> {csv_file}', flush=True)
    finally:
        camera.close()
        if reader is not None:
            reader.close()
        if vision is not None:
            vision.close()
        if colors is not None:
            colors.close()
        if cap is not None:
            cap.release()
        import cv2
        cv2.destroyAllWindows()
        try:
            Path(track_cfg).unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error))
