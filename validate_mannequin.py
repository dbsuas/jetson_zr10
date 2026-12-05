#!/usr/bin/env python3
"""Validate 'mannequin as person' detection on a REAL mannequin-only test clip.

Run: python3 validate_mannequin.py --video mannequin_test.mp4
Optional: --model best.pt --device 0 --minimum 0.95

This is a DETECTION test, not a tracker, and it never moves the ZR10.
Samples frames throughout the clip, saves annotated sample frames, and reports the
fraction containing a person/mannequin detection. Inspect saved images: other
humans in the frame can make a hit-rate appear artificially high.
"""

import argparse
from pathlib import Path

import suas_settings as cfg
from suas_zr10 import model_class_roles


def run_test(video, model_path, device, minimum, sample_every, output):
    """Run the same person/mannequin label mapping used by the main program."""
    import cv2
    from ultralytics import YOLO

    model = YOLO(model_path)
    roles = model_class_roles(model.names)
    person_classes = [number for number, role in roles.items() if role == 0]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError('Cannot open test video: %s' % video)
    output.mkdir(parents=True, exist_ok=True)
    samples = 0
    detected = 0
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % sample_every:
                index += 1
                continue
            index += 1
            result = model.predict(frame, device=device, imgsz=cfg.IMAGE_SIZE,
                                   conf=cfg.DETECTION_FLOOR,
                                   classes=person_classes, verbose=False)[0]
            boxes = result.boxes
            found = boxes is not None and len(boxes) > 0
            detected += int(found)
            samples += 1
            if found:
                for coords in boxes.xyxy.cpu().tolist():
                    x1, y1, x2, y2 = map(int, coords)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, 'PERSON/MANNEQUIN ' + ('DETECTED' if found else 'MISSING'),
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if found else (0, 0, 255), 2)
            cv2.imwrite(str(output / ('frame_%05d.jpg' % index)), frame)
    finally:
        cap.release()
    if not samples:
        raise RuntimeError('No frames decoded from test video.')
    hit_rate = detected / samples
    print('Mannequin detection check: %d/%d sampled frames (%.1f%%)' %
          (detected, samples, 100 * hit_rate), flush=True)
    print('Annotated frames:', output, flush=True)
    passed = hit_rate >= minimum
    print('RATE GATE:', 'PASS' if passed else 'FAIL', '(minimum %.0f%%)' % (minimum * 100))
    print('Manual review is REQUIRED. This test does not prove detections were the mannequin.')
    return passed


def main():
    """Read validation options; exit nonzero when the rate criterion fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, help='Recorded clip containing the actual mannequin')
    parser.add_argument('--model', default=cfg.MODEL_FILE, help='YOLO weights to validate')
    parser.add_argument('--device', default=cfg.DEVICE, help='GPU 0 on Jetson or cpu elsewhere')
    parser.add_argument('--minimum', type=float, default=0.95, help='Required detection rate (0..1)')
    parser.add_argument('--sample-every', type=int, default=20, help='Sample every N video frames')
    parser.add_argument('--output', default='mannequin_check', help='Folder for annotated frames')
    args = parser.parse_args()
    if not 0 < args.minimum <= 1 or args.sample_every < 1:
        parser.error('minimum must be 0..1 and sample-every must be >= 1')
    if not run_test(Path(args.video), args.model, args.device, args.minimum,
                    args.sample_every, Path(args.output)):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
