#!/usr/bin/env python3
"""Check the actual SegFormer garment masks on a still image, without a ZR10.

Examples:
  python3 inspect_garments.py --image test_photo.jpg --device 0
  python3 inspect_garments.py --image group_photo.jpg --box 30 10 210 450 --device cpu

This does NOT control any hardware. It produces shirt/pants/hat mask images,
an overlay JPG, and JSON color readings for inspection by the SUAS team.
"""
import argparse
import json
from pathlib import Path

import suas_settings as cfg
from garment_parser import create_garment_parser
from suas_zr10 import Detection, measure_colors


def run():
    """Load a photo, parse garments, save masks, and report measured RGB."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, help='Photo containing a visible person/mannequin')
    parser.add_argument('--box', type=int, nargs=4, metavar=('X1', 'Y1', 'X2', 'Y2'),
                        help='Optional person bounding box (otherwise assumes photo is person crop)')
    parser.add_argument('--device', default=cfg.DEVICE, help='0 for Jetson CUDA, cpu for CPU')
    parser.add_argument('--output', default='garment_check', help='Folder for mask inspection images')
    args = parser.parse_args()
    if not cfg.GARMENT_MODEL_FILE:
        parser.error('Set GARMENT_MODEL_FILE in suas_settings.py first')

    import cv2
    import numpy as np
    image = cv2.imread(args.image)
    if image is None:
        parser.error('Cannot read photo: ' + args.image)
    height, width = image.shape[:2]
    x1, y1, x2, y2 = args.box or [0, 0, width, height]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        parser.error('Person --box must be inside the image')

    person = Detection(x1, y1, x2, y2, 0, 'person', 1.0, 1)
    garment_parser = create_garment_parser(cfg.GARMENT_MODEL_FILE, args.device,
                                          cfg.GARMENT_IMAGE_SIZE, cfg.GARMENT_CONFIDENCE)
    masks = garment_parser.identify(image, person)
    results = measure_colors(image, person, None, garment_masks=masks)
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=True)
    color_bgr = {'shirt': (60, 220, 60), 'pants': (240, 110, 60), 'hat': (80, 80, 255)}
    # Produce masks showing precisely which decoded image pixels were measured.
    overlay = image.copy()
    for role in ('shirt', 'pants', 'hat'):
        piece = masks.get(role)
        if piece is None:
            print(role.upper(), 'UNKNOWN: no valid garment mask')
            continue
        full = np.zeros((height, width), dtype=np.uint8)
        if piece.pixel_mask is not None:
            full[piece.y1:piece.y2, piece.x1:piece.x2] = piece.pixel_mask * 255
        else:
            cv2.fillPoly(full, [np.asarray(piece.polygon, np.int32)], 255)
        cv2.imwrite(str(directory / (role + '_mask.png')), full)
        overlay[full > 0] = color_bgr[role]
        reading = results.get(role, {})
        print(role.upper(), reading.get('color', 'unknown'),
              'RGB', reading.get('dominant_rgb'),
              'pixels', reading.get('pixels'))
    blended = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
    cv2.imwrite(str(directory / 'garment_overlay.jpg'), blended)
    (directory / 'garment_results.json').write_text(
        json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print('Saved masks and results to:', directory.resolve())


if __name__ == '__main__':
    run()
