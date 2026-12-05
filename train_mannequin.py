#!/usr/bin/env python3
"""OPTIONAL: Fine-tune mannequin/person + suitcase segmentation weights.

Example (GPU workstation or supported Jetson CUDA environment):
    python3 train_mannequin.py --dataset data/mannequin/dataset.yaml

You must label real images FIRST. Default class names in dataset.yaml should
be `person` and `suitcase` (or `mannequin` and `suitcase`). A YOLO instance-
segmentation dataset requires polygon labels. After training, copy
runs/mannequin/best/weights/best.pt into the project and set MODEL_FILE.
"""

import argparse
from pathlib import Path


def main():
    """Train a YOLO segmentation model using an explicitly supplied dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, help='Ultralytics dataset.yaml')
    parser.add_argument('--base-model', default='yolo11n-seg.pt', help='Starting YOLO segmentation weights')
    parser.add_argument('--epochs', type=int, default=80, help='Training epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='Training resolution')
    parser.add_argument('--batch', type=int, default=8, help='Batch size; lower if CUDA memory is insufficient')
    parser.add_argument('--device', default='0', help='CUDA device (GPU 0)')
    parser.add_argument('--project', default='runs/mannequin', help='Output directory')
    args = parser.parse_args()
    if not Path(args.dataset).is_file():
        parser.error('Dataset YAML not found. Label the real mannequin images first.')
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.imgsz % 32:
        parser.error('epochs,batch must be positive; imgsz must be a positive multiple of 32')

    from ultralytics import YOLO
    model = YOLO(args.base_model, task='segment')
    model.train(data=args.dataset, epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, project=args.project,
                name='best', exist_ok=False)
    print('Training finished. Find weights in the Ultralytics output directory.')
    print('Next: run validate_mannequin.py on withheld, realistic mannequin footage.')


if __name__ == '__main__':
    main()
