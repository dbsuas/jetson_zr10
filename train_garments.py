#!/usr/bin/env python3
"""Optional: train a *garment instance segmentation* model for shirt/pants/hat.

Only needed if teammates choose to move beyond approximate body-zone color
sampling. First annotate real shirt/pants/hat POLYGONS from mannequin footage.
Use a training workstation or a compatible Jetson with adequate GPU memory.

Example:
    python3 train_garments.py --dataset datasets/garments/data.yaml --device 0

Copy the final best.pt into weights/ and set GARMENT_MODEL_FILE accordingly.
This model does not replace the person/suitcase tracking model.
"""

import argparse
from pathlib import Path


def main():
    """Fine-tune a segmentation model from a labeled garment polygon dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, help='Ultralytics segmentation data.yaml')
    parser.add_argument('--base-model', default='yolo11n-seg.pt', help='Starting model')
    parser.add_argument('--epochs', type=int, default=80, help='Training passes')
    parser.add_argument('--batch', type=int, default=8, help='Lower if out of memory')
    parser.add_argument('--imgsz', type=int, default=640, help='Training image size')
    parser.add_argument('--device', default='0', help='CUDA GPU 0, or cpu for development')
    args = parser.parse_args()
    if not Path(args.dataset).is_file():
        parser.error('No dataset YAML. Label garment polygons before training.')
    if args.epochs < 1 or args.batch < 1 or args.imgsz < 32 or args.imgsz % 32:
        parser.error('epochs/batch must be >=1; imgsz must be a multiple of 32')
    from ultralytics import YOLO
    model = YOLO(args.base_model, task='segment')
    model.train(data=args.dataset, epochs=args.epochs, batch=args.batch,
                imgsz=args.imgsz, device=args.device, project='runs/garments',
                name='train')
    print('Use a held-out test video to check masks before enabling GARMENT_MODEL_FILE.')


if __name__ == '__main__':
    main()
