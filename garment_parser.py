"""Optional garment *instance-segmentation* adapter for SUAS color reporting.

No trained shirt/pants/hat model ships with this project. When teammates supply
weights trained to segment these garments, this module converts the predictions
into isolated masks for the RGB classifier. This never controls the gimbal.

Only called by the low-rate ColorWorker; NOT by the fast YOLO/BoT-SORT loop.
"""

from dataclasses import dataclass


# Accepted labels from a clothing-segmentation model. Edit as necessary if
# your dataset uses different names; do NOT use these for person tracking.
GARMENT_LABELS = {
    'shirt': 'shirt', 'tshirt': 'shirt', 't-shirt': 'shirt',
    'top': 'shirt', 'upper-clothes': 'shirt', 'upper clothes': 'shirt',
    'jacket': 'shirt', 'hoodie': 'shirt', 'coat': 'shirt',
    'pants': 'pants', 'trousers': 'pants', 'jeans': 'pants',
    'shorts': 'pants', 'bottoms': 'pants',
    'hat': 'hat', 'cap': 'hat', 'beanie': 'hat', 'headwear': 'hat',
}


@dataclass
class GarmentMask:
    """Garment polygon in full-frame pixel coordinates, compatible with article_pixels."""
    x1: int
    y1: int
    x2: int
    y2: int
    polygon: object
    confidence: float
    label: str
    # Optional exact per-pixel semantic mask cropped to [y1:y2, x1:x2].
    # Unlike a filled polygon, this preserves holes and rejects skin/background.
    pixel_mask: object = None


def choose_garment_masks(result, origin, crop_shape, confidence=0.35):
    """Convert ONE segmentation result to the strongest mask per garment.

    The caller crops to the locked person first. That prevents another person
    elsewhere in the frame from stealing a garment. Masks are mandatory;
    bounding boxes alone cannot reliably separate fabric from background.
    """
    import numpy as np

    if result.boxes is None or result.masks is None:
        return {}
    h, w = crop_shape[:2]
    polygons = result.masks.xy
    boxes = result.boxes
    coords = boxes.xyxy.cpu().tolist()
    scores = boxes.conf.cpu().tolist()
    classes = boxes.cls.int().cpu().tolist()
    chosen = {}
    for i, (xyxy, score, cls_id) in enumerate(zip(coords, scores, classes)):
        if score < confidence or i >= len(polygons):
            continue
        label = str(result.names[int(cls_id)]).strip().lower()
        role = GARMENT_LABELS.get(label)
        if role is None:
            continue
        polygon = np.asarray(polygons[i], dtype=np.float32)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 2:
            continue
        x1, y1, x2, y2 = xyxy
        # An almost-whole-image detection usually indicates a bad mask.
        if (x2 - x1) * (y2 - y1) > h * w * 0.92:
            continue
        ox, oy = origin
        polygon = polygon.copy()
        polygon[:, 0] += ox
        polygon[:, 1] += oy
        piece = GarmentMask(int(x1 + ox), int(y1 + oy), int(x2 + ox),
                            int(y2 + oy), polygon, float(score), label)
        if role not in chosen or score > chosen[role].confidence:
            chosen[role] = piece
    return chosen


class GarmentParser:
    """Optional inference on the selected-person crop, not every live frame.

    Install a *trained segmentation model* and point GARMENT_MODEL_FILE to it.
    A COCO person segmentation model is NOT a shirt/pants/hat parser.
    """

    def __init__(self, model_file, device, imgsz, confidence):
        from pathlib import Path
        from ultralytics import YOLO
        if not Path(model_file).is_file():
            raise FileNotFoundError('GARMENT_MODEL_FILE not found: ' + str(model_file))
        self.model = YOLO(model_file, task='segment')
        self.device = device
        self.imgsz = imgsz
        self.confidence = confidence
        labels = self.model.names.values() if isinstance(self.model.names, dict) else self.model.names
        supported = [label for label in labels if str(label).strip().lower() in GARMENT_LABELS]
        if not supported:
            raise ValueError('Garment weights have no shirt/pants/hat class labels. '
                             'Check GARMENT_LABELS in garment_parser.py.')
        print('GARMENTS: segmentation enabled for:', ', '.join(map(str, supported)), flush=True)

    def identify(self, frame, person):
        """Segment garments in selected-person crop; return full-frame masks."""
        height, width = frame.shape[:2]
        margin_x = int((person.x2 - person.x1) * 0.05)
        margin_y = int((person.y2 - person.y1) * 0.05)
        x1 = max(0, person.x1 - margin_x)
        y1 = max(0, person.y1 - margin_y)
        x2 = min(width, person.x2 + margin_x)
        y2 = min(height, person.y2 + margin_y)
        if x2 <= x1 or y2 <= y1:
            return {}
        crop = frame[y1:y2, x1:x2]
        result = self.model.predict(source=crop, device=self.device, imgsz=self.imgsz,
                                    conf=self.confidence, verbose=False,
                                    save=False, show=False)[0]
        return choose_garment_masks(result, (x1, y1), crop.shape, self.confidence)


def segmentation_labels_to_garments(labels, label_names, origin, min_pixels=90):
    """Convert SegFormer labels into precise, selected-person clothing masks.

    A semantic label map assigns one class to EACH image pixel. For each
    article, keep its largest connected region and preserve the EXACT pixel
    mask, including any holes. The polygon is only a convenience for drawing;
    RGB sampling uses pixel_mask, NOT a filled polygon approximation.

    Parameters:
      labels: 2D integer label array at the original person-crop resolution.
      label_names: model's {class_id: class_name} mapping.
      origin: (x, y) top-left corner of the person crop in full camera frame.
      min_pixels: reject tiny, unreliable regions.
    """
    import cv2
    import numpy as np

    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError('Garment segmentation must be a 2D label array')
    ox, oy = origin
    chosen = {}
    best_area = {}
    for class_id, class_name in label_names.items():
        role = GARMENT_LABELS.get(str(class_name).strip().lower())
        if role is None:
            continue
        binary = (labels == int(class_id)).astype(np.uint8)
        if int(binary.sum()) < min_pixels:
            continue
        # Keep the largest contiguous garment, ignoring tiny stray regions.
        count, component_ids, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if count <= 1:
            continue
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_pixels or area <= best_area.get(role, 0):
            continue
        x, y, w, h, _ = [int(v) for v in stats[index]]
        exact_mask = (component_ids[y:y+h, x:x+w] == index).astype(np.uint8)

        # Polygon is for optional visualization/compatibility only.
        # It is NEVER used to decide which semantic pixels get classified.
        contours, _ = cv2.findContours(exact_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        polygon = contour.reshape(-1, 2).astype(np.float32)
        if len(polygon) < 3:
            continue
        polygon[:, 0] += x + ox
        polygon[:, 1] += y + oy
        chosen[role] = GarmentMask(x + ox, y + oy, x + ox + w, y + oy + h,
                                    polygon, 0.0, str(class_name), exact_mask)
        best_area[role] = area
    return chosen


def probabilities_to_label_map(logits, threshold):
    """Return a semantic map, rejecting pixels with weak model confidence.

    The model predicts probability per pixel for every garment/body class.
    Setting uncertain pixels to background prevents random colored objects
    from being included in the shirt/pants/hat RGB calculation.
    """
    import torch
    if logits.ndim != 4 or logits.shape[0] != 1:
        raise ValueError('Expected logits shape [1, classes, height, width]')
    confidence, classes = torch.softmax(logits, dim=1).max(dim=1)
    classes = classes[0].clone()
    classes[confidence[0] < threshold] = 0  # Background class in this model.
    return classes.to(torch.uint8).cpu().numpy()


class PretrainedClothingParser:
    """Hugging Face SegFormer clothing parsing on the selected person crop.

    Independent of YOLO/BoT-SORT; runs only when the color worker requests a
    sample. Requires a Jetson-compatible PyTorch + Transformers installation.
    """

    def __init__(self, model_id, device, imgsz=512, confidence=0.35):
        import torch
        try:
            from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
        except ImportError as exc:
            raise RuntimeError('SegFormer selected, but Transformers is not installed. '
                               'See docs/GARMENT_COLORS.md for Jetson setup.') from exc
        self.torch = torch
        self.device = ('cuda:0' if str(device) in ('0', 'cuda', 'cuda:0') else str(device))
        self.imgsz = imgsz
        self.confidence = confidence
        print('GARMENTS: downloading/loading SegFormer:', model_id, flush=True)
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id)
        self.model.to(self.device).eval()
        self.names = {int(i): str(name) for i, name in self.model.config.id2label.items()}
        required = {'upper-clothes', 'pants', 'hat'}
        if not required.issubset({name.lower() for name in self.names.values()}):
            raise ValueError('The selected clothing model lacks expected labels: '
                             'Upper-clothes, Pants, Hat')
        print('GARMENTS: SegFormer loaded on', self.device,
              '(shirt/pants/hat masks; no guessed body rectangles)', flush=True)

    def identify(self, frame, person):
        """Return exact full-frame garment masks for the locked person's crop."""
        import cv2
        import torch.nn.functional as F

        height, width = frame.shape[:2]
        # Small padding avoids clipping sleeve edges and hats.
        margin_x = int((person.x2 - person.x1) * 0.05)
        margin_y = int((person.y2 - person.y1) * 0.05)
        x1 = max(0, person.x1 - margin_x)
        y1 = max(0, person.y1 - margin_y)
        x2 = min(width, person.x2 + margin_x)
        y2 = min(height, person.y2 + margin_y)
        if x2 <= x1 or y2 <= y1:
            return {}
        # OpenCV stores video pixels as BGR; the model expects RGB.
        rgb_crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb_crop, return_tensors='pt',
                                size={'height': self.imgsz, 'width': self.imgsz})
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            # Restore mask to original camera crop dimensions BEFORE sampling.
            logits = F.interpolate(logits, size=rgb_crop.shape[:2],
                                   mode='bilinear', align_corners=False)
            label_map = probabilities_to_label_map(logits, self.confidence)
        return segmentation_labels_to_garments(label_map, self.names, (x1, y1))


def create_garment_parser(model_file, device, imgsz, confidence):
    """Choose a clothing parser without changing the main tracking program.

    '' means no garment model. 'hf:...' uses pretrained human parsing.
    A .pt file uses a custom YOLO garment instance-segmentation model.
    """
    if not model_file:
        return None
    if model_file.startswith('hf:'):
        return PretrainedClothingParser(model_file[3:], device, imgsz, confidence)
    return GarmentParser(model_file, device, imgsz, confidence)
