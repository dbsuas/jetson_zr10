# Garment and color recognition — what is reliable and what is not

## Mission requirement

The **SUAS 2027 Primer & Task Ideas**, page 17, requests **shirt color, pants color,
and nearby suitcase color**, plus reconnaissance mapping/JSON. The primer does
not request a hat, but this code can report one when detected. `hat` is optional.

## Why the older RGB versions failed

- A generic YOLO person segmentation mask identifies the **entire person**.
  It does **not** tell which pixels belong to the shirt, pants, or hat.
- The old program used large fractions of the person's bounding box. Arms,
  skin, background, and nearby items leaked into the color measurements.
- OpenCV video frames are **BGR**, not RGB. We swap channels before counting.
  The reported RGB triples are real decoded video values in 0–255.
- Gray fabric can appear blue due to camera white balance and illumination.
  Synthetic RGB tests don't prove field accuracy. Camera color calibration
  must be based on known-color objects at the competition viewing distances.

## Modes

**Optional fallback only:** `GARMENT_MODEL_FILE = ''` in `suas_settings.py`.
The system tracks a person and uses its *person instance mask* plus small
central shirt/pants patches. When no person mask is available, automatic shirt
and pants guesses are suppressed. A hat is `unknown` unless manually sampled.
This fallback is approximate; it is **not automatic clothing identification**.

**Default in this version: real garment parsing.** There are two options:

**A. Try an existing pretrained model first (no custom labeled dataset):**

The public Hugging Face model [`mattmdjaga/segformer_b2_clothes`](https://huggingface.co/mattmdjaga/segformer_b2_clothes)
outputs separate labels for **Hat**, **Upper-clothes**, and **Pants**. It is ENABLED by default in `suas_settings.py`:

```python
GARMENT_MODEL_FILE = 'hf:mattmdjaga/segformer_b2_clothes'
```

You'll need a **JetPack-compatible** installation of `transformers` and its
required inference packages in addition to the existing compatible PyTorch.
The model downloads on first run and can be cached for offline use. Do not
blindly upgrade Jetson PyTorch or OpenCV to install it. Memory and inference
latency on **your** Orin have not been measured. It runs on the low-rate
ColorWorker, but concurrent GPU work can still affect YOLO speed; if that
happens, consider a smaller/exported parser or a slower color rate.

### Jetson dependency setup (do not destroy the working CUDA stack)

1. **Check the Python environment first:**

   ```bash
   python3 -c "import torch; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())"
   python3 -c "import cv2; print('OpenCV', cv2.__version__)"
   python3 -c "import transformers; print('Transformers', transformers.__version__)"
   ```

2. If Transformers is missing, install a compatible Transformers **4.x** release
   and its normal Python-only dependencies **in the same environment running YOLO**.
   For example, first inspect what pip would change:

   ```bash
   python3 -m pip install --dry-run 'transformers>=4.40,<5' safetensors
   ```

   If the proposed packages do **not** replace your NVIDIA PyTorch, torchvision,
   JetPack OpenCV, or NumPy build, install:

   ```bash
   python3 -m pip install 'transformers>=4.40,<5' safetensors
   ```

   If pip proposes replacing any of those platform packages, **stop** and install
   a JetPack-compatible combination instead. Use your team's pinned environment.
   The Hugging Face model requires internet access on first download; the weights
   are cached under the user's Hugging Face cache directory.

3. Test on a still photo, with no live gimbal movement:

   ```bash
   python3 inspect_garments.py --image mannequin_photo.jpg --device 0
   ```

   Review `garment_check/garment_overlay.jpg` and the exact binary masks.
   For photos with multiple people or too much background, supply
   `--box X1 Y1 X2 Y2` to crop to the desired person.

4. Once still-image masks are correct, run the full program with `--dry-run`.
   This version **preserves the precise semantic pixel mask**, including holes;
   it no longer fills garment outlines before RGB classification. Model pixels
   below `GARMENT_CONFIDENCE` are rejected, and no guessed shirt/pants region is
   used when `GARMENT_ALLOW_FALLBACK = False` (the default).

**Tunables:** `GARMENT_IMAGE_SIZE` controls SegFormer input size (512 default),
`GARMENT_CONFIDENCE` rejects low-confidence pixels (0.35 default), and
`COLOR_INTERVAL` controls how frequently a color frame is acquired. SegFormer
uses additional GPU resources even though it runs in a separate worker thread.

This model was trained on people wearing clothes, not necessarily competition
mannequins. Its class labels identify visible *upper clothing*—not necessarily
an underlying shirt hidden by a jacket. It is a better starting point than
rectangular ROIs, **not a guaranteed solution**.

**B. Train a team-specific YOLO clothing segmentation model:** set
`GARMENT_MODEL_FILE = 'weights/garments_best.pt'` to a model containing classes
such as `shirt`, `pants`, and `hat`. See `garment_parser.py` for accepted labels.

Both options operate on the **selected person's crop** at low frequency,
not every tracking frame. Actual garment masks isolate the pixels used for RGB.
An absent mask produces `unknown` by default. Set `GARMENT_ALLOW_FALLBACK = True`
only if you explicitly accept approximate estimates when the model fails.

The suitcase is independently detected by the main YOLO tracker. Its color
is sampled only when the suitcase instance mask is available. If there is no
visible suitcase, the output remains `unknown`.

## If you decide to train your own garment model

1. Record the **actual mannequin**, clothing, and suitcase at realistic heights,
   zoom levels, lighting, viewing angles, and partial occlusions.
2. Label polygons for **shirt**, **pants**, and (if relevant) **hat** in the
   training images. A YOLO segmentation dataset uses polygon labels in
   `.txt` files corresponding to images. Use different videos/scenes for
   training and validation. Include gray, blue, and similarly colored clothes.
3. Create an Ultralytics segmentation `data.yaml` listing class names. Example:

   ```yaml
   path: /path/to/your/garments_dataset
   train: images/train
   val: images/val
   names:
     0: shirt
     1: pants
     2: hat
   ```

4. Train on a suitable GPU (preferably workstation if Jetson resources limited):

   ```bash
   python3 train_garments.py --dataset /path/to/data.yaml --device 0
   ```

5. Copy the model's `best.pt` to your local `weights/` directory, and change:

   ```python
   GARMENT_MODEL_FILE = 'weights/garments_best.pt'
   ```

6. Run the software tests, then a `--dry-run` on the ZR10. Inspect the masked
   areas and RGB values against known colors. The test suite uses synthetic
   masks; **it does not certify a trained model's accuracy**.

Training datasets/model weights are **not included** in this repository.
The optional pretrained SegFormer weights are also **not bundled**; the Jetson
will need to download/cache them separately. Do not rename a person detector
as a clothing segmentation model.

## Keyboard workflow today

- Click the person to lock it; wait for the target to qualify.
- `1` + click: manually choose a clear shirt patch.
- `2` + click: manually choose a clear pants patch.
- `3` + click: manually choose a clear suitcase patch.
- `4` + click: manually choose a clear hat patch (optional).
- `0`: reset all clicked patches to automatic behavior.
- `P`: save evidence and a **draft** JSON with raw RGB and source methods.

Manual sampling is for development/review. **During the competition, these
functions need MK32 button mappings**; they are not implemented yet.

## Interpreting results

- `garment_mask_*`: pixels were inside a specific clothing mask from a model.
- `approx_body_zone_*`: only a smaller central body patch was used; uncertain.
- `clicked_patch_*`: an operator picked the patch manually; diagnostic.
- `suitcase_*`: pixels from an independently detected suitcase mask.
- `unknown`: object/mask unavailable, insufficient pixels, or no dominant color.

Always inspect the saved evidence photo and `color_details` in the draft JSON.
The `dominant_rgb` is a median of **measured pixels** belonging to the named
color, not a hardcoded RGB reference. Changing the model or color thresholds
must be accompanied by new testing with representative video, not just synthetic
swatches.

## Known limitations

- A shirt covered by a jacket might be invisible; a model may detect the jacket
  as upper clothing. The code cannot claim to know the hidden shirt's color.
- Shorts/trousers may be confused with legs in the fallback mode.
- No hat is not the same as hat color unknown; this code reports `unknown`,
  not a validated no-hat boolean.
- Autoexposure, camera white balance, shadows, printing/stripes, high zoom, and
  compression change RGB values and can cause ambiguous colors.
- Field acceptance criteria must include a confusion matrix on known garments,
  not just a launch or a green bounding box.
