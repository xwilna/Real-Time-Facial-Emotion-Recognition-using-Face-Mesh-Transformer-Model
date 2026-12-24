# Real-Time Facial Emotion Recognition — Face Mesh + Transformer

> **فارسی:** این پروژه احساس چهره (شادی، غم، خشم، تعجب، ترس، نفرت و خنثی) را از روی نقاط کلیدی صورت استخراج‌شده با MediaPipe Face Mesh تشخیص می‌دهد. نقاط صورت نرمال‌سازی می‌شوند و سپس با یک مدل Transformer (یا مدل پایهٔ رگرسیون لجستیک) طبقه‌بندی می‌شوند؛ حالت وب‌کم نیز برای اجرای بلادرنگ وجود دارد.

Recognise seven facial emotions — Angry, Disgust, Fear, Happy, Sad, Surprise,
Neutral — from MediaPipe Face Mesh landmarks instead of raw pixels. Landmarks
are translation/scale-normalised, then classified by a Transformer encoder
(each landmark is one token) or by a logistic-regression baseline. A webcam
mode runs the pipeline live.

## Why landmarks?

A 468-point face mesh is a compact, lighting-robust representation: the
classifier sees facial geometry (brow position, mouth opening, …) rather than
background, skin tone, or illumination. The trade-off is that anything the
mesh doesn't capture — wrinkles, teeth, eye appearance — is invisible to the
model, and landmark detection itself can fail on low-resolution or occluded
faces.

## Dataset

[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013) (35,887 labelled
48×48 grayscale faces, 7 emotion classes), the dataset used in the original
notebook. It is **not redistributed in this repo** — download it, then extract
landmarks:

```bash
python scripts/extract_landmarks.py --csv fer2013.csv --out landmarks.npz
```

The extractor reports how many images produced no detected face. Expect a
non-trivial drop rate at 48×48 grayscale, and check the resulting class
balance before training — dropped faces are unlikely to be uniform across
emotions (e.g. occluded or extreme expressions fail more often), which biases
the training set.

## Method

1. **Extraction** — MediaPipe Face Mesh, `refine_landmarks=False`, giving
   exactly 468 (x, y) landmarks per face.
2. **Normalisation** (`src/emotion/landmarks.py`) — centre on the centroid,
   scale to unit RMS radius. Features are provably invariant to face position
   and size in the frame (unit-tested).
3. **Classifier** — two paths sharing the same data format:
   - **Transformer** (`src/emotion/model.py`, PyTorch): (468, 2) → linear
     projection to d=128 → learned per-landmark embedding → 3-layer
     Transformer encoder (4 heads) → mean pool → MLP head. AdamW, lr 5e-4,
     early stopping + LR-on-plateau, as in the original notebook.
   - **Baseline** (scikit-learn): logistic regression on normalised
     coordinates + per-landmark radius. Trains on CPU in seconds; any
     Transformer result should be reported next to this number.

### Changes from the original notebook

The original exploration is kept untouched (`Final Code.ipynb`, `Face Mesh.py`)
and this package is a cleaned-up, tested version of the same idea. Three
issues in the original were fixed:

- The notebook reshaped landmarks to `(936, 1)` — a sequence of 936 scalars,
  so attention never saw (x, y) pairs together. Now each landmark is a token.
- Raw coordinates were fed to the model, forcing it to learn position/scale
  invariance. Landmarks are now normalised first.
- Webcam inference used `refine_landmarks=True` (478 landmarks) against a
  model trained on 468 — a shape mismatch. Inference now matches training,
  and the loader rejects 478-point input with an explanatory error.

One deliberate design change: a learned **per-landmark embedding** replaces
"no positional encoding". Landmark identity (which point is the left mouth
corner) is the meaningful position signal here. Pass
`use_landmark_embedding=False` to `build_transformer` to reproduce the
original variant for comparison.

## How to run

```bash
pip install -r requirements.txt        # full: torch, mediapipe, opencv
# or, for preprocessing + baseline + tests only:
pip install numpy scikit-learn pillow pytest

python train.py --synthetic                                # smoke test (see below)
python train.py --data landmarks.npz                       # baseline
python train.py --data landmarks.npz --model transformer --epochs 50
python predict.py --model artifacts/model.joblib --input sample.npz
python predict.py --model artifacts/model.joblib --webcam
python -m pytest tests/ -q
```

## Project structure

```
src/emotion/landmarks.py   normalisation + feature extraction (numpy)
src/emotion/data.py        .npz/.csv loading, synthetic smoke data
src/emotion/model.py       sklearn baseline + PyTorch Transformer
scripts/extract_landmarks.py   FER-2013 -> landmarks.npz (mediapipe)
train.py / predict.py      CLI entry points (predict supports --webcam)
tests/                     pytest suite (no torch/mediapipe needed)
Final Code.ipynb, Face Mesh.py   original exploration, kept as-is
```

## What was actually run here (honest status)

This repo was restructured in a CPU-only environment **without** PyTorch,
MediaPipe, OpenCV, or the FER-2013 dataset, so:

- ✅ **Run and passing:** the full test suite (7 tests) and an end-to-end
  smoke experiment on **synthetic landmark data** — a template pseudo-face
  with a fixed per-class deformation, random translation/scale and noise
  (`make_synthetic` in `src/emotion/data.py`). 420 synthetic samples
  (60/class), 80/20 split: logistic-regression held-out accuracy **1.000 on
  n=84**. The synthetic classes are separable by construction, so this number
  only proves the pipeline (normalisation → features → train → predict →
  save/load) works. **It says nothing about emotion-recognition accuracy.**
- ❌ **Not run:** landmark extraction on real FER-2013 images, Transformer
  training, and webcam inference. No real-data accuracy is claimed anywhere
  in this repo; the original notebook recorded no training metrics either.
  To produce a real result, run the extraction + training commands above on
  a machine with the full requirements and report the held-out accuracy
  alongside the baseline's.

## Limitations

- FER-2013 labels are noisy and its images are low-resolution; published
  accuracies on it plateau well below human agreement. Treat results as a
  benchmark exercise, not a deployable emotion detector.
- Landmark-only input discards texture cues; combining landmarks with image
  features usually helps.
- Single-frame classification flickers in webcam mode; temporal smoothing
  over a short window would help and is not implemented.
- Emotion-from-face inference is scientifically contested and sensitive in
  real deployments (consent, bias across demographics). This is a learning
  project.
