"""Landmark normalisation and feature extraction (numpy only).

MediaPipe Face Mesh (without iris refinement) returns 468 landmarks.
The original notebook flattened raw (x, y) coordinates, so the classifier
had to learn invariance to where the face sits in the frame and how large
it is.  Here every face is centred on its centroid and scaled by its RMS
radius before classification, which makes the features translation- and
scale-invariant (verified in tests/test_landmarks.py).
"""
from __future__ import annotations
import numpy as np

NUM_LANDMARKS = 468
# FER-2013 label order, as used in the original notebook.
CLASS_NAMES = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]


def as_landmarks(x) -> np.ndarray:
    """Coerce input to shape (..., 468, 2) float64, or raise ValueError."""
    a = np.asarray(x, dtype=np.float64)
    if a.shape[-1:] == (NUM_LANDMARKS * 2,):
        a = a.reshape(a.shape[:-1] + (NUM_LANDMARKS, 2))
    if a.shape[-2:] != (NUM_LANDMARKS, 2):
        raise ValueError(
            f"expected (..., {NUM_LANDMARKS}, 2) or (..., {NUM_LANDMARKS * 2},), got {a.shape}. "
            "Note: MediaPipe with refine_landmarks=True returns 478 landmarks "
            "(iris points); use refine_landmarks=False or slice [:468]."
        )
    if not np.all(np.isfinite(a)):
        raise ValueError("landmarks contain NaN/inf")
    return a


def normalize_landmarks(x) -> np.ndarray:
    """Centre each face on its centroid and scale to unit RMS radius."""
    a = as_landmarks(x)
    centred = a - a.mean(axis=-2, keepdims=True)
    scale = np.sqrt((centred ** 2).sum(axis=-1).mean(axis=-1, keepdims=True))[..., None]
    if np.any(scale == 0):
        raise ValueError("degenerate landmarks: all points identical")
    return centred / scale


def landmark_features(x) -> np.ndarray:
    """Flat features for a classical classifier: normalised xy + radius.

    Returns shape (..., 468 * 3). The per-landmark distance from the face
    centre is redundant given xy, but gives linear models an easy radial
    signal (e.g. mouth opening moves lip landmarks outward).
    """
    n = normalize_landmarks(x)
    radius = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.concatenate([n, radius], axis=-1).reshape(n.shape[:-2] + (-1,))
