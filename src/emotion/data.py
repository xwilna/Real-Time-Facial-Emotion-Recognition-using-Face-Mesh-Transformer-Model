"""Dataset loading and clearly-labelled synthetic smoke data."""
from __future__ import annotations
import numpy as np
from .landmarks import CLASS_NAMES, NUM_LANDMARKS, as_landmarks


def load_dataset(path: str):
    """Load landmarks from .npz (keys X, y) or .csv (label + 936 columns).

    X may be (n, 468, 2) or (n, 936); y may be integer class ids or names.
    Returns (X float64 (n,468,2), y int64 (n,)).
    """
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            X, y = z["X"], z["y"]
    elif path.endswith(".csv"):
        import csv
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        header, rows = rows[0], rows[1:]
        if header[0].lower() not in ("label", "emotion", "y"):
            raise ValueError("CSV first column must be label/emotion/y")
        y = np.array([r[0] for r in rows])
        X = np.array([[float(v) for v in r[1:]] for r in rows])
    else:
        raise ValueError(f"unsupported dataset format: {path} (use .npz or .csv)")
    X = as_landmarks(X)
    if y.dtype.kind in "USO":
        lookup = {name.lower(): i for i, name in enumerate(CLASS_NAMES)}
        try:
            y = np.array([lookup[str(v).strip().lower()] if not str(v).strip().isdigit()
                          else int(v) for v in y], dtype=np.int64)
        except KeyError as e:
            raise ValueError(f"unknown emotion label {e}; expected {CLASS_NAMES}") from e
    y = np.asarray(y, dtype=np.int64)
    if len(X) != len(y):
        raise ValueError(f"X/y length mismatch: {len(X)} vs {len(y)}")
    if y.min() < 0 or y.max() >= len(CLASS_NAMES):
        raise ValueError(f"labels must be in [0, {len(CLASS_NAMES)})")
    return X, y


def _template_face() -> np.ndarray:
    """Deterministic pseudo-face: points on concentric ellipses."""
    rng = np.random.default_rng(0)
    pts = []
    for ring in range(1, 13):
        n = 39
        t = np.linspace(0, 2 * np.pi, n, endpoint=False) + ring * 0.13
        pts.append(np.stack([0.32 * ring / 12 * np.cos(t),
                             0.42 * ring / 12 * np.sin(t)], axis=1))
    face = np.concatenate(pts)[:NUM_LANDMARKS] + rng.normal(0, 0.002, (NUM_LANDMARKS, 2))
    return face + 0.5


# Landmark index bands deformed per class in the synthetic generator.
# These are arbitrary subsets chosen only so classes are separable; they do
# NOT encode real facial anatomy.
_DEFORM = {
    0: (slice(0, 40), (0.0, 0.05)),    # Angry: brow band down
    1: (slice(40, 80), (0.04, 0.0)),   # Disgust: nose band sideways
    2: (slice(80, 120), (0.0, -0.05)), # Fear: eye band up
    3: (slice(120, 160), (0.0, 0.06)), # Happy: mouth band down/out
    4: (slice(160, 200), (0.0, 0.04)), # Sad
    5: (slice(200, 240), (0.0, -0.07)),# Surprise: jaw band up in template coords
    6: (slice(0, 0), (0.0, 0.0)),     # Neutral: no deformation
}


def make_synthetic(n_per_class: int = 60, seed: int = 42, noise: float = 0.008):
    """Synthetic landmark smoke data. NOT real faces, NOT a benchmark.

    Each class is the template face plus a fixed deformation of one landmark
    band, random translation/scale (which normalisation should remove) and
    Gaussian noise. Useful only to verify the pipeline end to end.
    """
    rng = np.random.default_rng(seed)
    template = _template_face()
    X, y = [], []
    for cls in range(len(CLASS_NAMES)):
        band, (dx, dy) = _DEFORM[cls]
        for _ in range(n_per_class):
            face = template.copy()
            face[band] += (dx, dy)
            scale = rng.uniform(0.7, 1.4)
            shift = rng.uniform(-0.2, 0.2, 2)
            face = (face - 0.5) * scale + 0.5 + shift
            face += rng.normal(0, noise, face.shape)
            X.append(face); y.append(cls)
    X, y = np.array(X), np.array(y)
    order = rng.permutation(len(y))
    return X[order], y[order]
