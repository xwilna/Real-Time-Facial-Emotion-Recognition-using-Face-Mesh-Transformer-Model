import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import pytest
from emotion.data import load_dataset, make_synthetic
from emotion.landmarks import landmark_features, normalize_landmarks
from emotion.model import build_transformer, predict_sklearn, train_sklearn


def test_normalization_translation_scale_invariance():
    X, _ = make_synthetic(n_per_class=2, seed=1)
    moved = X * 2.7 + np.array([5.0, -3.0])
    np.testing.assert_allclose(normalize_landmarks(X), normalize_landmarks(moved),
                               atol=1e-9)


def test_normalized_centroid_and_scale():
    X, _ = make_synthetic(n_per_class=2, seed=1)
    n = normalize_landmarks(X)
    np.testing.assert_allclose(n.mean(axis=1), 0, atol=1e-9)
    rms = np.sqrt((n ** 2).sum(-1).mean(1))
    np.testing.assert_allclose(rms, 1.0, atol=1e-9)


def test_flat_input_and_bad_shape():
    X, _ = make_synthetic(n_per_class=1, seed=1)
    assert landmark_features(X.reshape(len(X), -1)).shape == (len(X), 468 * 3)
    with pytest.raises(ValueError, match="478"):
        normalize_landmarks(np.zeros((478, 2)))  # iris-refined output rejected clearly


def test_synthetic_shapes_and_balance():
    X, y = make_synthetic(n_per_class=10, seed=3)
    assert X.shape == (70, 468, 2)
    assert np.bincount(y).tolist() == [10] * 7


def test_sklearn_pipeline_learns_synthetic():
    X, y = make_synthetic(n_per_class=40, seed=42)
    clf = train_sklearn(X[:200], y[:200])
    proba = predict_sklearn(clf, X[200:])
    assert proba.shape == (80, 7)
    np.testing.assert_allclose(proba.sum(1), 1.0, atol=1e-6)
    # Synthetic classes are separable by construction; this checks the
    # pipeline learns, it is not an emotion-recognition result.
    assert (proba.argmax(1) == y[200:]).mean() > 0.8


def test_dataset_roundtrip(tmp_path):
    X, y = make_synthetic(n_per_class=3, seed=5)
    path = tmp_path / "d.npz"
    np.savez(path, X=X, y=y)
    X2, y2 = load_dataset(str(path))
    np.testing.assert_allclose(X, X2); np.testing.assert_array_equal(y, y2)


def test_transformer_requires_torch_or_builds():
    try:
        import torch  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="PyTorch"):
            build_transformer()
    else:
        model = build_transformer(d_model=32, num_layers=1)
        out = model(torch.zeros(2, 468, 2))
        assert out.shape == (2, 7)
