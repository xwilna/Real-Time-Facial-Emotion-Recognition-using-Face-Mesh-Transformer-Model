"""Classifiers: a runnable sklearn baseline and the Transformer (PyTorch).

The original notebook used TensorFlow/Keras with input shape (936, 1) --
a sequence of 936 scalars, so attention never saw (x, y) pairs together.
This version treats each landmark as one token: (468, 2) -> linear
projection -> Transformer encoder -> mean pool -> classifier head.
A learned per-landmark embedding replaces positional encoding: landmark
identity (which point is the left mouth corner) is the meaningful
"position" here, unlike word order in text. Set
``use_landmark_embedding=False`` to reproduce the original no-position
variant for comparison.

PyTorch is imported lazily so the rest of the package (and the test suite)
runs without it.
"""
from __future__ import annotations
import numpy as np
from .landmarks import CLASS_NAMES, NUM_LANDMARKS, landmark_features, normalize_landmarks


def build_sklearn_baseline():
    """Logistic regression on normalised landmark features.

    This is the path that actually trains in a CPU-only environment and is
    a sane baseline any Transformer result should be compared against.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000))


def train_sklearn(X, y):
    clf = build_sklearn_baseline()
    clf.fit(landmark_features(X), y)
    return clf


def predict_sklearn(clf, X):
    proba = clf.predict_proba(landmark_features(X))
    # Align columns to the full 7-class order even if a class was absent.
    full = np.zeros((len(proba), len(CLASS_NAMES)))
    for j, cls in enumerate(clf.classes_):
        full[:, int(cls)] = proba[:, j]
    return full


def build_transformer(num_classes: int = len(CLASS_NAMES), d_model: int = 128,
                      nhead: int = 4, num_layers: int = 3, dropout: float = 0.2,
                      use_landmark_embedding: bool = True):
    """Return a torch.nn.Module. Raises ImportError with guidance if absent."""
    try:
        import torch
        from torch import nn
    except ImportError as e:
        raise ImportError(
            "PyTorch is required for the Transformer model. Install the full "
            "requirements on your machine: pip install -r requirements.txt"
        ) from e

    class LandmarkTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(2, d_model)
            self.landmark_embedding = (
                nn.Parameter(torch.zeros(1, NUM_LANDMARKS, d_model))
                if use_landmark_embedding else None)
            if self.landmark_embedding is not None:
                nn.init.normal_(self.landmark_embedding, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
                dropout=dropout, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d_model, d_model // 2),
                                      nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(d_model // 2, num_classes))

        def forward(self, x):  # x: (batch, 468, 2), already normalised
            h = self.proj(x)
            if self.landmark_embedding is not None:
                h = h + self.landmark_embedding
            h = self.encoder(h)
            return self.head(h.mean(dim=1))

    return LandmarkTransformer()


def train_transformer(X_train, y_train, X_val=None, y_val=None, epochs: int = 50,
                      batch_size: int = 128, lr: float = 5e-4, seed: int = 42,
                      **model_kwargs):
    """Train the Transformer on normalised landmarks; returns (model, history)."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    model = build_transformer(**model_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    loss_fn = nn.CrossEntropyLoss()
    Xtr = torch.tensor(normalize_landmarks(X_train), dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.long)
    history = []
    best_val, best_state, bad = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(Xtr), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward(); opt.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch + 1, "train_loss": total / len(Xtr)}
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                Xv = torch.tensor(normalize_landmarks(X_val), dtype=torch.float32)
                logits = model(Xv)
                row["val_loss"] = loss_fn(logits, torch.tensor(y_val)).item()
                row["val_accuracy"] = (logits.argmax(1).numpy() == y_val).mean().item()
            sched.step(row["val_loss"])
            if row["val_loss"] < best_val - 1e-4:
                best_val, bad = row["val_loss"], 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:  # early stopping, as in the original notebook
                    history.append(row); break
        history.append(row)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
