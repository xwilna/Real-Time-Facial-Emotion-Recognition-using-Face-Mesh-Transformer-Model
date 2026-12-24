#!/usr/bin/env python3
"""Train an emotion classifier on Face Mesh landmarks.

Examples:
  python train.py --synthetic                     # pipeline smoke test only
  python train.py --data landmarks.npz            # sklearn baseline
  python train.py --data landmarks.npz --model transformer --epochs 50
Dataset: .npz with X (n,468,2)/(n,936) and y, or .csv label+936 columns.
Build one from FER-2013 with scripts/extract_landmarks.py.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from emotion.data import load_dataset, make_synthetic
from emotion.landmarks import CLASS_NAMES
from emotion.model import predict_sklearn, train_sklearn, train_transformer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", help="landmarks .npz/.csv")
    p.add_argument("--synthetic", action="store_true",
                   help="synthetic smoke data (NOT real faces / not a benchmark)")
    p.add_argument("--model", choices=["sklearn", "transformer"], default="sklearn")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--out", default="artifacts/model.joblib")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if bool(args.data) == args.synthetic:
        p.error("pass exactly one of --data or --synthetic")
    X, y = make_synthetic(seed=args.seed) if args.synthetic else load_dataset(args.data)
    print(f"{'SYNTHETIC smoke' if args.synthetic else 'dataset'}: {len(y)} samples, "
          f"class counts {np.bincount(y, minlength=7).tolist()}")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=args.seed,
                                          stratify=y)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    if args.model == "sklearn":
        clf = train_sklearn(Xtr, ytr)
        pred = predict_sklearn(clf, Xte).argmax(1)
        import joblib; joblib.dump(clf, out)
    else:
        import torch
        from emotion.landmarks import normalize_landmarks
        model, history = train_transformer(Xtr, ytr, Xte, yte, epochs=args.epochs,
                                           seed=args.seed)
        print(json.dumps(history[-1], indent=2))
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(normalize_landmarks(Xte), dtype=torch.float32))
        pred = logits.argmax(1).numpy()
        torch.save({"state_dict": model.state_dict(), "class_names": CLASS_NAMES}, out)
    acc = accuracy_score(yte, pred)
    print(classification_report(yte, pred, target_names=CLASS_NAMES, zero_division=0))
    print(f"held-out accuracy: {acc:.3f} on n={len(yte)}"
          + (" (synthetic data — pipeline check only)" if args.synthetic else ""))
    metrics = {"model": args.model, "synthetic": args.synthetic, "n_train": len(ytr),
               "n_test": len(yte), "held_out_accuracy": float(acc)}
    (out.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {out} and {out.parent / 'metrics.json'}")


if __name__ == "__main__":
    main()
