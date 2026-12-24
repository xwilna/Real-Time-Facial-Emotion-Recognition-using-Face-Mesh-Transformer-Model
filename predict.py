#!/usr/bin/env python3
"""Predict emotion from landmarks, or live from a webcam.

  python predict.py --model artifacts/model.joblib --input sample.npz
  python predict.py --model artifacts/model.joblib --webcam   # needs cv2+mediapipe
Input .npz/.csv uses the same format as train.py (labels ignored if present).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
import numpy as np
from emotion.landmarks import CLASS_NAMES, as_landmarks
from emotion.model import predict_sklearn


def load_input(path):
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            return as_landmarks(z["X"])
    if path.endswith(".npy"):
        return as_landmarks(np.load(path))
    raise ValueError("input must be .npz (key X) or .npy")


def webcam(model_path):
    try:
        import cv2, mediapipe as mp
    except ImportError as e:
        raise SystemExit("webcam mode needs opencv-python and mediapipe: "
                         "pip install -r requirements.txt") from e
    import joblib
    clf = joblib.load(model_path)
    # refine_landmarks=False -> exactly 468 landmarks, matching training.
    # (The original notebook used refine_landmarks=True at inference, which
    # returns 478 points and would not match its 936-wide training input.)
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5)
    cap = cv2.VideoCapture(0)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                pts = np.array([[p.x, p.y] for p in lm])[None]
                proba = predict_sklearn(clf, pts)[0]
                label = f"{CLASS_NAMES[proba.argmax()]} ({proba.max():.2f})"
                cv2.putText(frame, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 255, 0), 2)
            cv2.imshow("Real-time Emotion Detection (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release(); cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--input")
    p.add_argument("--webcam", action="store_true")
    args = p.parse_args()
    if args.webcam:
        webcam(args.model); return
    if not args.input:
        p.error("pass --input or --webcam")
    import joblib
    proba = predict_sklearn(joblib.load(args.model), load_input(args.input))
    for i, row in enumerate(proba):
        print(f"sample {i}: {CLASS_NAMES[row.argmax()]} "
              f"({row.max():.3f})  " +
              " ".join(f"{n}={v:.3f}" for n, v in zip(CLASS_NAMES, row)))


if __name__ == "__main__":
    main()
