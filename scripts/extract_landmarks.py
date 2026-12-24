#!/usr/bin/env python3
"""Extract Face Mesh landmarks from FER-2013 (fer2013.csv) -> landmarks.npz.

Modernised version of the original `Face Mesh.py`: reports how many images
yielded no face (a real concern at 48x48 grayscale), uses
refine_landmarks=False so every sample has exactly 468 points, and saves a
single .npz that train.py consumes. Requires mediapipe + opencv-python.
FER-2013: https://www.kaggle.com/datasets/msambare/fer2013 (not redistributed here).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="fer2013.csv")
    p.add_argument("--out", default="landmarks.npz")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    try:
        import cv2, mediapipe as mp, numpy as np, pandas as pd
    except ImportError as e:
        raise SystemExit("needs mediapipe, opencv-python, pandas: "
                         "pip install -r requirements.txt") from e
    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)
    face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True,
                                                refine_landmarks=False)
    X, y, missed = [], [], 0
    for idx, row in df.iterrows():
        pixels = np.fromstring(row["pixels"], sep=" ").reshape(48, 48).astype(np.uint8)
        rgb = cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB)
        res = face_mesh.process(rgb)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            X.append([[p.x, p.y] for p in lm]); y.append(int(row["emotion"]))
        else:
            missed += 1
        if idx % 1000 == 0:
            print(f"processed {idx}, kept {len(X)}, no face {missed}")
    np.savez_compressed(args.out, X=np.array(X), y=np.array(y))
    print(f"saved {args.out}: {len(X)} samples, {missed} images with no detected face "
          f"({missed / max(len(df),1):.1%} dropped — check class balance before training)")


if __name__ == "__main__":
    main()
