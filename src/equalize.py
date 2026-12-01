"""배경 평준화: 공개 데이터의 '녹음 세션 누설'을 없앤다.

Harrison 데이터셋은 키마다 따로 녹음해서, 모델이 키 소리 대신 그 녹음의 배경 소음(크기·색)으로 키를 맞힐 수 있다
(키 소리를 지우고 배경 50ms만 남겨도 21~23%). 모든 창에 같은 크기의 백색 잡음을 깔아 세션마다 다른 배경을 덮는다.
잡음 크기는 배경 중앙값의 --mult배. 키 소리 봉우리는 배경보다 수십 배 커서 대부분 그대로 남는다.

    .venv/bin/python -I src/equalize.py data/processed/zoom.npz data/processed/zoom_eq.npz --mult 3
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defend_holes import release_peaks  # noqa: E402
from segment import BEFORE, SR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mult", type=float, default=3.0)
    ap.add_argument("--bg-only", type=Path, help="확인용: 평준화한 뒤 키 소리를 지운 배경 50ms만 남긴 세트도 저장")
    a = ap.parse_args()
    d = np.load(a.src)
    X = d["X"].astype(np.float32)
    bg = float(np.median(X[:, : BEFORE - int(0.005 * SR)].std(axis=1)))
    rng = np.random.default_rng(0)
    Xe = X + rng.normal(0, bg * a.mult, X.shape).astype(np.float32)
    up = d["up"] if "up" in d.files else release_peaks(X)
    np.savez_compressed(a.out, X=Xe, y=d["y"], up=up, keys=d["keys"])
    print(a.out, Xe.shape, f"배경 중앙값 {bg:.2e}, 깐 잡음 {bg * a.mult:.2e}")
    if a.bg_only:
        Xb = Xe.copy()
        Xb[:, 1600:] = 0
        np.savez_compressed(a.bg_only, X=Xb, y=d["y"], keys=d["keys"])


if __name__ == "__main__":
    main()
