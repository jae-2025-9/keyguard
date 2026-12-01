"""방어 실험 2: 긴 구간 하나 대신 '누름'과 '뗌' 짧은 구간 두 개만 지우면 얼마나 막히나.

뗀 시각은 실제 방어에선 키 이벤트(keyup)로 받는다. 공개 데이터엔 그 기록이 없어서
녹음 에너지에서 뗌 봉우리를 찾아 그 시각을 '안다'고 본다(이상적인 경우).

구멍: 누름 [시작−5ms, 시작+L], 뗌 [뗌 봉우리−15ms, 뗌 봉우리−15ms+L].
채움: zero(무음) 또는 noise(직전 배경 크기의 잡음, 사람 귀에 덜 끊겨 들리게).
공격자: naive(방어 없는 소리로 학습), adaptive(방어된 소리로 재학습).

    .venv/bin/python -I src/defend_holes.py data/processed/zoom.npz --out results/holes_zoom.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segment import BEFORE, SR  # noqa: E402
from train import evaluate, features, fit  # noqa: E402

HOP = int(0.005 * SR)


def release_peaks(X):
    """각 키 소리에서 뗌 봉우리 위치(샘플)."""
    out = []
    on = BEFORE // HOP
    for x in X:
        r = librosa.feature.rms(y=x, frame_length=HOP * 4, hop_length=HOP, center=True)[0]
        lo, hi = on + 10, on + 58
        p, pr = find_peaks(r[lo:hi], prominence=0)
        out.append((lo + p[np.argmax(pr["prominences"])]) * HOP)
    return np.array(out)


def holes(X, rel, L_ms, fill, seed=0):
    rng = np.random.default_rng(seed)
    X = X.copy()
    L = int(L_ms / 1000 * SR)
    spans = []
    for i in range(len(X)):
        a1, b1 = BEFORE - int(0.005 * SR), BEFORE + L
        a2 = rel[i] - int(0.015 * SR)
        b2 = a2 + L
        bg = X[i, : BEFORE - int(0.005 * SR)].std()
        for a, b in ((a1, b1), (a2, b2)):
            a, b = max(a, 0), min(b, X.shape[1])
            X[i, a:b] = 0 if fill == "zero" else rng.normal(0, bg, b - a)
        spans.append((b1 - a1) + (b2 - a2))
    return X, float(np.mean(spans)) / SR * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--conds", default="40:zero,60:zero,80:zero,60:noise")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    d = np.load(a.data)
    Xw, y = d["X"], d["y"]
    # 실제 키 기록(record.py)이 있으면 그 뗀 시각을, 없으면(공개 데이터) 녹음에서 찾은 뗌 봉우리를 쓴다
    rel = release_peaks(Xw)
    if "up" in d.files:  # 실제 키 기록의 뗀 시각을 쓰고, 못 찾은 것만 녹음의 뗌 봉우리로 채운다
        rel = np.where(d["up"] >= 0, d["up"], rel)
    print(f"누름→뗌 봉우리 간격 중앙 {np.median(rel - BEFORE) / SR * 1000:.0f}ms", flush=True)
    t0 = time.time()
    splits = list(StratifiedKFold(a.folds, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    F0 = features(Xw)
    clean = [fit(F0[tr], y[tr], a.epochs, seed=k) for k, (tr, _) in enumerate(splits)]
    base = np.mean([evaluate(m, F0[te], y[te])["top1"] for m, (_, te) in zip(clean, splits)])
    print(f"방어 없음: {base:.3f} ({time.time() - t0:.0f}s)", flush=True)
    rows = [{"cond": "none", "muted_ms": 0, "naive_top1": base, "adaptive_top1": base}]
    for c in a.conds.split(","):
        L, fill = c.split(":")
        Xd, muted = holes(Xw, rel, int(L), fill, seed=int(L))
        Fd = features(Xd)
        naive, adapt = [], []
        for k, (tr, te) in enumerate(splits):
            naive.append(evaluate(clean[k], Fd[te], y[te])["top1"])
            adapt.append(evaluate(fit(Fd[tr], y[tr], a.epochs, seed=k), Fd[te], y[te])["top1"])
        r = {"cond": f"two holes {L}ms {fill}", "muted_ms": round(muted), "naive_top1": float(np.mean(naive)), "adaptive_top1": float(np.mean(adapt))}
        rows.append(r)
        print(f"{r['cond']} (지운 길이 합 {r['muted_ms']}ms): naive {r['naive_top1']:.3f}  adaptive {r['adaptive_top1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if a.out:
        a.out.write_text(json.dumps({"data": str(a.data), "chance": 1 / 36, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
