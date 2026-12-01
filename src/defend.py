"""방어 실험: 키를 누른 시각을 아는 쪽이 그 구간 소리를 지우면 공격 정확도가 얼마나 떨어지나.

잘라 둔 키 소리(npz)는 BEFORE 지점이 누르는 소리의 시작이다. 방어는 그 시각을 안다고 보고
[시작−5ms, 시작+길이] 구간을 지운다. 시각을 정확히 모르는 경우(터미널 지연 등)는 지우는 구간을
무작위로 ±오차만큼 밀어서 흉내 낸다.

공격자 두 종류:
- naive: 방어 없는 소리로 학습한 모델에 방어된 소리를 넣는다.
- adaptive: 방어된 소리로 다시 학습한다(방어를 아는 공격자). 남은 소리(떼는 소리 등)로 얼마나 맞히는지 본다.

    .venv/bin/python -I src/defend.py data/processed/phone.npz --out results/defend_phone.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segment import BEFORE, SR  # noqa: E402
from train import evaluate, features, fit  # noqa: E402


def mute(X, length_ms, jitter_ms=0.0, fill="zero", seed=0):
    rng = np.random.default_rng(seed)
    X = X.copy()
    n = int(length_ms / 1000 * SR)
    pre = int(0.005 * SR)
    for i in range(len(X)):
        off = int(rng.uniform(-jitter_ms, jitter_ms) / 1000 * SR) if jitter_ms else 0
        a = max(BEFORE - pre + off, 0)
        b = min(BEFORE + n + off, X.shape[1])
        if fill == "zero":
            X[i, a:b] = 0
        else:  # 주변 배경 크기의 잡음으로 채운다(빈 구멍이 타이밍을 드러내지 않게)
            bg = X[i, : max(BEFORE - pre, 1)].std()
            X[i, a:b] = rng.normal(0, bg, b - a)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--lengths", default="40,80,150,300", help="지우는 길이(ms) 목록")
    ap.add_argument("--jitters", default="0,20", help="시각 오차(±ms) 목록")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    d = np.load(a.data)
    Xw, y = d["X"], d["y"]
    t0 = time.time()
    splits = list(StratifiedKFold(a.folds, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    F0 = features(Xw)
    clean_models = [fit(F0[tr], y[tr], a.epochs, seed=k) for k, (tr, _) in enumerate(splits)]
    base = np.mean([evaluate(m, F0[te], y[te])["top1"] for m, (_, te) in zip(clean_models, splits)])
    print(f"방어 없음: top1 {base:.3f} ({time.time() - t0:.0f}s)", flush=True)
    rows = [{"length_ms": 0, "jitter_ms": 0, "naive_top1": base, "adaptive_top1": base}]

    for L in [int(v) for v in a.lengths.split(",")]:
        for J in [float(v) for v in a.jitters.split(",")]:
            Fd = features(mute(Xw, L, J, seed=L * 100 + int(J)))
            naive, adapt = [], []
            for k, (tr, te) in enumerate(splits):
                naive.append(evaluate(clean_models[k], Fd[te], y[te])["top1"])
                m = fit(Fd[tr], y[tr], a.epochs, seed=k)
                adapt.append(evaluate(m, Fd[te], y[te])["top1"])
            r = {"length_ms": L, "jitter_ms": J, "naive_top1": float(np.mean(naive)), "adaptive_top1": float(np.mean(adapt))}
            rows.append(r)
            print(f"지움 {L}ms ±{J:.0f}ms: naive {r['naive_top1']:.3f}  adaptive {r['adaptive_top1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if a.out:
        a.out.write_text(json.dumps({"data": str(a.data), "chance": 1 / 36, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
