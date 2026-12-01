"""그래프용 공격 정확도: 방어 설정마다 naive·adaptive 공격자의 키 맞힘 비율.

키 소리 창(segment.py 결과)에 defense_ops의 방어를 적용한다. 누름 시각은 창의 BEFORE 지점,
뗀 시각은 기록(up)이 있으면 그것, 없으면 녹음의 뗌 봉우리다.

    .venv/bin/python -I src/tradeoff_attack.py data/processed/zoom.npz --out results/tradeoff_attack_zoom.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defense_ops as D  # noqa: E402
from defend_holes import release_peaks  # noqa: E402
from segment import BEFORE, SR  # noqa: E402
from train import evaluate, features, fit  # noqa: E402

CONDS = ["holes:20", "holes:40", "holes:60", "holes:80", "holes:100", "holes:120",
         "long:150", "long:300", "burst", "deepfilter"]


def defended(Xw, rel, cond, level, seed):
    rng = np.random.default_rng(seed)
    out = np.empty_like(Xw)
    muted = []
    if cond == "deepfilter":
        flat = D.deepfilter(Xw.reshape(-1), SR)
        return flat.reshape(Xw.shape).astype(np.float32), 0.0
    for i, x in enumerate(Xw):
        if cond == "burst":
            spans = [(0, len(x))]  # 타이핑 중 통째로: 창 전체를 고정 크기 잡음으로
        else:
            mode, L = cond.split(":")
            spans = D.spans_for([BEFORE], [rel[i]], mode, int(L), SR)
        out[i] = D.apply(x, spans, "noise", level, rng)
        muted.append(D.muted_samples(spans, len(x)))
    return out, float(np.mean(muted)) / SR * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    d = np.load(a.data)
    Xw, y = d["X"], d["y"]
    rel = release_peaks(Xw)
    if "up" in d.files:  # 실제 키 기록의 뗀 시각을 쓰고, 못 찾은 것만 녹음의 뗌 봉우리로 채운다
        rel = np.where(d["up"] >= 0, d["up"], rel)
    level = float(np.median(Xw[:, : BEFORE - int(0.005 * SR)].std(axis=1)))  # 고정 잡음 크기
    t0 = time.time()
    splits = list(StratifiedKFold(a.folds, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    F0 = features(Xw)
    clean = [fit(F0[tr], y[tr], a.epochs, seed=k) for k, (tr, _) in enumerate(splits)]
    base = float(np.mean([evaluate(m, F0[te], y[te])["top1"] for m, (_, te) in zip(clean, splits)]))
    rows = [{"cond": "none", "muted_ms": 0, "naive_top1": base, "adaptive_top1": base}]
    print(f"none: {base:.3f} ({time.time() - t0:.0f}s)", flush=True)
    for c in a.conds.split(","):
        Xd, muted = defended(Xw, rel, c, level, seed=len(rows))
        Fd = features(Xd)
        naive, adapt = [], []
        for k, (tr, te) in enumerate(splits):
            naive.append(evaluate(clean[k], Fd[te], y[te])["top1"])
            adapt.append(evaluate(fit(Fd[tr], y[tr], a.epochs, seed=k), Fd[te], y[te])["top1"])
        r = {"cond": c, "muted_ms": round(muted), "naive_top1": float(np.mean(naive)), "adaptive_top1": float(np.mean(adapt))}
        rows.append(r)
        print(f"{c} (키당 지운 {r['muted_ms']}ms): naive {r['naive_top1']:.3f} adaptive {r['adaptive_top1']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if a.out:
            a.out.write_text(json.dumps({"data": str(a.data), "chance": 1 / 36, "noise_level": level, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
