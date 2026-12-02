"""타이핑 위치가 드러나나: 처리된 통화 소리만 듣고 '여기서 키를 쳤다'를 찾을 수 있는지.

말소리 60개에 키 10타(초당 약 4타)를 섞고 방어를 건 뒤, 키를 누른 자리를 가운데로 한 0.3초와
키에서 0.25초 넘게 떨어진 아무 자리의 0.3초를 CNN이 가려내는 정확도(3겹)를 잰다. 50%면 못 가린다.
구멍을 잡음으로 채우면 구멍 자체가 표시가 되어 타이핑 리듬(간격)이 드러난다.

dfdecoy: 같은 키보드의 진짜 키 소리를 아무 때나 같은 수만큼 섞고(가짜 키), 진짜와 똑같이 구멍 안을 걷어 낸다.
이때는 '진짜 키 자리'와 '가짜 키 자리'를 가려내는지 잰다. 남는 찌꺼기가 같은 키보드의 같은 소리라면 50% 근처가 된다.

    .venv/bin/python -I src/rhythm_check.py --out results/rhythm_check.json
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defense_ops as D  # noqa: E402
from defend_holes import release_peaks  # noqa: E402
from fill_compare import load_utts, process  # noqa: E402
from segment import BEFORE, SR  # noqa: E402
from train import evaluate, features, fit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=Path, default=ROOT / "data/processed/m5pro.npz")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--variants", default="none,noise,plc,dfhole,dfhpss")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    variants = a.variants.split(",")
    rng = np.random.default_rng(3)
    d = np.load(a.keys)
    KX = d["X"]
    rel = release_peaks(KX)
    if "up" in d.files:
        rel = np.where(d["up"] >= 0, d["up"], rel)
    peak = np.array([librosa.feature.rms(y=x[BEFORE:BEFORE + 1600], frame_length=640, hop_length=160)[0].max() for x in KX])
    utts = load_utts(a.speech, a.n, 7, rng)
    half = int(0.15 * SR)
    win = {v: [] for v in variants}
    lab, labd = [], []
    for u, s in enumerate(utts):
        keys = np.zeros_like(s)
        press, release = [], []
        t = int((1.5 + rng.uniform(0, 1.0)) * SR)
        for _ in range(10):
            k = rng.integers(len(KX))
            w = KX[k] / peak[k] * 0.05 * 2.0
            st = t - BEFORE
            keys[st:st + len(w)] += w[: len(keys) - st]
            press.append(t)
            release.append(st + rel[k])
            t += int(rng.uniform(0.18, 0.30) * SR)
        mix = s + keys
        z = D.deepfilter(mix, SR) if any(v in ("df", "dfhole", "dfhpss") for v in variants) else None
        ys = {v: process(mix, press, release, v, np.random.default_rng(u), 0.0025, z) for v in variants if v != "dfdecoy"}
        if "dfdecoy" in variants:  # 가짜 키 10타: 진짜 키와 80ms 넘게 떨어진 아무 자리
            dk = np.zeros_like(s)
            dpress, drel = [], []
            while len(dpress) < 10:
                c = int(rng.integers(press[0], release[-1] + int(0.2 * SR)))
                if min(abs(c - p_) for p_ in press + dpress) < int(0.08 * SR):
                    continue
                k = rng.integers(len(KX))
                w = KX[k] / peak[k] * 0.05 * 2.0
                dk[c - BEFORE:c - BEFORE + len(w)] += w[: len(dk) - c + BEFORE]
                dpress.append(c)
                drel.append(c - BEFORE + rel[k])
            mixd = mix + dk
            zd = D.deepfilter(mixd, SR)
            ys["dfdecoy"] = D.splice(mixd, zd, D.spans_for(press + dpress, release + drel, "holes", 80, SR), SR)
        # 키 자리 10곳, 키에서 떨어진 자리 10곳
        ev = np.array(press + release)
        cand = [c for c in range(half, len(s) - half, int(0.01 * SR)) if np.min(np.abs(ev - c)) > int(0.25 * SR)]
        neg = rng.choice(cand, size=min(10, len(cand)), replace=False)
        for c, l_ in [(p, 1) for p in press] + [(c, 0) for c in neg]:
            for v in variants:
                if v != "dfdecoy":
                    win[v].append(ys[v][c - half:c + half].astype(np.float32))
            lab.append(l_)
        if "dfdecoy" in variants:
            for c, l_ in [(p, 1) for p in press] + [(c, 0) for c in dpress]:
                win["dfdecoy"].append(ys["dfdecoy"][c - half:c + half].astype(np.float32))
                labd.append(l_)
        print(f"{u + 1}/{len(utts)}", end="\r", flush=True)
    lab_all = list(lab)
    res = {}
    for v in variants:
        lab = np.array(labd if v == "dfdecoy" else lab_all)
        X = features(np.stack(win[v]))
        accs = [evaluate(fit(X[tr], lab[tr], a.epochs, seed=k), X[te], lab[te])["top1"]
                for k, (tr, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(len(lab)), lab))]
        res[v] = float(np.mean(accs))
        print(f"\n{v:7s} 키 친 자리 찾기 정확도 {res[v]:.3f} (50% = 못 찾음)", flush=True)
    if a.out:
        a.out.write_text(json.dumps({"windows": int(len(lab)), "detect_acc": res}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
