"""가짜 구멍 실험: 말하면서 칠 때(짧은 구멍 모드) 구멍 위치가 타이핑 리듬을 드러내는 문제를 가짜 구멍으로 막을 수 있나.

말소리+키 10타 녹음에 진짜 키 구멍(누름·뗌 두 구멍, 길이 L)을 내고, 같은 모양의 가짜 구멍 쌍을
같은 수만큼 무작위 시각에 섞는다(누름→뗌 간격도 진짜 분포에서 뽑음). 그다음 공격자가 구멍 주변 소리만 보고
진짜·가짜를 가려낼 수 있는지 CNN으로 잰다(50%면 못 가림). 비용은 가짜 구멍이 늘린 말소리 손상(ESTOI)이다.

    .venv/bin/python -I src/decoy_holes.py --out results/decoy.json
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
from pystoi import stoi
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defense_ops as D  # noqa: E402
from defend_holes import release_peaks  # noqa: E402
from segment import AFTER, BEFORE, SR  # noqa: E402
from train import evaluate, features, fit  # noqa: E402
from tradeoff_speech import active_rms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=Path, default=ROOT / "data/processed/zoom.npz")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--lengths", default="60,120")
    ap.add_argument("--key-gain", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rng = np.random.default_rng(2)

    d = np.load(a.keys)
    KX = d["X"]
    rel = release_peaks(KX)
    if "up" in d.files:  # 실제 키 기록의 뗀 시각
        rel = np.where(d["up"] >= 0, d["up"], rel)
    gaps = rel - BEFORE
    peak = np.array([librosa.feature.rms(y=x[BEFORE:BEFORE + 1600], frame_length=640, hop_length=160)[0].max() for x in KX])
    files = sorted(a.speech.rglob("*.flac"))
    rng.shuffle(files)
    utts = []
    for f in files:
        s, _ = librosa.load(f, sr=SR)
        if len(s) >= 8 * SR:
            utts.append(s / active_rms(s) * 0.05)
        if len(utts) == a.n:
            break

    results = []
    for L in [int(v) for v in a.lengths.split(",")]:
        win, lab, est_no, est_yes = [], [], [], []
        for s in utts:
            keys = np.zeros_like(s)
            press, release = [], []
            t = int((1.5 + rng.uniform(0, 1.0)) * SR)
            for _ in range(10):
                k = rng.integers(len(KX))
                w = KX[k] / peak[k] * 0.05 * a.key_gain
                st = t - BEFORE
                keys[st:st + len(w)] += w
                press.append(t)
                release.append(st + rel[k])
                t += int(rng.uniform(0.18, 0.30) * SR)
            mix = s + keys
            lo, hi = press[0] - int(0.3 * SR), release[-1] + int(0.3 * SR)
            # 가짜 구멍 쌍: 타이핑 구간 안 무작위 시각, 누름→뗌 간격은 진짜 분포에서
            fp = np.sort(rng.integers(press[0], release[-1], len(press)))
            fr = fp + rng.choice(gaps, len(fp))
            level = 0.05 * 0.05
            real_spans = D.spans_for(press, release, "holes", L, SR)
            fake_spans = D.spans_for(list(fp), list(fr), "holes", L, SR)
            y_real = D.apply(mix, real_spans, "noise", level, rng)
            y_both = D.apply(y_real, fake_spans, "noise", level, rng)
            est_no.append(stoi(s[lo:hi], y_real[lo:hi], SR, extended=True))
            est_yes.append(stoi(s[lo:hi], y_both[lo:hi], SR, extended=True))
            for p, l_ in [(q, 1) for q in press] + [(q, 0) for q in fp]:
                a0 = p - BEFORE
                seg = y_both[a0:a0 + BEFORE + AFTER]
                if len(seg) == BEFORE + AFTER:
                    win.append(seg.astype(np.float32))
                    lab.append(l_)
        X, y = features(np.stack(win)), np.array(lab)
        accs = []
        for k, (tr, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
            accs.append(evaluate(fit(X[tr], y[tr], a.epochs, seed=k), X[te], y[te])["top1"])
        r = {"keys": str(a.keys), "L_ms": L, "n_windows": int(len(y)), "real_vs_fake_acc": float(np.mean(accs)),
             "estoi_without_decoys": float(np.mean(est_no)), "estoi_with_decoys": float(np.mean(est_yes))}
        results.append(r)
        print(f"구멍 {L}ms: 진짜/가짜 구별 정확도 {r['real_vs_fake_acc']:.3f} (50%=못 가림), "
              f"ESTOI 가짜 없음 {r['estoi_without_decoys']:.3f} → 가짜 섞음 {r['estoi_with_decoys']:.3f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps({"rows": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
