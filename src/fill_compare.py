"""말하면서 칠 때 구멍을 무엇으로 채울까: 잡음 / 말소리 이어 붙이기(plc) / 구멍 안만 신경망 잡음 제거(dfhole) / 그 뒤 타격음 성분까지 걸러 냄(dfhpss).

구멍은 모두 누름·뗌 80ms씩(KeyGuard 말하는 중 모드)이고 채우는 방법만 바꾼다.
A. 공격: M5 Pro 키 소리 900타를 하나씩 말소리(LibriSpeech) 1.2초 가운데에 섞고(키 소리 = 말소리 2배),
   방어를 건 뒤 키 창을 잘라 3겹 교차검증으로 naive(방어 전 소리로 학습)·adaptive(방어 후 소리로 학습) 공격자를 잰다.
B. 말소리: 말소리 40개에 키 10타(초당 약 4타)를 섞고 타이핑 구간의 말 알아듣기(ESTOI), 통화 품질(PESQ, DNSMOS),
   조각 메우기 자연스러움(PLCMOS)을 잰다.

    .venv/bin/python -I src/fill_compare.py --out results/fill_compare.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
from pesq import pesq
from pystoi import stoi
from sklearn.model_selection import StratifiedKFold
from speechmos import dnsmos, plcmos

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defense_ops as D  # noqa: E402
from defend_holes import release_peaks  # noqa: E402
from segment import BEFORE, SR  # noqa: E402
from tradeoff_speech import active_rms  # noqa: E402
from train import evaluate, features, fit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ["none", "noise", "plc", "dfhole", "dfhpss", "df"]


def add_decoys(mix, press, release, KX, peak, rel, gain, rng, n=None):
    """가짜 키: 같은 키보드의 진짜 키 소리를 진짜 키와 80ms 넘게 떨어진 아무 자리에 같은 수만큼 섞는다."""
    n = len(press) if n is None else n
    dk = np.zeros_like(mix)
    dpress, drel = [], []
    while len(dpress) < n:
        c = int(rng.integers(press[0], release[-1] + int(0.2 * SR)))
        if min(abs(c - p_) for p_ in list(press) + dpress) < int(0.08 * SR):
            continue
        k = rng.integers(len(KX))
        w = KX[k] / peak[k] * 0.05 * gain
        dk[c - BEFORE:c - BEFORE + len(w)] += w[: len(dk) - c + BEFORE]
        dpress.append(c)
        drel.append(c - BEFORE + rel[k])
    return mix + dk, dpress, drel


def process(mix, press, release, v, rng, level, z=None):
    spans = D.spans_for(press, release, "holes", 80, SR)
    if v == "none":
        return mix
    if v in ("noise", "plc"):
        return D.apply(mix, spans, v, level, rng, sr=SR)
    if v == "df":
        return z
    if v == "dfhole":
        return D.splice(mix, z, spans, SR)
    if v == "dfhpss":  # 구멍 안: 신경망 잡음 제거 뒤 타격음 성분까지 걸러 낸 울림(모음) 성분만
        return D.splice(mix, D.harmonic(z, SR), spans, SR)
    raise ValueError(v)


def load_utts(path, n, min_s, rng):
    files = sorted(path.rglob("*.flac"))
    rng.shuffle(files)
    out = []
    for f in files:
        s, _ = librosa.load(f, sr=SR)
        if len(s) >= min_s * SR:
            out.append(s / active_rms(s) * 0.05)
        if len(out) == n:
            break
    return out


def q16(x):
    return librosa.resample(np.asarray(x, np.float32), orig_sr=SR, target_sr=16000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=Path, default=ROOT / "data/processed/m5pro.npz")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--key-gain", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--skip-attack", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    variants = a.variants.split(",")
    rng = np.random.default_rng(0)
    d = np.load(a.keys)
    KX, ky = d["X"], d["y"]
    rel = release_peaks(KX)
    if "up" in d.files:
        rel = np.where(d["up"] >= 0, d["up"], rel)
    peak = np.array([librosa.feature.rms(y=x[BEFORE:BEFORE + 1600], frame_length=640, hop_length=160)[0].max() for x in KX])
    level = 0.05 * 0.05
    out = {"keys": str(a.keys), "key_gain": a.key_gain, "holes_ms": 80}
    t0 = time.time()

    # B. 말소리
    utts = load_utts(a.speech, 40, 7, rng)
    sq = {v: [] for v in variants}
    for u, s in enumerate(utts):
        keys = np.zeros_like(s)
        press, release = [], []
        t = int((1.5 + rng.uniform(0, 1.5)) * SR)
        for _ in range(10):
            k = rng.integers(len(KX))
            w = KX[k] / peak[k] * 0.05 * a.key_gain
            st = t - BEFORE
            keys[st:st + len(w)] += w[: len(keys) - st]
            press.append(t)
            release.append(st + rel[k])
            t += int(rng.uniform(0.18, 0.30) * SR)
        mix = s + keys
        z = D.deepfilter(mix, SR) if any(v in ("df", "dfhole", "dfhpss") for v in variants) else None
        lo, hi = press[0] - int(0.3 * SR), release[-1] + int(0.3 * SR)
        ref16 = q16(s[lo:hi])
        for v in variants:
            if v == "dfdecoy":  # 가짜 키를 같은 수만큼 섞고 진짜와 똑같이 구멍 안을 걷어 냄
                mixd, dp, dr = add_decoys(mix, press, release, KX, peak, rel, a.key_gain, np.random.default_rng(1000 + u))
                y = D.splice(mixd, D.deepfilter(mixd, SR), D.spans_for(press + dp, release + dr, "holes", 80, SR), SR)
            else:
                y = process(mix, press, release, v, np.random.default_rng(u), level, z)
            y16 = q16(y[lo:hi])
            n16 = y16 / max(1.0, float(np.abs(y16).max()))  # 품질 모델은 −1~1만 받는다(키 소리를 크게 섞은 조건)
            sq[v].append([stoi(s[lo:hi], y[lo:hi], SR, extended=True), pesq(16000, ref16, y16, "wb"),
                          plcmos.run(n16, sr=16000)["plcmos"], dnsmos.run(n16, sr=16000)["ovrl_mos"]])
        print(f"말소리 {u + 1}/{len(utts)}", end="\r", flush=True)
    out["speech"] = {v: dict(zip(["estoi", "pesq", "plcmos", "dnsmos"], np.mean(r, 0).tolist())) for v, r in sq.items()}
    print(f"\n말소리 끝 {time.time() - t0:.0f}초")
    for v, r in out["speech"].items():
        print(f"  {v:7s} ESTOI {r['estoi']:.3f}  PESQ {r['pesq']:.2f}  PLCMOS {r['plcmos']:.2f}  DNSMOS {r['dnsmos']:.2f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    if a.skip_attack:
        return

    # A. 공격: 키마다 말소리 1.2초 가운데에 섞고 방어 → 키 창 자르기
    pool = load_utts(a.speech, 120, 3, np.random.default_rng(1))
    L = KX.shape[1]
    Xv = {v: np.empty_like(KX) for v in variants}
    C = int(0.5 * SR)
    for i in range(len(KX)):
        s = pool[rng.integers(len(pool))]
        o = rng.integers(0, len(s) - int(1.2 * SR))
        mix = s[o:o + int(1.2 * SR)].astype(np.float32).copy()
        mix[C:C + L] += KX[i] / peak[i] * 0.05 * a.key_gain
        press, release = [C + BEFORE], [C + rel[i]]
        z = D.deepfilter(mix, SR) if any(v.startswith("df") for v in variants) else None
        for v in variants:
            Xv[v][i] = process(mix, press, release, v, np.random.default_rng(10_000 + i), level, z)[C:C + L]
        if i % 50 == 0:
            print(f"창 {i}/{len(KX)}", end="\r", flush=True)
    print(f"\n창 만들기 끝 {time.time() - t0:.0f}초", flush=True)
    F = {v: features(Xv[v]) for v in variants}
    acc = {v: {"naive": [], "adaptive": []} for v in variants}
    for k, (tr, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(len(ky)), ky)):
        base = fit(F["none"][tr], ky[tr], a.epochs, seed=k)
        for v in variants:
            acc[v]["naive"].append(evaluate(base, F[v][te], ky[te])["top1"])
            net = base if v == "none" else fit(F[v][tr], ky[tr], a.epochs, seed=k)
            acc[v]["adaptive"].append(evaluate(net, F[v][te], ky[te])["top1"])
            print(f"  겹 {k + 1} {v:7s} naive {acc[v]['naive'][-1]:.3f} adaptive {acc[v]['adaptive'][-1]:.3f}  ({time.time() - t0:.0f}초)", flush=True)
    out["attack"] = {v: {kk: float(np.mean(vv)) for kk, vv in r.items()} for v, r in acc.items()}
    out["chance"] = 1 / 36
    for v, r in out["attack"].items():
        print(f"{v:7s} naive {r['naive']:.3f}  adaptive {r['adaptive']:.3f}")
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
