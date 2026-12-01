"""모드 선택(말 없으면 통째로 지움 / 말하면 짧은 구멍)에 쓸 음성 구간 검출(VAD) 비교.

타이핑 묶음마다 '말이 있나'를 판정한다. 키 소리만 있는 묶음은 '말 없음', 말+키 묶음은 '말 있음'이 정답.
- webrtc / silero: 녹음 그대로 판정
- *_masked: 키를 누른 시각~뗀 시각+80ms 구간(위치를 이미 안다)을 빼고 남은 프레임으로만 판정

    .venv/bin/python -I src/vad_check.py --out results/vad_check.json
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import webrtcvad
from silero_vad import load_silero_vad

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defend_holes import release_peaks  # noqa: E402
from segment import BEFORE, SR  # noqa: E402
from tradeoff_speech import active_rms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FS = 16000


def frame_probs(x16, kind, models):
    """16kHz 신호의 프레임별 말 확률(또는 0/1)과 프레임 길이(샘플)."""
    if kind == "webrtc":
        n = 480
        pcm = (np.clip(x16, -1, 1) * 32767).astype(np.int16)
        return np.array([models["webrtc"].is_speech(pcm[i:i + n].tobytes(), FS) for i in range(0, len(pcm) - n + 1, n)], float), n
    n = 512
    m = models["silero"]
    m.reset_states()
    t = torch.from_numpy(x16.astype(np.float32))
    return np.array([m(t[i:i + n], FS).item() for i in range(0, len(t) - n + 1, n)]), n


def decide(x, press, release, kind, masked, models):
    lo, hi = press[0], release[-1] + int(0.08 * SR)
    x16 = librosa.resample(x, orig_sr=SR, target_sr=FS)
    p, n = frame_probs(x16, kind, models)
    keep = np.zeros(len(p), bool)
    a16, b16 = lo * FS // SR, hi * FS // SR
    keep[a16 // n: b16 // n] = True
    if masked:
        for s, e in zip(press, release):
            keep[max((s - int(0.005 * SR)) * FS // SR // n, 0): ((e + int(0.08 * SR)) * FS // SR) // n + 1] = False
    if keep.sum() == 0:
        return 0.0
    return float(np.mean(p[keep] > 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=Path, default=ROOT / "data/processed/zoom.npz")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--key-gain", type=float, default=2.0)
    ap.add_argument("--thr", type=float, default=0.3, help="남은 프레임 중 이 비율 넘게 말이면 '말 있음'")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    models = {"webrtc": webrtcvad.Vad(3), "silero": load_silero_vad()}

    d = np.load(a.keys)
    KX = d["X"]
    rel = release_peaks(KX)
    peak = np.array([librosa.feature.rms(y=x[BEFORE:BEFORE + 1600], frame_length=640, hop_length=160)[0].max() for x in KX])
    files = sorted(a.speech.rglob("*.flac"))
    rng.shuffle(files)

    methods = [("webrtc", False), ("webrtc", True), ("silero", False), ("silero", True)]
    ratios = {f"{k}{'_masked' if m else ''}": {"keys_only": [], "speech": []} for k, m in methods}
    used = 0
    for f in files:
        s, _ = librosa.load(f, sr=SR)
        if len(s) < 7 * SR:
            continue
        s = s / active_rms(s) * 0.05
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
        bg = rng.normal(0, 5e-4, len(s)).astype(np.float32)  # 조용한 방의 바닥 잡음
        for k, m in methods:
            name = f"{k}{'_masked' if m else ''}"
            ratios[name]["keys_only"].append(decide(keys + bg, press, release, k, m, models))
            ratios[name]["speech"].append(decide(s + keys + bg, press, release, k, m, models))
        used += 1
        if used == a.n:
            break

    out = {"n": used, "thr": a.thr, "methods": {}}
    for name, r in ratios.items():
        ko, sp = np.array(r["keys_only"]), np.array(r["speech"])
        out["methods"][name] = {
            "keys_only_mean_ratio": float(ko.mean()), "speech_mean_ratio": float(sp.mean()),
            "keys_only_correct": float(np.mean(ko <= a.thr)),  # 말 없음으로 맞게 판정 → 통째로 지움
            "speech_correct": float(np.mean(sp > a.thr)),       # 말 있음으로 맞게 판정 → 짧은 구멍
        }
        o = out["methods"][name]
        print(f"{name:15s} 키만: 말 비율 {o['keys_only_mean_ratio']:.2f}, '말 없음' 정답 {o['keys_only_correct']:.2f} | "
              f"말+키: 말 비율 {o['speech_mean_ratio']:.2f}, '말 있음' 정답 {o['speech_correct']:.2f}")
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
