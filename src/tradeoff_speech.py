"""그래프용 말소리 손상: 말하면서 타이핑할 때 방어가 말을 얼마나 망가뜨리나.

깨끗한 말소리(LibriSpeech dev-clean-2)에 맥북 키 소리(공개 데이터 줌 녹음) 10타를 초당 약 4타로 섞고,
방어마다 타이핑 구간(첫 누름−0.3초 ~ 마지막 뗌+0.3초)의 ESTOI·STOI를 깨끗한 말소리와 비교한다.
ESTOI는 0~1, 1이면 원래 말과 똑같이 알아듣는다는 뜻이다.

VAD 점검: 같은 키 소리를 말 없이 넣었을 때 webrtcvad가 말로 착각하는 비율(모드 선택이 틀리는 비율)과
말이 있을 때 말로 잡는 비율을 같이 잰다.

    .venv/bin/python -I src/tradeoff_speech.py --out results/tradeoff_speech.json
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np
import webrtcvad
from pystoi import stoi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defense_ops as D  # noqa: E402
from defend_holes import release_peaks  # noqa: E402
from segment import BEFORE, SR  # noqa: E402
from tradeoff_attack import CONDS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def active_rms(s):
    f = librosa.feature.rms(y=s, frame_length=640, hop_length=320)[0]
    return float(np.sqrt(np.mean(f[f > f.max() * 0.03] ** 2)))


def vad_ratio(x, a, b, vad):
    """구간 [a, b)에서 30ms 프레임 중 말로 판정된 비율."""
    y = librosa.resample(x[a:b], orig_sr=SR, target_sr=16000)
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes()
    n = 480 * 2
    frames = [pcm[i:i + n] for i in range(0, len(pcm) - n + 1, n)]
    return float(np.mean([vad.is_speech(f, 16000) for f in frames])) if frames else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", type=Path, default=ROOT / "data/processed/zoom.npz")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--key-gain", type=float, default=2.0, help="키 누름 봉우리 크기 / 말소리 평균 크기")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    conds = a.conds.split(",")

    d = np.load(a.keys)
    KX = d["X"]
    rel = release_peaks(KX)
    if "up" in d.files:  # 실제 키 기록의 뗀 시각
        rel = np.where(d["up"] >= 0, d["up"], rel)
    hop = 160
    peak = np.array([librosa.feature.rms(y=x[BEFORE:BEFORE + 1600], frame_length=640, hop_length=hop)[0].max() for x in KX])

    files = sorted(a.speech.rglob("*.flac"))
    rng.shuffle(files)
    utts = []
    for f in files:
        s, _ = librosa.load(f, sr=SR)
        if len(s) >= 7 * SR:
            utts.append(s)
        if len(utts) == a.n:
            break

    vad = webrtcvad.Vad(3)
    res = {c: {"estoi": [], "stoi": [], "muted_frac": []} for c in ["none"] + conds}
    vad_keys_only, vad_with_speech = [], []
    for u, s in enumerate(utts):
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
        mix = s + keys
        lo, hi = press[0] - int(0.3 * SR), release[-1] + int(0.3 * SR)
        vad_keys_only.append(vad_ratio(keys + rng.normal(0, 1e-4, len(keys)), press[0], release[-1], vad))
        vad_with_speech.append(vad_ratio(mix, press[0], release[-1], vad))
        level = 0.05 * 0.05  # 채우는 잡음: 말소리보다 26dB 작게 고정
        for c in ["none"] + conds:
            if c == "none":
                y, spans = mix, []
            elif c == "deepfilter":
                y, spans = D.deepfilter(mix, SR), []
            elif c == "burst":
                spans = D.spans_for(press, release, "burst", 0, SR)
                y = D.apply(mix, spans, "noise", level, rng)
            else:
                mode, L = c.split(":")
                spans = D.spans_for(press, release, mode, int(L), SR)
                y = D.apply(mix, spans, "noise", level, rng)
            res[c]["estoi"].append(stoi(s[lo:hi], y[lo:hi], SR, extended=True))
            res[c]["stoi"].append(stoi(s[lo:hi], y[lo:hi], SR, extended=False))
            res[c]["muted_frac"].append(D.muted_samples([(p - lo, q - lo) for p, q in spans], hi - lo) / (hi - lo))
        print(f"{u + 1}/{len(utts)}", end=" ", flush=True)
    clean_ref = float(np.mean([stoi(s, s, SR, extended=True) for s in utts[:3]]))
    out = {
        "n_utts": len(utts), "key_gain": a.key_gain, "keys": str(a.keys), "estoi_clean_ref": clean_ref,
        "vad_keys_only_speech_ratio": float(np.mean(vad_keys_only)),
        "vad_with_speech_ratio": float(np.mean(vad_with_speech)),
        "rows": [{"cond": c, **{k: float(np.mean(v)) for k, v in r.items()}, "estoi_sd": float(np.std(r["estoi"]))} for c, r in res.items()],
    }
    print()
    for r in out["rows"]:
        print(f"{r['cond']:12s} ESTOI {r['estoi']:.3f}±{r['estoi_sd']:.3f}  STOI {r['stoi']:.3f}  지운 비율 {r['muted_frac']:.2f}")
    print(f"VAD: 키 소리만 있을 때 말로 착각 {out['vad_keys_only_speech_ratio']:.2f}, 말+키일 때 말로 잡음 {out['vad_with_speech_ratio']:.2f}")
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
