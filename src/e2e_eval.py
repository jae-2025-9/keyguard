"""끝에서 끝까지 검증: 실제 녹음을 실제 방어 프로그램(guard.py)에 통과시킨 뒤 공격·말소리를 잰다.

1. record.py 녹음(키 섞어 한 번에, 누름·뗌 시각 기록)에 60초마다 번갈아 말소리를 덮어씌운다.
   말소리는 LibriSpeech, 크기는 키 누름 봉우리가 말소리 평균의 --key-gain배가 되게 맞춘다.
2. guard.py 파일 모드(auto: Silero VAD로 모드 선택, 키 이벤트 10ms 늦게 도착)로 처리한다.
3. 키마다 같은 위치에서 창을 잘라 공격한다.
   - naive: 방어 없는 원래 녹음으로 학습한 모델
   - adaptive: 방어된 녹음으로 다시 학습한 모델
   말 없는 구간 키와 말하는 구간 키를 나눠 보고, 모드 판정이 맞았는지도 센다.
4. 말소리 구간마다 ESTOI(깨끗한 말 vs 방어 전/후)를 잰다.

    .venv/bin/python -I src/e2e_eval.py data/mine/Mac17_9_1202_0008 --out results/e2e_m5pro.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from pystoi import stoi
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard as G  # noqa: E402
from segment import KEYS, SR, cut  # noqa: E402
from segment_logged import HOP, refine  # noqa: E402
from train import evaluate, features, fit  # noqa: E402
from tradeoff_speech import active_rms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def speech_track(n, sr, blocks, files, rng):
    """[0, n) 길이의 말소리 트랙. blocks에 든 (시작, 끝) 구간만 말을 채운다."""
    out = np.zeros(n, np.float32)
    fi = 0
    for a, b in blocks:
        t = a
        while t < b:
            s, _ = librosa.load(files[fi % len(files)], sr=sr)
            fi += 1
            s = s / active_rms(s) * 0.05
            m = min(len(s), b - t)
            out[t:t + m] = s[:m]
            t += m + int(rng.uniform(0.2, 0.5) * sr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path, help="record.py 저장 경로(확장자 없이)")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--block", type=float, default=60.0, help="말 있음/없음 번갈아 바꾸는 간격(초)")
    ap.add_argument("--key-gain", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--workdir", type=Path, default=ROOT / "data/e2e")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--estoi-only", action="store_true", help="방어 처리와 말 알아듣기만 재고 공격 학습은 건너뜀")
    ap.add_argument("--decoys", action="store_true", help="리듬 숨기기(가짜 키) 켬")
    ap.add_argument("--decoy-pre", type=float, default=75.0)
    ap.add_argument("--decoy-post", type=float, default=80.0)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    a.workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    x, sr = sf.read(f"{a.session}.wav", dtype="float32", always_2d=True)
    x = x[:, 0]
    rows = list(csv.DictReader(open(f"{a.session}.keys.csv")))
    td = np.array([float(r["t_down"]) for r in rows])
    y_lab = np.array([KEYS.index(r["key"]) for r in rows])

    # 키 누름 시작점(32kHz)을 원래 녹음에서 찾는다. 모든 버전에서 같은 위치로 자른다.
    x32 = librosa.resample(x, orig_sr=sr, target_sr=SR)
    rms = librosa.feature.rms(y=x32, frame_length=HOP * 4, hop_length=HOP, center=True)[0]
    starts, peaks = zip(*[refine(rms, t) for t in td])
    starts = np.array(starts)
    key_peak = float(np.median(rms[np.array(peaks) // HOP]))

    # 말소리: 60초마다 번갈아(홀수 블록에 말)
    B = int(a.block * sr)
    blocks = [(i, min(i + B, len(x))) for i in range(B, len(x), 2 * B)]
    files = sorted(a.speech.rglob("*.flac"))
    rng.shuffle(files)
    sp = speech_track(len(x), sr, blocks, files, rng)
    sp *= (key_peak / a.key_gain) / 0.05
    mix = (x + sp).astype(np.float32)
    in_speech = np.array([any(lo <= t * sr < hi for lo, hi in blocks) for t in td])
    sf.write(a.workdir / "mix.wav", mix, sr, subtype="FLOAT")
    print(f"말소리 블록 {len(blocks)}개, 말하는 구간 키 {in_speech.sum()}타 / 말 없는 구간 키 {(~in_speech).sum()}타 ({time.time() - t0:.0f}s)", flush=True)

    stats = G.run_file(a.workdir / "mix.wav", f"{a.session}.keys.csv", a.workdir / "guarded.wav", G.Config(mode="auto", decoys=a.decoys, decoy_pre_ms=a.decoy_pre, decoy_post_ms=a.decoy_post), event_latency_ms=10)
    gd, _ = sf.read(a.workdir / "guarded.wav", dtype="float32")
    dec = np.array([spk for _, spk in stats.decisions])
    print(f"방어 처리 끝: 지운 비율 {stats.muted / stats.total * 100:.1f}%, 경고 {len(stats.warnings)}번 ({time.time() - t0:.0f}s)", flush=True)

    # 말소리 손상: 말 블록마다 ESTOI
    est_mix = [stoi(sp[lo:hi], mix[lo:hi], sr, extended=True) for lo, hi in blocks]
    est_gd = [stoi(sp[lo:hi], gd[lo:hi], sr, extended=True) for lo, hi in blocks]
    muted_speech = float(np.mean([np.mean(np.abs(gd[lo:hi] - mix[lo:hi]) > 1e-6) for lo, hi in blocks]))
    if a.estoi_only:
        print(f"ESTOI {np.mean(est_mix):.3f} -> {np.mean(est_gd):.3f}, 가짜 키 {stats.decoys}타", flush=True)
        return

    # 공격: 같은 위치에서 창 자르기
    W = {name: cut(librosa.resample(sig, orig_sr=sr, target_sr=SR), starts) for name, sig in
         [("clean", x), ("mix", mix), ("guarded", gd)]}
    F = {k: features(v) for k, v in W.items()}
    res = {"naive_mix": [], "adaptive_mix": [], "naive_guarded": [], "adaptive_guarded": []}
    grp = {g: {k: [] for k in res} for g in ["speech", "silent"]}
    for k, (tr, te) in enumerate(StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(len(y_lab)), y_lab)):
        m_clean = fit(F["clean"][tr], y_lab[tr], a.epochs, seed=k)
        m_adapt = fit(F["guarded"][tr], y_lab[tr], a.epochs, seed=k)
        m_mix = fit(F["mix"][tr], y_lab[tr], a.epochs, seed=k)  # 방어 없이 말소리 섞인 녹음으로 학습한 공격자
        preds = {"naive_mix": evaluate(m_clean, F["mix"][te], y_lab[te])["pred"],
                 "adaptive_mix": evaluate(m_mix, F["mix"][te], y_lab[te])["pred"],
                 "naive_guarded": evaluate(m_clean, F["guarded"][te], y_lab[te])["pred"],
                 "adaptive_guarded": evaluate(m_adapt, F["guarded"][te], y_lab[te])["pred"]}
        for name, p in preds.items():
            ok = np.array(p) == y_lab[te]
            res[name].append(ok.mean())
            grp["speech"][name] += list(ok[in_speech[te]])
            grp["silent"][name] += list(ok[~in_speech[te]])
        print(f"fold {k} ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "session": str(a.session), "key_gain": a.key_gain, "keys": len(rows), "keys_in_speech": int(in_speech.sum()),
        "mode_decision": {"speech_keys_judged_speaking": float(dec[in_speech].mean()), "silent_keys_judged_silent": float(1 - dec[~in_speech].mean())},
        "muted_total": stats.muted / stats.total, "muted_in_speech_blocks": muted_speech, "warnings": len(stats.warnings),
        "estoi_mix": float(np.mean(est_mix)), "estoi_guarded": float(np.mean(est_gd)),
        "attack_all": {k: float(np.mean(v)) for k, v in res.items()},
        "attack_speech": {k: float(np.mean(v)) for k, v in grp["speech"].items()},
        "attack_silent": {k: float(np.mean(v)) for k, v in grp["silent"].items()},
        "chance": 1 / 36,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
