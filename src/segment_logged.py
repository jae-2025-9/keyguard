"""record.py로 모은 녹음을 키 소리 단위로 잘라 npz로 만든다.

기록된 키 시각은 터미널을 거쳐 몇십 ms 늦게 찍히므로, 그 시각 앞쪽에서 실제 소리가 시작하는
지점을 녹음 에너지로 다시 찾는다. 자르는 길이와 표본화율은 segment.py와 같다(32kHz, 앞 75ms·뒤 300ms).

    .venv/bin/python -I src/segment_logged.py data/mine/session1 data/processed/mine1.npz
"""
import argparse
import csv
import sys
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segment import AFTER, BEFORE, KEYS, SR, cut  # noqa: E402

HOP = int(0.005 * SR)


def envelope(y, sr=SR):
    """1ms 이동 RMS 포락선."""
    w = max(int(0.001 * sr), 1)
    return np.sqrt(np.convolve(np.asarray(y, np.float64) ** 2, np.ones(w) / w, mode="same"))


def onset_fine(env, t, bg, sr=SR, frac=0.05, look=0.06, max_back=0.03):
    """시각 t(초) ±look 안의 가장 큰 봉우리에서 거슬러 올라가, 포락선이 배경→봉우리의 frac를 처음 넘는 샘플.

    소리가 들리기 시작하는 시점이다. 20ms 창 RMS(refine)는 창 길이 탓에 시작을 몇 ms 이르게 잡는다
    (합성 클릭에서 −5ms, 이 방법은 1ms 안). 키 창을 자를 때는 refine을, 시차를 잴 때는 이것을 쓴다.
    """
    a, b = max(int((t - look) * sr), 0), min(int((t + look) * sr), len(env))
    e = env[a:b]
    p = int(np.argmax(e))
    thr = bg + frac * (e[p] - bg)
    q = p
    while q > 0 and e[q - 1] > thr and p - q < int(max_back * sr):
        q -= 1
    return a + q


def refine(rms, t, look_back=0.15, look_ahead=0.04):
    """기록 시각 t(초) 근처에서 가장 큰 에너지 봉우리를 찾고, 그 앞에서 소리가 오르기 시작한 샘플을 돌려준다."""
    a = max(int((t - look_back) / 0.005), 0)
    b = min(int((t + look_ahead) / 0.005), len(rms) - 1)
    p = a + int(np.argmax(rms[a:b + 1]))
    thr = rms[p] * 0.2
    q = p
    while q > 0 and rms[q - 1] > thr and p - q < 8:
        q -= 1
    return q * HOP, p * HOP


def release_peak(rms, t, look_back=0.04, look_ahead=0.04):
    """기록된 뗀 시각 근처의 봉우리(샘플). 누른 소리의 꼬리가 더 클 수 있어 최댓값 대신 봉우리 중 가장 뚜렷한 것."""
    a = max(int((t - look_back) / 0.005), 1)
    b = min(int((t + look_ahead) / 0.005), len(rms) - 1)
    p, pr = find_peaks(rms[a:b + 1], prominence=0)
    if len(p) == 0:
        return None
    return (a + p[np.argmax(pr["prominences"])]) * HOP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path, help="record.py 저장 경로(확장자 없이)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-gap", type=float, default=0.25, help="앞뒤 키와 이보다 가까우면 버린다(소리 겹침)")
    a = ap.parse_args()

    y, _ = librosa.load(f"{a.session}.wav", sr=SR, mono=True)
    rows = list(csv.DictReader(open(f"{a.session}.keys.csv")))
    ts = np.array([float(r.get("t_down", r.get("t"))) for r in rows])
    tu = np.array([float(r["t_up"]) if r.get("t_up") else np.nan for r in rows])
    rms = librosa.feature.rms(y=y, frame_length=HOP * 4, hop_length=HOP, center=True)[0]

    starts, labels, lags, ups = [], [], [], []
    for i, r in enumerate(rows):
        prev_gap = ts[i] - ts[i - 1] if i > 0 else 9
        next_gap = ts[i + 1] - ts[i] if i + 1 < len(ts) else 9
        if min(prev_gap, next_gap) < a.min_gap:
            continue
        s, p = refine(rms, ts[i])
        starts.append(s)
        labels.append(KEYS.index(r["key"]))
        lags.append(ts[i] - s / SR)
        # 뗀 시각: 누른 시각과 같은 만큼 늦게 찍혔다고 보고 옮긴 뒤, 그 근처 뗌 봉우리로 다시 맞춘다.
        # 잘라 낸 창 안에서의 위치(샘플)로 저장하고, 기록이 없거나 창 밖이면 -1.
        u = -1
        if not np.isnan(tu[i]):
            guess = tu[i] - (ts[i] - s / SR)
            u = release_peak(rms, guess + 0.01)
            u = int(u - s + BEFORE) if u is not None else -1
            if not (BEFORE < u < BEFORE + AFTER):
                u = -1
        ups.append(u)
    X = cut(y, np.array(starts))
    np.savez_compressed(a.out, X=X, y=np.array(labels), up=np.array(ups), keys=np.array(list(KEYS)))
    lags = np.array(lags) * 1000
    print(f"{a.out} {X.shape}  버린 키 {len(rows) - len(starts)}개  "
          f"기록 시각−소리 시작: 중앙 {np.median(lags):.0f}ms, 10–90% {np.percentile(lags, 10):.0f}–{np.percentile(lags, 90):.0f}ms")
    ups = np.array(ups)
    if (ups >= 0).any():
        print(f"뗌 위치 찾음 {int((ups >= 0).sum())}/{len(ups)}, 누름→뗌 봉우리 중앙 {np.median(ups[ups >= 0] - BEFORE) / SR * 1000:.0f}ms")
    counts = np.bincount(labels, minlength=len(KEYS))
    print("키별 개수 최소", counts.min(), "최대", counts.max())


if __name__ == "__main__":
    main()
