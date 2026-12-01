"""녹음에서 키 소리 구간을 잘라 npz로 저장한다.

공개 데이터셋(Harrison 2023)은 파일 하나에 같은 키를 25번 친 소리가 들어 있다.
에너지 봉우리를 찾아 가장 뚜렷한 25개를 키 입력으로 보고, 앞뒤를 일정 길이로 자른다.
모든 녹음을 32kHz 모노로 맞춰 경로(폰·줌·내 맥북) 사이 비교가 가능하게 한다.
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
from scipy.signal import find_peaks

SR = 32000
BEFORE = int(0.075 * SR)  # 누르기 직전
AFTER = int(0.300 * SR)   # 누르는 소리 + 떼는 소리
KEYS = "1234567890qwertyuiopasdfghjklzxcvbnm"


def onsets(y, n, sr=SR, gap=0.3):
    """에너지 봉우리 중 가장 뚜렷한 n개의 시각(샘플)을 돌려준다."""
    hop = int(0.005 * sr)
    rms = librosa.feature.rms(y=y, frame_length=hop * 4, hop_length=hop, center=True)[0]
    peaks, props = find_peaks(rms, distance=int(gap / 0.005), prominence=0)
    if len(peaks) < n:
        raise ValueError(f"봉우리 {len(peaks)}개 < {n}개")
    top = peaks[np.argsort(props["prominences"])[::-1][:n]]
    top.sort()
    # 봉우리는 소리가 가장 큰 지점이라, 앞쪽으로 에너지가 처음 오르는 지점을 시작점으로 잡는다.
    starts = []
    for p in top:
        thr = rms[p] * 0.2
        q = p
        while q > 0 and rms[q - 1] > thr and p - q < int(0.04 / 0.005):
            q -= 1
        starts.append(q * hop)
    return np.array(starts), rms, top


def cut(y, starts):
    out = []
    for s in starts:
        a, b = s - BEFORE, s + AFTER
        seg = y[max(a, 0):b]
        if a < 0:
            seg = np.pad(seg, (-a, 0))
        if len(seg) < BEFORE + AFTER:
            seg = np.pad(seg, (0, BEFORE + AFTER - len(seg)))
        out.append(seg.astype(np.float32))
    return np.stack(out)


def load(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="키별 wav가 든 폴더")
    ap.add_argument("out", type=Path)
    ap.add_argument("--per-key", type=int, default=25)
    ap.add_argument("--skip", type=float, default=1.0, help="앞부분 잘라낼 초")
    ap.add_argument("--gap", type=float, default=0.3, help="키 입력 사이 최소 간격(초). 떼는 소리를 따로 잡지 않게 한다")
    a = ap.parse_args()

    X, y = [], []
    for i, k in enumerate(KEYS):
        f = next((p for p in a.src.glob("*.wav") if p.stem.lower() == k), None)
        if f is None:
            raise SystemExit(f"{k} 파일 없음")
        sig = load(f)[int(a.skip * SR):]
        starts, _, _ = onsets(sig, a.per_key, gap=a.gap)
        X.append(cut(sig, starts))
        y += [i] * len(starts)
    X = np.concatenate(X)
    np.savez_compressed(a.out, X=X, y=np.array(y), keys=np.array(list(KEYS)))
    print(a.out, X.shape)


if __name__ == "__main__":
    main()
