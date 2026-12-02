"""키 이벤트(누름·뗌) 시각과 실제 소리 시작의 차이 통계. 실시간 방어가 이벤트만 보고 소리를 제때 지울 수 있는지의 근거.

소리 시작 = 1ms 포락선이 배경에서 봉우리까지의 5%를 처음 넘는 곳(segment_logged.onset_fine).
20ms 창 RMS로 재면 창 길이 탓에 시작을 몇 ms 이르게 잡아 참고값(coarse)으로만 남긴다.

    .venv/bin/python -I src/lag_stats.py data/mine/Mac17_9_1202_0008 --out results/m5pro_lag.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from segment import SR  # noqa: E402
from segment_logged import HOP, envelope, onset_fine, refine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    y, _ = librosa.load(f"{a.session}.wav", sr=SR, mono=True)
    rows = list(csv.DictReader(open(f"{a.session}.keys.csv")))
    env = envelope(y)
    bg = float(np.percentile(env, 20))
    td = [float(r["t_down"]) for r in rows]
    lag = np.array([(t - onset_fine(env, t, bg) / SR) * 1000 for t in td])
    rms = librosa.feature.rms(y=y, frame_length=HOP * 4, hop_length=HOP, center=True)[0]
    coarse = np.array([(t - refine(rms, t)[0] / SR) * 1000 for t in td])
    hold = np.array([(float(r["t_up"]) - float(r["t_down"])) * 1000 for r in rows])
    out = {"n": len(rows), "lag_ms_median": float(np.median(lag)), "lag_ms_p10": float(np.percentile(lag, 10)),
           "lag_ms_p90": float(np.percentile(lag, 90)), "lag_ms_max": float(lag.max()), "lag_ms_min": float(lag.min()),
           "coarse_20ms_window_median": float(np.median(coarse)), "hold_ms_median": float(np.median(hold)),
           "note": "음수 = 키 이벤트가 소리 시작보다 먼저 기록됨. 소리 시작은 1ms 포락선 5% 문턱"}
    print(json.dumps(out, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
