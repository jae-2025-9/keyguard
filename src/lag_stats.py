"""키 이벤트(누름·뗌) 시각과 실제 소리 시작의 차이 통계. 실시간 방어가 이벤트만 보고 소리를 제때 지울 수 있는지의 근거.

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
from segment_logged import HOP, refine  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("session", type=Path)
ap.add_argument("--out", type=Path)
a = ap.parse_args()
y, _ = librosa.load(f"{a.session}.wav", sr=SR, mono=True)
rows = list(csv.DictReader(open(f"{a.session}.keys.csv")))
rms = librosa.feature.rms(y=y, frame_length=HOP * 4, hop_length=HOP, center=True)[0]
lag = np.array([(float(r["t_down"]) - refine(rms, float(r["t_down"]))[0] / SR) * 1000 for r in rows])
hold = np.array([(float(r["t_up"]) - float(r["t_down"])) * 1000 for r in rows])
out = {"n": len(rows), "lag_ms_median": float(np.median(lag)), "lag_ms_p10": float(np.percentile(lag, 10)),
       "lag_ms_p90": float(np.percentile(lag, 90)), "hold_ms_median": float(np.median(hold)),
       "note": "양수 = 키 이벤트가 소리 시작보다 늦게 기록됨"}
print(json.dumps(out, ensure_ascii=False))
if a.out:
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))
