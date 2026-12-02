"""실기 시험 기록(마이크 원본 + 키 시각)을 KeyGuard에 다시 통과시켜 키 시각 자동 보정 전후를 비교한다.

실시간과 같은 처리기(Guard)에 같은 블록 크기로 넣고, 키 이벤트는 기록된 자리에 그대로 알린다.
보정을 끈 결과는 시험 당시(보정 기능이 없던 때) KeyGuard가 낸 소리와 같다.

    .venv/bin/python -I src/live_replay.py results/live_1202_153921 --out results/live_replay.json
"""
import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard as G  # noqa: E402
import live_check as C  # noqa: E402


def replay(src, d, calibrate):
    meta0 = json.loads((src / "meta.json").read_text())
    shutil.copy(src / "raw.wav", d / "raw.wav")
    st = G.run_file(src / "raw.wav", src / "keys.csv", d / "guarded.wav", G.Config(mode="auto", calibrate=calibrate),
                    event_latency_ms=0.0)
    sr = meta0["sr"]
    dec = {i: int(s) for i, s in st.decisions}
    rows = list(csv.DictReader(open(src / "keys.csv")))
    for r in rows:  # 키별 말하는 중 판정은 이번 처리 결과로
        r["speaking"] = dec.get(int(float(r["t_down"]) * sr), r.get("speaking", ""))
    with open(d / "keys.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "t_down", "t_up", "speaking"])
        w.writeheader()
        w.writerows(rows)
    meta = dict(meta0, xruns=0, xrun_at=[], offset_ms=round(st.offset_ms, 1), cal_n=st.cal_n,
                keys_while_speaking=st.keys_while_speaking)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    return C.analyze(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.session / "meta.json").read_text())
    res = {"session": a.session.name, "devices": meta["devices"], "sr": meta["sr"], "seconds": meta["seconds"],
           "live_xruns": meta.get("xruns")}
    for name, cal in [("nocal", False), ("cal", True)]:
        with tempfile.TemporaryDirectory() as tmp:
            r = replay(a.session, Path(tmp), cal)
        res[name] = r
        print(f"===== {'보정 없음(시험 당시와 같음)' if not cal else '자동 보정'}")
        print(C.report(r))
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
