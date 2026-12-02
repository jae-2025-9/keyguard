"""실시간 시험 판정: `guard.py live --save 폴더`로 남긴 기록을 읽어, 실제 장치에서 키 소리가 제때 지워졌는지 잰다.

    .venv/bin/python -I src/live_check.py results/live1

보는 것
1. 키 이벤트와 실제 소리 시작의 시차(lag_stats.py와 같은 방법, 음수 = 이벤트가 먼저). KeyGuard는 누름 30ms 앞부터 지운다.
   실시간 경로의 시각 변환(stream.time → 샘플 위치)이 어긋나면 여기서 드러난다.
2. 누른 소리·뗀 소리가 내보낸 소리에서 얼마나 줄었나(dB). 12dB 넘게 줄면 지운 것으로 센다.
   마이크 원본에서 배경보다 12dB 이상 큰 키 소리만 센다(작아서 안 잡힌 키는 따로 적는다).
3. 오디오 끊김(xrun) 횟수.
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
from segment_logged import HOP, envelope, onset_fine, refine, release_peak  # noqa: E402

ERASED_DB = 12.0   # 이만큼 넘게 줄면 지운 것
AUDIBLE = 4.0      # 원본에서 배경의 이 배(12dB) 이상이어야 키 소리로 센다


def seg_rms(x, a, b):
    a, b = max(a, 0), min(b, len(x))
    return float(np.sqrt(np.mean(x[a:b] ** 2) + 1e-12)) if b > a else 0.0


def analyze(d):
    d = Path(d)
    raw, _ = librosa.load(d / "raw.wav", sr=SR, mono=True)
    out, _ = librosa.load(d / "guarded.wav", sr=SR, mono=True)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    rows = list(csv.DictReader(open(d / "keys.csv")))
    rms = librosa.feature.rms(y=raw, frame_length=HOP * 4, hop_length=HOP, center=True)[0]
    bg = float(np.percentile(rms, 10))  # 방 배경(가장 조용한 순간들)
    env = envelope(raw)
    env_bg = float(np.percentile(env, 20))
    ms = lambda v: int(v / 1000 * SR)  # noqa: E731

    press, release, quiet = [], [], 0
    for r in rows:
        t = float(r["t_down"])
        _, pk = refine(rms, t, look_back=0.06, look_ahead=0.06)
        if rms[pk // HOP] < AUDIBLE * bg:
            quiet += 1
            continue
        on = onset_fine(env, t, env_bg)
        a, b = on, on + ms(40)
        red = 20 * np.log10(seg_rms(raw, a, b) / max(seg_rms(out, a, b), 1e-9))
        press.append({"key": r["key"], "t": t, "lag_ms": (t - on / SR) * 1000, "drop_db": float(red),
                      "speaking": r.get("speaking", "")})
        if r.get("t_up"):
            rp = release_peak(rms, float(r["t_up"]))
            if rp is not None and rms[rp // HOP] >= AUDIBLE * bg:
                a, b = rp - ms(10), rp + ms(30)
                red = 20 * np.log10(seg_rms(raw, a, b) / max(seg_rms(out, a, b), 1e-9))
                release.append({"key": r["key"], "t": float(r["t_up"]), "drop_db": float(red)})

    lag = np.array([p["lag_ms"] for p in press]) if press else np.zeros(0)
    erased = lambda xs: float(np.mean([x["drop_db"] >= ERASED_DB for x in xs])) if xs else None  # noqa: E731
    res = {
        "keys_logged": len(rows), "keys_heard": len(press), "keys_too_quiet": quiet,
        "lag_ms_median": float(np.median(lag)) if len(lag) else None,
        "lag_ms_p10": float(np.percentile(lag, 10)) if len(lag) else None,
        "lag_ms_p90": float(np.percentile(lag, 90)) if len(lag) else None,
        "press_erased": erased(press), "release_heard": len(release), "release_erased": erased(release),
        "press_erased_silent": erased([p for p in press if p["speaking"] == "0"]),
        "press_erased_speaking": erased([p for p in press if p["speaking"] == "1"]),
        "heard_silent": sum(p["speaking"] == "0" for p in press), "heard_speaking": sum(p["speaking"] == "1" for p in press),
        "press_drop_db_median": float(np.median([p["drop_db"] for p in press])) if press else None,
        "worst": sorted(press, key=lambda p: p["drop_db"])[:5],
        "xruns": meta.get("xruns"), "keys_while_speaking": meta.get("keys_while_speaking"),
        "seconds": meta.get("seconds"), "devices": meta.get("devices"), "mode": meta.get("mode"),
    }
    ok = res["press_erased"] is not None and res["press_erased"] >= 0.95 and (res["release_erased"] or 1) >= 0.9 \
        and not res["xruns"] and len(press) >= 20
    res["pass"] = bool(ok)
    return res


def report(res):
    f = lambda v, nd=1: "—" if v is None else f"{v:.{nd}f}"  # noqa: E731
    pct = lambda v: "—" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    lines = [
        f"장치: {res['devices']}  모드 {res['mode']}  길이 {f(res['seconds'], 0)}초",
        f"키 기록 {res['keys_logged']}타 중 소리로 잡힌 키 {res['keys_heard']}타 (작아서 안 잡힘 {res['keys_too_quiet']}타), "
        f"말하면서 친 키 {res['keys_while_speaking']}타",
        f"키 이벤트 − 소리 시작: 중앙 {f(res['lag_ms_median'])}ms (10~90% {f(res['lag_ms_p10'])} ~ {f(res['lag_ms_p90'])}ms, "
        f"음수 = 이벤트가 먼저)  ※ KeyGuard는 누름 30ms 앞부터 지운다",
        f"누른 소리 지움: {pct(res['press_erased'])} (줄어든 크기 중앙 {f(res['press_drop_db_median'])}dB, 12dB 이상이면 지운 것)",
        f"  말 없을 때(통째로 지움) {pct(res['press_erased_silent'])} / {res['heard_silent']}타, "
        f"말하는 중(누름·뗌 80ms씩) {pct(res['press_erased_speaking'])} / {res['heard_speaking']}타",
        f"뗀 소리 지움: {pct(res['release_erased'])} ({res['release_heard']}타가 소리로 잡힘)",
        f"오디오 끊김: {res['xruns']}번",
    ]
    if res["worst"]:
        lines.append("가장 덜 지워진 키: " + ", ".join(f"{w['key']}@{w['t']:.2f}s {w['drop_db']:.0f}dB" for w in res["worst"][:3]))
    if res["keys_heard"] < 20:
        lines.append("판정: 키 소리가 20타 넘게 잡히지 않았습니다. 마이크 입력 장치와 거리를 확인하고 다시 쳐 보세요.")
    elif res["pass"]:
        lines.append("판정: 통과. 실제 장치에서도 키 소리가 나가기 전에 지워졌습니다.")
    else:
        lines.append("판정: 실패. 위 숫자 중 지움 비율이나 끊김을 확인하세요(시차가 +30ms보다 크면 --delay를 늘려 보세요).")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    a = ap.parse_args()
    res = analyze(a.dir)
    (a.dir / "check.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(report(res))


if __name__ == "__main__":
    main()
