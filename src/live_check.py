"""실시간 시험 판정: `guard.py live --save 폴더`로 남긴 기록을 읽어, 실제 장치에서 키 소리가 제때 지워졌는지 잰다.

    .venv/bin/python -I src/live_check.py results/live1

보는 것
1. 키 이벤트와 실제 소리 시작의 시차(음수 = 이벤트가 먼저). 앞뒤로 다른 키가 없는 누름만으로 마이크 원본에서 잰다.
   실시간 경로의 시각 변환(stream.time → 샘플 위치)이 장치 지연만큼 어긋나면 여기서 드러난다.
2. 모든 키에서 '이벤트 + 그 지연' 자리의 누른 소리 60ms, 뗀 소리 50ms(10ms 앞부터)가 내보낸 소리에서 얼마나 줄었나(dB).
   12dB 넘게 줄면 지운 것으로 센다. 마이크 원본에서 그 구간이 배경보다 12dB 이상 클 때만 센다.
3. 오디오 끊김(xrun) 횟수. 켠 직후 1초 안(두 장치가 맞물려 돌기 시작할 때)과 쓰는 중을 나눠 센다. 판정은 지움으로만 한다.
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
from segment_logged import HOP, envelope, onset_fine  # noqa: E402

ERASED_DB = 12.0   # 이만큼 넘게 줄면 지운 것
AUDIBLE = 4.0      # 원본에서 배경의 이 배(12dB) 이상이어야 키 소리로 센다
STARTUP_S = 1.0    # 켠 뒤 이 시간 안의 끊김은 '켤 때' 끊김으로 따로 센다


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

    td = np.array([float(r["t_down"]) for r in rows])
    tu = np.array([float(r["t_up"]) if r.get("t_up") else np.nan for r in rows])
    # 1) 앞뒤로 다른 키가 없는 누름으로 이 장치의 지연(실제 소리 시작 − 키 이벤트)을 원본에서 잰다
    lags = []
    for i, t in enumerate(td):
        od, ou = np.delete(td, i), np.delete(tu, i)
        if np.any((od > t - 0.15) & (od < t + 0.2)) or np.any(np.abs(ou - t) < 0.12):
            continue
        on = onset_fine(env, t + 0.05, env_bg, look=0.1)
        if seg_rms(raw, on, on + ms(30)) >= AUDIBLE * bg:
            lags.append(on / SR - t)
    dev = float(np.median(lags)) if len(lags) >= 5 else 0.0
    lag = -np.array(lags) * 1000  # 이벤트 − 소리 시작(음수 = 이벤트가 먼저)

    # 2) 모든 키: '이벤트 + 장치 지연' 자리의 고정 구간을 원본과 내보낸 소리에서 비교한다
    #    (말소리 봉우리를 키 소리로 잘못 잡지 않게 봉우리 찾기를 쓰지 않는다)
    press, release, quiet = [], [], 0
    for r, t, u in zip(rows, td, tu):
        a = int((t + dev) * SR)
        if seg_rms(raw, a, a + ms(60)) < AUDIBLE * bg:
            quiet += 1
            continue
        red = 20 * np.log10(seg_rms(raw, a, a + ms(60)) / max(seg_rms(out, a, a + ms(60)), 1e-9))
        press.append({"key": r["key"], "t": float(t), "drop_db": float(red), "speaking": r.get("speaking", "")})
        if not np.isnan(u):
            a = int((u + dev) * SR) - ms(10)
            if seg_rms(raw, a, a + ms(50)) >= AUDIBLE * bg:
                red = 20 * np.log10(seg_rms(raw, a, a + ms(50)) / max(seg_rms(out, a, a + ms(50)), 1e-9))
                release.append({"key": r["key"], "t": float(u), "drop_db": float(red), "speaking": r.get("speaking", "")})

    erased = lambda xs: float(np.mean([x["drop_db"] >= ERASED_DB for x in xs])) if xs else None  # noqa: E731
    res = {
        "keys_logged": len(rows), "keys_heard": len(press), "keys_too_quiet": quiet, "lag_keys": len(lags),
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
        "offset_ms": meta.get("offset_ms"), "cal_n": meta.get("cal_n"), "xrun_at": meta.get("xrun_at"),
        "talk_fill": meta.get("talk_fill", "noise"), "decoys": meta.get("decoys"),
        "df_miss_ms": meta.get("df_miss", 0) / meta.get("sr", SR) * 1000 if meta else 0.0,
        "release_erased_silent": erased([x for x in release if x["speaking"] == "0"]),
        "speaking_press_drop_db": float(np.median([p["drop_db"] for p in press if p["speaking"] == "1"]))
        if any(p["speaking"] == "1" for p in press) else None,
        "speaking_release_drop_db": float(np.median([x["drop_db"] for x in release if x["speaking"] == "1"]))
        if any(x["speaking"] == "1" for x in release) else None,
    }
    if res["xrun_at"] is None and res["xruns"]:  # 끊김 시각을 남기기 전 기록: 켤 때 붙는 표시까지 섞여 있을 수 있다
        res["xruns_startup"] = res["xruns_running"] = None
    else:
        at = res["xrun_at"] or []
        res["xruns_startup"] = sum(t < STARTUP_S for t in at)   # 두 장치가 맞물려 돌기 시작할 때(타이핑 전)
        res["xruns_running"] = (res["xruns"] or 0) - res["xruns_startup"]
    if res["talk_fill"] == "dfhole":
        # 말하는 중에는 말을 남기고 키 소리만 걷어 내므로 '12dB 넘게 줄었나'로 볼 수 없다.
        # 지움은 말 없을 때 키로 판정하고, 말하는 중은 신경망 조각이 제때 나왔는지(늦은 양 50ms 이하)로 본다
        ok = (res["press_erased_silent"] or 0) >= 0.95 and (res["release_erased_silent"] or 1) >= 0.9 \
            and res["df_miss_ms"] <= 50 and len(press) >= 20
    else:
        ok = res["press_erased"] is not None and res["press_erased"] >= 0.95 and (res["release_erased"] or 1) >= 0.9 \
            and len(press) >= 20
    res["pass"] = bool(ok)  # 지움 판정. 끊김은 따로 보고한다
    return res


def report(res):
    f = lambda v, nd=1: "—" if v is None else f"{v:.{nd}f}"  # noqa: E731
    pct = lambda v: "—" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    lines = [
        f"장치: {res['devices']}  모드 {res['mode']}  길이 {f(res['seconds'], 0)}초",
        f"키 기록 {res['keys_logged']}타 중 소리로 잡힌 키 {res['keys_heard']}타 (작아서 안 잡힘 {res['keys_too_quiet']}타), "
        f"말하면서 친 키 {res['keys_while_speaking']}타",
        f"키 이벤트 − 소리 시작: 중앙 {f(res['lag_ms_median'])}ms (10~90% {f(res['lag_ms_p10'])} ~ {f(res['lag_ms_p90'])}ms, "
        f"음수 = 이벤트가 먼저, 겹치지 않은 키 {res['lag_keys']}타)",
        f"누른 소리 지움: {pct(res['press_erased'])} (줄어든 크기 중앙 {f(res['press_drop_db_median'])}dB, 12dB 넘게 줄면 지운 것)",
        f"  말 없을 때(통째로 지움) {pct(res['press_erased_silent'])} / {res['heard_silent']}타, "
        + (f"말하는 중(키 소리만 걷어 냄) 줄어든 크기 중앙 {f(res['speaking_press_drop_db'])}dB / {res['heard_speaking']}타"
         if res.get("talk_fill") == "dfhole" else
         f"말하는 중(누름·뗌 80ms씩) {pct(res['press_erased_speaking'])} / {res['heard_speaking']}타"),
        f"뗀 소리 지움: {pct(res['release_erased'])} ({res['release_heard']}타가 소리로 잡힘)"
        + (f", 말 없을 때 {pct(res['release_erased_silent'])}" if res.get("talk_fill") == "dfhole" else ""),
        *([f"말하는 중 신경망 조각이 늦어 잡음으로 채운 양: {res['df_miss_ms']:.0f}ms · 섞은 가짜 키 {res['decoys']}타"]
          if res.get("talk_fill") == "dfhole" else []),
        (f"오디오 끊김: {res['xruns']}번(시각 기록 없음, 켤 때 붙는 표시가 섞였을 수 있음)" if res["xruns_running"] is None else
         f"오디오 끊김: 켤 때(1초 안) {res['xruns_startup']}번, 쓰는 중 {res['xruns_running']}번")
        + (f" ({res['xrun_at']}초)" if res.get("xrun_at") else ""),
        f"키 시각 자동 보정: {f(res['offset_ms'])}ms (보정에 쓴 키 {res['cal_n']}타)",
    ]
    if res["worst"]:
        lines.append("가장 덜 지워진 키: " + ", ".join(f"{w['key']}@{w['t']:.2f}s {w['drop_db']:.0f}dB" for w in res["worst"][:3]))
    if res["keys_heard"] < 20:
        lines.append("판정: 키 소리가 20타 넘게 잡히지 않았습니다. 마이크 입력 장치와 거리를 확인하고 다시 쳐 보세요.")
    elif res["pass"]:
        lines.append("판정: 통과. 실제 장치에서도 키 소리가 나가기 전에 지워졌습니다.")
    else:
        lines.append("판정: 실패. 누른 소리 95%·뗀 소리 90% 넘게 지우지 못했습니다(키 시각 보정 값을 확인하세요)"
                     + ("; 또는 말하는 중 신경망 조각이 늦었습니다(다른 무거운 프로그램을 끄고 다시)." if res.get("talk_fill") == "dfhole" else "."))
    if res["xruns_running"]:
        lines.append(f"참고: 쓰는 중 소리가 {res['xruns_running']}번 아주 짧게 끊겼습니다(상대에게 '딱' 소리로 들릴 수 있음).")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path, help="판정 결과 JSON을 이 경로에도 저장(녹음 없이 숫자만)")
    a = ap.parse_args()
    res = analyze(a.dir)
    for f in [a.dir / "check.json"] + ([a.out] if a.out else []):
        f.write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(report(res))


if __name__ == "__main__":
    main()
