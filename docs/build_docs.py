"""결과 JSON에서 숫자를 읽어 발표자료(docs/index.html)와 README.md를 채운다. 숫자를 손으로 옮기지 않는다.

    .venv/bin/python -I docs/build_docs.py            # 채우기만
    .venv/bin/python -I docs/build_docs.py --pdf      # 백업 PDF(docs/KeyGuard_발표.pdf)도 만든다
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
DOCS = ROOT / "docs"


def j(name):
    return json.loads((R / name).read_text())


def pct(v, nd=1):
    s = f"{v * 100:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def rows(name):
    return {r["cond"]: r for r in j(name)["rows"]}


def values():
    m5 = j("m5pro_cv.json")
    lag = j("m5pro_lag.json")
    atk = rows("tradeoff_attack_m5pro.json")
    l40 = rows("tradeoff_attack_m5pro_long40.json")["long:40"]
    vad = j("vad_check_m5pro.json")["methods"]
    e2e = j("e2e_m5pro.json")
    n_sp, n_all = e2e["keys_in_speech"], e2e["keys"]
    mode_ok = (e2e["mode_decision"]["speech_keys_judged_speaking"] * n_sp
               + e2e["mode_decision"]["silent_keys_judged_silent"] * (n_all - n_sp)) / n_all
    decoy = j("decoy.json")["rows"]
    return {
        "AUTHOR": "이제원",
        "REPO": "jae-2025-9/keyguard",
        "M5_CV": pct(m5["top1"]), "M5_TOP5": pct(m5["top5"]),
        "ZOOM_CV": pct(j("zoom_cv.json")["top1"]),
        "PHONE_CV": pct(j("phone_cv.json")["top1"]),
        "P2Z": pct(j("phone_to_zoom.json")["top1"]),
        "Z2P": pct(j("zoom_to_phone.json")["top1"]),
        "Z2M": pct(j("zoom_to_m5pro.json")["top1"]),
        "M2Z": pct(j("m5pro_to_zoom.json")["top1"]),
        "EQ_CV": pct(j("zoom_eq10_cv.json")["top1"]),
        "EQ_BG": pct(j("zoom_eq10_bgonly_cv.json")["top1"]),
        "ZOOM_BG": pct(j("zoom_bgonly_cv.json")["top1"], 0),
        "M5_BG": pct(j("m5pro_bgonly_cv.json")["top1"]),
        "LAG": f"{lag['lag_ms_median']:.1f}", "LAG10": f"{lag['lag_ms_p10']:.1f}", "LAG90": f"{lag['lag_ms_p90']:.1f}",
        "HOLD": f"{lag['hold_ms_median']:.0f}",
        "H40_NAIVE": pct(l40["naive_top1"]), "H40_ADAPT": pct(l40["adaptive_top1"]),
        "DF_NAIVE": pct(atk["deepfilter"]["naive_top1"]), "DF_ADAPT": pct(atk["deepfilter"]["adaptive_top1"]),
        "H80_ADAPT": pct(atk["holes:80"]["adaptive_top1"]), "BURST_ADAPT": pct(atk["burst"]["adaptive_top1"]),
        "VAD_SIL": pct(vad["silero"]["keys_only_correct"], 0), "VAD_SP": pct(vad["silero"]["speech_correct"], 0),
        "WEBRTC_SIL": pct(vad["webrtc"]["keys_only_correct"], 0),
        "E2E_MIX": pct(e2e["attack_all"]["naive_mix"]),
        "E2E_SIL_NAIVE": pct(e2e["attack_silent"]["naive_guarded"]),
        "E2E_SIL_ADAPT": pct(e2e["attack_silent"]["adaptive_guarded"]),
        "E2E_SP_NAIVE": pct(e2e["attack_speech"]["naive_guarded"]),
        "E2E_SP_ADAPT": pct(e2e["attack_speech"]["adaptive_guarded"]),
        "E2E_MODE": pct(mode_ok),
        "E2E_ESTOI_MIX": f"{e2e['estoi_mix']:.2f}", "E2E_ESTOI_G": f"{e2e['estoi_guarded']:.2f}",
        "E2E_N": str(n_all), "E2E_NSP": str(n_sp),
        "DECOY": pct(min(r["real_vs_fake_acc"] for r in decoy), 0),
    }


def fill(text, v):
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: v[m.group(1)], text)
    left = re.findall(r"\{\{\w+\}\}", out)
    if left:
        raise SystemExit(f"못 채운 자리: {left}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    v = values()
    (DOCS / "index.html").write_text(fill((DOCS / "deck.template.html").read_text(), v))
    (ROOT / "README.md").write_text(fill((DOCS / "README.template.md").read_text(), v))
    for f in ["tradeoff.png", "demo.mp4"]:
        if (R / f).exists():
            shutil.copy(R / f, DOCS / f)
    print("채움:", ", ".join(f"{k}={v[k]}" for k in ["M5_CV", "Z2M", "EQ_CV", "E2E_SIL_ADAPT", "E2E_SP_ADAPT", "E2E_MODE"]))
    if a.pdf:
        chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        pdf = DOCS / "KeyGuard_발표.pdf"
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=4000",
                        f"--print-to-pdf={pdf}", (DOCS / "index.html").as_uri()], check=True, capture_output=True)
        print(pdf)


if __name__ == "__main__":
    main()
