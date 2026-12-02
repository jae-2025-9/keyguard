"""결과 JSON에서 숫자를 읽어 발표자료(docs/index.html)와 README.md를 채운다. 숫자를 손으로 옮기지 않는다.

    .venv/bin/python -I docs/build_docs.py            # 채우기만
    .venv/bin/python -I docs/build_docs.py --pdf      # 백업 PDF(docs/KeyGuard_발표.pdf)도 만든다
    .venv/bin/python -I docs/build_docs.py --pptx     # 화면 그대로인 PPT(docs/KeyGuard_발표.pptx, 노트·영상 포함)도 만든다
"""
import argparse
import base64
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
DOCS = ROOT / "docs"


def j(name):
    return json.loads((R / name).read_text())


def pct(v, nd=1):
    return f"{v * 100:.{nd}f}"


def rows(name):
    return {r["cond"]: r for r in j(name)["rows"]}


def values():
    m5 = j("m5pro_cv.json")
    lag = j("m5pro_lag.json")
    atk = rows("tradeoff_attack_m5pro.json")
    l40 = rows("tradeoff_attack_m5pro_long40.json")["long:40"]
    vad = j("vad_check_m5pro.json")["methods"]
    e2e = j("e2e_m5pro_g2.json")
    g4, g8 = j("e2e_m5pro_g4.json"), j("e2e_m5pro_g8.json")
    sil = [x["attack_silent"]["adaptive_guarded"] for x in (e2e, g4, g8)]
    n_sp, n_all = e2e["keys_in_speech"], e2e["keys"]
    mode_ok = (e2e["mode_decision"]["speech_keys_judged_speaking"] * n_sp
               + e2e["mode_decision"]["silent_keys_judged_silent"] * (n_all - n_sp)) / n_all
    decoy = j("decoy_m5pro.json")["rows"]
    sp = rows("tradeoff_speech_m5pro.json")
    rp = j("live_replay.json")["cal"]                      # 1차 녹음을 보정 켜고 다시 처리
    l1, l2 = j("live_test1.json"), j("live_test2.json")   # 실시간 1차(보정 없음), 2차(자동 보정)
    fc = j("fill_compare.json")
    fs, fa = fc["speech"], fc["attack"]
    est = lambda k: f"{fs[k]['estoi']:.2f}"  # noqa: E731
    fc8 = j("fill_compare_g8.json") if (R / "fill_compare_g8.json").exists() else None
    rh = j("rhythm_check.json")["detect_acc"] if (R / "rhythm_check.json").exists() else {}
    st = j("live_stress.json") if (R / "live_stress.json").exists() else None
    fcv = {
        **{f"FC_{n}_ESTOI": est(k) for n, k in [("NONE", "none"), ("NOISE", "noise"), ("PLC", "plc"), ("DF", "dfhole")]},
        **{f"FC_{n}_ESTOI_W": f"{fs[k]['estoi'] * 100:.0f}" for n, k in [("NONE", "none"), ("NOISE", "noise"), ("PLC", "plc"), ("DF", "dfhole")]},
        **{f"FC_{n}_ATK": pct(fa[k]["adaptive"]) for n, k in [("NONE", "none"), ("NOISE", "noise"), ("PLC", "plc"), ("DF", "dfhole")]},
        "FC_NOISE_DNS": f"{fs['noise']['dnsmos']:.2f}", "FC_DF_DNS": f"{fs['dfhole']['dnsmos']:.2f}",
        "FC_NONE_DNS": f"{fs['none']['dnsmos']:.2f}", "FC_PLC_DNS": f"{fs['plc']['dnsmos']:.2f}",
        "FC_NONE_PLC": f"{fs['none']['plcmos']:.2f}", "FC_NOISE_PLC": f"{fs['noise']['plcmos']:.2f}",
        "FC_PLC_PLCM": f"{fs['plc']['plcmos']:.2f}", "FC_DF_PLC": f"{fs['dfhole']['plcmos']:.2f}",
        "FC_DFALL_ESTOI": est("df"), "FC_DFALL_DNS": f"{fs['df']['dnsmos']:.2f}", "FC_DFALL_PLC": f"{fs['df']['plcmos']:.2f}",
        "FC_DFALL_ATK": pct(fa["df"]["adaptive"]), "FC_HPSS_ESTOI": est("dfhpss"),
        "FC_DECOY_ESTOI": est("dfdecoy") if "dfdecoy" in fs else "—",
        "FC8_NONE_ATK": pct(fc8["attack"]["none"]["adaptive"]) if fc8 and "attack" in fc8 else "—",
        "FC8_NOISE_ATK": pct(fc8["attack"]["noise"]["adaptive"]) if fc8 and "attack" in fc8 else "—",
        "FC8_DF_ATK": pct(fc8["attack"]["dfhole"]["adaptive"]) if fc8 and "attack" in fc8 else "—",
        "FC8_NOISE_ESTOI": f"{fc8['speech']['noise']['estoi']:.2f}" if fc8 and "speech" in fc8 else "—",
        "FC8_DF_ESTOI": f"{fc8['speech']['dfhole']['estoi']:.2f}" if fc8 and "speech" in fc8 else "—",
        "FC8_README": (f" 발화 음량을 낮춘 최악 조건(타건 피크 = 발화 RMS의 8배)에서도 방어 없음 {pct(fc8['attack']['none']['adaptive'])}% → "
                       f"선택적 DeepFilterNet {pct(fc8['attack']['dfhole']['adaptive'])}%(잡음 채움 {pct(fc8['attack']['noise']['adaptive'])}%, "
                       f"ESTOI {fc8['speech']['noise']['estoi']:.2f} → {fc8['speech']['dfhole']['estoi']:.2f})를 기록했다.") if fc8 and "attack" in fc8 else "",
        "RH_DECOY": pct(rh["dfdecoy"], 0) if rh and "dfdecoy" in rh else "—",
        "DEC_SP_ADAPT": pct(j("e2e_m5pro_g2_decoys.json")["attack_speech"]["adaptive_guarded"]),
        "DEC_ESTOI": f"{j('e2e_m5pro_g2_decoys.json')['estoi_guarded']:.2f}",
        "STRESS_KEYS": str(st["keys"]) if st else "—", "STRESS_SPK": str(st.get("keys_while_speaking", "—")) if st else "—",
        "STRESS_DECOYS": str(st.get("decoys", "—")) if st else "—", "STRESS_XRUN": str(st["xruns"]) if st else "—",
        "FC8_NOTE": (f" · 최악 음량 조건(타건 8×): 방어 없음 {pct(fc8['attack']['none']['adaptive'])}% → 선택적 제거 {pct(fc8['attack']['dfhole']['adaptive'])}%"
                     f"(잡음 채움 {pct(fc8['attack']['noise']['adaptive'])}%)") if fc8 and "attack" in fc8 else "",
        "RH_NONE": pct(rh["none"], 0) if rh else "—", "RH_NOISE": pct(rh["noise"], 0) if rh else "—",
        "RH_DF": pct(rh["dfhole"], 0) if rh else "—",
        "STRESS_SEC": f"{st['seconds']:.0f}" if st else "—", "STRESS_RATE": f"{st['keys'] / st['seconds']:.1f}" if st else "—", "STRESS_MISS": "0건" if st and st["df_miss"] == 0 else (f"{st['df_miss_ms']:.0f}ms" if st else "—"),
    }
    return {
        **fcv,
        "LIVE_LAG": f"{abs(l1['lag_ms_median']):.0f}", "LIVE2_LAG": f"{abs(l2['lag_ms_median']):.0f}",
        "LIVE1_SEC": f"{l1['seconds']:.0f}", "LIVE1_KEYS": str(l1["keys_logged"]), "LIVE1_SPK": str(l1["keys_while_speaking"]),
        "LIVE2_SEC": f"{l2['seconds']:.0f}", "LIVE2_KEYS": str(l2["keys_logged"]), "LIVE2_SPK": str(l2["keys_while_speaking"]),
        "LIVE_OFF": f"{l2['offset_ms']:.0f}", "LIVE_CALN": str(l2["cal_n"]), "LIVE2_XRUN": str(l2["xruns_running"]),
        "NOCAL_SPK": pct(l1["press_erased_speaking"]), "NOCAL_REL": pct(l1["release_erased"]),
        "CAL_SPK": pct(l2["press_erased_speaking"]), "CAL_REL": pct(l2["release_erased"]), "CAL_PRESS": pct(l2["press_erased"]),
        "REPLAY_OFF": f"{rp['offset_ms']:.0f}", "REPLAY_PRESS": pct(rp["press_erased"]), "REPLAY_REL": pct(rp["release_erased"]),
        "AUTHOR": "이제원 · 이현준 · 김태형",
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
        "LAG_ABS": f"{abs(lag['lag_ms_median']):.1f}", "LAGMAX": f"{lag['lag_ms_max']:.1f}",
        # 8장 타이밍 눈금: 보호 창(-30~+80ms)이 x 180~940을 차지하므로 ms 값을 그 비율대로 놓는다
        **{k: f"{180 + (ms + 30) * 760 / 110:.1f}" for k, ms in [("X_LAG", lag["lag_ms_median"]), ("X_ZERO", 0), ("X_LAGMAX", lag["lag_ms_max"]), ("X_BUF", 100)]},
        "HOLD": f"{lag['hold_ms_median']:.0f}",
        "H40_NAIVE": pct(l40["naive_top1"]), "H40_ADAPT": pct(l40["adaptive_top1"]),
        "DF_NAIVE": pct(atk["deepfilter"]["naive_top1"]), "DF_ADAPT": pct(atk["deepfilter"]["adaptive_top1"]),
        "H80_ADAPT": pct(atk["holes:80"]["adaptive_top1"]), "BURST_ADAPT": pct(atk["burst"]["adaptive_top1"]),
        "H80_NAIVE": pct(atk["holes:80"]["naive_top1"]), "BURST_NAIVE": pct(atk["burst"]["naive_top1"]),
        "SP_ESTOI_NONE": f"{sp['none']['estoi']:.2f}", "SP_ESTOI_H80": f"{sp['holes:80']['estoi']:.2f}",
        "VAD_SIL": pct(vad["silero"]["keys_only_correct"], 0), "VAD_SP": pct(vad["silero"]["speech_correct"], 0),
        "WEBRTC_SIL": pct(vad["webrtc"]["keys_only_correct"], 0),
        "ATK_BASE": pct(atk["none"]["naive_top1"]),
        "E2E_SIL_MIX": pct(e2e["attack_silent"]["adaptive_mix"]),
        "E2E_SP_MIX": pct(e2e["attack_speech"]["adaptive_mix"]),
        "G4_SP_MIX": pct(g4["attack_speech"]["adaptive_mix"]), "G4_SP_ADAPT": pct(g4["attack_speech"]["adaptive_guarded"]),
        "G8_SP_MIX": pct(g8["attack_speech"]["adaptive_mix"]), "G8_SP_ADAPT": pct(g8["attack_speech"]["adaptive_guarded"]),
        "G4_ESTOI_MIX": f"{g4['estoi_mix']:.2f}", "G4_ESTOI_G": f"{g4['estoi_guarded']:.2f}",
        "G8_ESTOI_MIX": f"{g8['estoi_mix']:.2f}", "G8_ESTOI_G": f"{g8['estoi_guarded']:.2f}",
        "SIL_RANGE": f"{min(sil) * 100:.1f}~{max(sil) * 100:.1f}%",
        "E2E_SIL_NAIVE": pct(e2e["attack_silent"]["naive_guarded"]),
        "E2E_SIL_ADAPT": pct(e2e["attack_silent"]["adaptive_guarded"]),
        "E2E_SP_NAIVE": pct(e2e["attack_speech"]["naive_guarded"]),
        "E2E_SP_ADAPT": pct(e2e["attack_speech"]["adaptive_guarded"]),
        "E2E_MODE": pct(mode_ok),
        "E2E_ESTOI_MIX": f"{e2e['estoi_mix']:.2f}", "E2E_ESTOI_G": f"{e2e['estoi_guarded']:.2f}",
        "E2E_N": str(n_all), "E2E_NSP": str(n_sp),
        "DECOY": "~".join(sorted({pct(r["real_vs_fake_acc"], 0) for r in decoy}, key=float)),
        "DECOY_ESTOI": f"{decoy[0]['estoi_without_decoys']:.2f} → {decoy[0]['estoi_with_decoys']:.2f}",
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
    ap.add_argument("--pptx", action="store_true", help="화면 그대로 찍은 PPT(발표자 노트·15장 영상 포함)도 만든다")
    a = ap.parse_args()
    v = values()
    html = fill((DOCS / "deck.template.html").read_text(), v)
    (ROOT / "README.md").write_text(fill((DOCS / "README.template.md").read_text(), v))
    for f in ["tradeoff.png", "tradeoff_slide.png", "demo.mp4"]:
        if (R / f).exists():
            shutil.copy(R / f, DOCS / f)
    if (DOCS / "demo.mp4").exists():  # 재생 전 화면과 PDF용 한 장면
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "8", "-i", str(DOCS / "demo.mp4"), "-frames:v", "1",
                        str(DOCS / "demo_poster.png")], check=True)
    # 그림·영상을 HTML 안에 넣는다: 파일 하나로 오프라인에서 돌아가고, PDF 인쇄 때 그림이 빠지지 않는다
    for name, mime in [("tradeoff_slide.png", "image/png"), ("demo_poster.png", "image/png"), ("demo.mp4", "video/mp4")]:
        f = DOCS / name
        if f.exists():
            uri = f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode()
            html = html.replace(f'src="{name}"', f'src="{uri}"').replace(f'poster="{name}"', f'poster="{uri}"')
    (DOCS / "index.html").write_text(html)
    print("채움:", ", ".join(f"{k}={v[k]}" for k in ["M5_CV", "Z2M", "EQ_CV", "E2E_SIL_ADAPT", "E2E_SP_ADAPT", "E2E_MODE"]))
    n_slides = html.count('<section class="slide"')
    if a.pdf or a.pptx:
        with tempfile.TemporaryDirectory() as tmp:
            shots = shoot(DOCS / "index.html", n_slides, Path(tmp))
            if a.pdf:
                make_pdf(shots, DOCS / "KeyGuard_발표.pdf")
            if a.pptx:
                make_pptx(shots, html, DOCS / "KeyGuard_발표.pptx")


def shoot(html_path, n_slides, tmp):
    """장마다 화면 그대로(움직임 끈 ?static, 1600×900의 2배 해상도) 찍는다. 인쇄 경로는 그림을 빠뜨려서 쓰지 않는다."""
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    shots = []
    for n in range(1, n_slides + 1):
        png = tmp / f"s{n:02d}.png"
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1600,900",
                        "--force-device-scale-factor=2", "--virtual-time-budget=2500", f"--screenshot={png}",
                        html_path.as_uri() + f"?static#{n}"], check=True, capture_output=True)
        shots.append(png)
    return shots


def make_pdf(shots, pdf):
    from PIL import Image
    pages = [Image.open(p).convert("RGB") for p in shots]
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=200, quality=90)
    print(pdf, f"{len(pages)}쪽")


def video_rect(png):
    """정지 화면에서 영상 포스터가 그려진 자리(검정 영상 상자 안, 좌우 검정 띠를 뺀 곳)를 화면 비율로 찾는다."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(png).convert("RGB")).astype(int)
    black = a.sum(2) == 0
    ys, xs = np.where(black)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    cols = black[y0:y1, x0:x1].mean(0) < 0.95  # 포스터가 그려진 열
    px0, px1 = x0 + int(np.argmax(cols)), x1 - int(np.argmax(cols[::-1]))
    h, w = black.shape
    return px0 / w, y0 / h, (px1 - px0) / w, (y1 - y0) / h


def make_pptx(shots, html, out):
    """화면과 똑같은 PPT: 장마다 찍은 화면을 꽉 채우고, 발표자 노트를 노트 칸에, 영상 장에는 실제 동영상을 포스터 자리에 겹친다.
    글자는 그림이라 PPT에서 고칠 수 없다. 고칠 때는 deck.template.html을 고치고 다시 만든다."""
    import html as h
    from pptx import Presentation
    from pptx.util import Emu
    notes = [h.unescape(n) for n in re.findall(r'<section class="slide"[^>]*?data-notes="([^"]*)"', html)]
    sections = re.findall(r'<section class="slide".*?</section>', html, re.S)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 16:9, 13.333×7.5in
    W, H = prs.slide_width, prs.slide_height
    for i, png in enumerate(shots):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        s.shapes.add_picture(str(png), 0, 0, W, H)
        if i < len(sections) and "<video" in sections[i] and (DOCS / "demo.mp4").exists():
            fx, fy, fw, fh = video_rect(png)
            crop = png.with_name(png.stem + "_poster.png")
            from PIL import Image
            im = Image.open(png)
            im.crop((round(fx * im.width), round(fy * im.height), round((fx + fw) * im.width),
                     round((fy + fh) * im.height))).save(crop)
            s.shapes.add_movie(str(DOCS / "demo.mp4"), int(fx * W), int(fy * H), int(fw * W), int(fh * H),
                               poster_frame_image=str(crop), mime_type="video/mp4")
        if i < len(notes):
            s.notes_slide.notes_text_frame.text = notes[i]
    prs.save(out)
    print(out, f"{len(shots)}장")


if __name__ == "__main__":
    main()
