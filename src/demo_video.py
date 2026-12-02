"""시연 영상: 화상회의 녹음을 듣는 공격자 화면. 공격 모델이 소리만 듣고 키를 맞혀 가다가, KeyGuard를 켜면 무너진다.

장면
  1. 말없이 비밀번호 입력, KeyGuard 꺼짐   → 공격자가 비밀번호를 거의 다 복원
  2. 같은 입력, KeyGuard 켜짐(말 없을 때: 통째로) → 복원 실패
  3. 말하면서 입력, KeyGuard 꺼짐          → 말소리가 일부 가려도 공격은 남음
  4. 같은 입력, KeyGuard 켜짐(말하는 중: 구멍 안만 키 소리 제거) → 복원 실패, 말소리는 이어짐

- 키 소리는 실제 녹음(M5 Pro 900타)에서 키마다 4개씩 학습에서 뺀 것만 쓴다.
- 화면의 글자·확신도는 모두 공격 모델이 그 소리를 듣고 실제로 낸 값이다. 3·4장면 공격자는 말소리를 섞은 소리와
  KeyGuard 처리된 소리로 함께 학습했다(방어를 아는 공격자).
- 3·4장면 KeyGuard는 말하는 중 모드: 누름·뗌 구멍 안만 신경망 잡음 제거로 바꿔 키 소리를 걷고 말은 남긴다.
- 말소리는 LibriSpeech(CC BY 4.0).

    .venv/bin/python -I src/demo_video.py data/processed/m5pro.npz results/demo.mp4
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard as G  # noqa: E402
from segment import BEFORE, KEYS, SR, cut  # noqa: E402
from train import features, fit  # noqa: E402
from tradeoff_speech import active_rms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
W, H, FPS = 1280, 720, 30
BG, PANEL, LINE = (10, 12, 17), (18, 21, 29), (36, 41, 54)
TEXT, TEXT2, TEXT3 = (234, 236, 242), (128, 136, 152), (76, 83, 98)
BLUE, RED = (77, 158, 255), (255, 84, 84)
KR = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
MONO = "/System/Library/Fonts/Menlo.ttc"


def font(size, weight="Regular", mono=False):
    if mono:
        return ImageFont.truetype(MONO, size, index=1 if weight == "Bold" else 0)
    idx = {"Regular": 0, "Medium": 2, "SemiBold": 4, "Bold": 6, "Light": 8}[weight]
    return ImageFont.truetype(KR, size, index=idx)


F = {k: font(*v) for k, v in {
    "h": (22, "SemiBold"), "s": (15, "Medium"), "xs": (13, "Medium"), "cap": (24, "SemiBold"),
    "big": (64, "Bold"), "huge": (110, "Bold"), "card": (30, "Medium"), "lab": (14, "SemiBold")}.items()}
FM = {k: font(v, w, mono=True) for k, (v, w) in {"key": (19, "Bold"), "typed": (40, "Bold"), "box": (22, "Bold"),
                                                  "bar": (16, "Bold"), "num": (54, "Bold")}.items()}
FILL = "dfhole"
ROWS = ["1234567890", "qwertyuiop", "asdfghjkl", "zxcvbnm"]


# ───────────────────────── 소리 만들기 ─────────────────────────

def synth(X, up, idx, rng, gap=(0.30, 0.42), lead=0.9, tail=0.9):
    t = int(lead * SR)
    press, rel = [], []
    for _ in idx:
        press.append(t)
        t += int(rng.uniform(*gap) * SR)
    n = press[-1] + X.shape[1] + int(tail * SR)
    y = np.zeros(n, np.float32)
    for p, i in zip(press, idx):
        y[p - BEFORE:p - BEFORE + X.shape[1]] += X[i]
        rel.append(p - BEFORE + int(up[i]))
    return y, np.array(press), np.array(rel)


def room_noise(X, n, rng):
    """녹음의 실제 방 소리: 키 창마다 누르기 전 65ms를 무작위로 이어 붙인다(5ms씩 겹침)."""
    seg = X[:, : BEFORE - int(0.01 * SR)]
    L, F = seg.shape[1], int(0.005 * SR)
    out = np.zeros(n + L, np.float32)
    ramp = np.linspace(0, 1, F, dtype=np.float32)
    pos = 0
    while pos < n:
        c = seg[rng.integers(len(seg))].copy()
        c[:F] *= ramp
        c[-F:] *= ramp[::-1]
        out[pos:pos + L] += c
        pos += L - F
    return out[:n]


def guard_offline(y, press, rel, mode, talk_fill="dfhole"):
    """KeyGuard 처리기(guard.Guard)를 블록 단위로 그대로 돌린다. 키 시각 보정은 끈다(영상의 키 시각은 녹음 기록 그대로)."""
    g = G.Guard(G.Config(mode=mode, sr=SR, calibrate=False, talk_fill=talk_fill), None)
    ev = sorted([(p, "down") for p in press] + [(r - int(0.01 * SR), "up") for r in rel])
    out, k = [], 0
    for s in range(0, len(y), 256):
        while k < len(ev) and ev[k][0] < s + 256:
            (g.key_down if ev[k][1] == "down" else g.key_up)(ev[k][0])
            k += 1
        out.append(g.feed(y[s:s + 256]))
    out.append(g.feed(np.zeros(g.D, np.float32)))
    if mode == "mute":
        spans = [(press[0] - g.down_pre, rel[-1] - int(0.01 * SR) + g.hang)]
    else:  # 말하는 중 구멍: 누름 [−30, +80]ms, 뗌 [−15, +65]ms
        spans = [(p - g.down_pre, p + g.hole) for p in press] + [(r - int(0.01 * SR) - g.up_pre, r - int(0.01 * SR) - g.up_pre + g.hole) for r in rel]
    return np.concatenate(out)[g.D:g.D + len(y)], spans


def talk_defense(mix, press, rel, fill):
    """말하는 중 모드: KeyGuard 처리기를 '말하는 중'으로 고정해 돌린다(fill: dfhole | noise)."""
    return guard_offline(mix, press, rel, "holes", talk_fill=fill)


def speech_pool(files, n):
    out = []
    for f in files:
        s, _ = librosa.load(f, sr=SR)
        if len(s) > 4 * SR:
            out.append(s / active_rms(s))
        if len(out) == n:
            break
    return out


def key_peak(X):
    return float(np.median([librosa.feature.rms(y=x[BEFORE:BEFORE + 1600], frame_length=640, hop_length=160)[0].max() for x in X]))


def predict(model, y, press):
    import torch
    W_ = cut(y, np.array(press))
    with torch.no_grad():
        model.eval()
        dev = next(model.parameters()).device
        p = torch.softmax(model(features(W_).to(dev)), 1).cpu().numpy()
    out = []
    for row in p:
        o = np.argsort(-row)[:3]
        out.append([(KEYS[i], float(row[i])) for i in o])
    return out


# ───────────────────────── 그리기 ─────────────────────────

def spec_image(y, height=250):
    """소리 지도(로그 멜): 한 색(파랑) 계열. 가로 200칸/초."""
    M = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=SR // 200, n_mels=128, fmax=12000)
    L = librosa.power_to_db(M, ref=1.0)
    lo, hi = -84, -16
    v = np.clip((L - lo) / (hi - lo), 0, 1)[::-1]
    v = v ** 1.7
    r = (10 + v * 70 + (v ** 3) * 175).clip(0, 255)
    g = (12 + v * 150 + (v ** 3) * 93).clip(0, 255)
    b = (17 + v * 238).clip(0, 255)
    img = np.stack([r, g, b], -1).astype(np.uint8)
    return Image.fromarray(img).resize((img.shape[1], height), Image.BILINEAR)


def spring(t, dur=0.55):
    """0→1 튕기며 자리 잡는 움직임."""
    if t <= 0:
        return 0.0
    if t >= dur * 2:
        return 1.0
    w, z = 2 * np.pi / dur * 0.9, 0.38
    return float(1 - np.exp(-z * w * t) * np.cos(w * np.sqrt(1 - z * z) * t))


def text_w(d, s, f):
    b = d.textbbox((0, 0), s, font=f)
    return b[2] - b[0]


def draw_toggle(d, x, y, on_amt, label=True):
    w, h = 76, 34
    col = tuple(int(TEXT3[i] + (BLUE[i] - TEXT3[i]) * min(max(on_amt, 0), 1)) for i in range(3))
    d.rounded_rectangle([x, y, x + w, y + h], radius=h // 2, fill=col)
    kx = x + 4 + (w - h) * on_amt
    d.ellipse([kx, y + 4, kx + h - 8, y + h - 4], fill=(255, 255, 255))
    if label:
        d.text((x - 12, y + h / 2), "KeyGuard", font=F["h"], fill=TEXT, anchor="rm")
        d.text((x + w + 12, y + h / 2), "켜짐" if on_amt > 0.5 else "꺼짐", font=F["s"], fill=BLUE if on_amt > 0.5 else TEXT2, anchor="lm")


def draw_keyboard(d, x0, y0, pressed, guessed):
    """pressed/guessed: {키: 세기 0~1}."""
    kw, kh, gap = 54, 42, 6
    for r, row in enumerate(ROWS):
        off = [0, 24, 37, 60][r]
        for c, ch in enumerate(row):
            x, y = x0 + off + c * (kw + gap), y0 + r * (kh + gap)
            p, g = pressed.get(ch, 0), guessed.get(ch, 0)
            fill = tuple(int(PANEL[i] + (235 - PANEL[i]) * p) for i in range(3))
            d.rounded_rectangle([x, y, x + kw, y + kh], radius=8, fill=fill, outline=LINE, width=1)
            if g > 0:
                d.rounded_rectangle([x - 3, y - 3, x + kw + 3, y + kh + 3], radius=10, outline=tuple(int(RED[i] * g + PANEL[i] * (1 - g)) for i in range(3)), width=3)
            d.text((x + kw / 2, y + kh / 2), ch, font=FM["key"], fill=(20, 22, 28) if p > 0.5 else TEXT2, anchor="mm")
    y = y0 + 4 * (kh + gap)
    d.rounded_rectangle([x0 + 140, y, x0 + 140 + 330, y + 30], radius=8, fill=PANEL, outline=LINE)


class Scene:
    def __init__(self, title, caption, audio, press, rel, typed, preds, guard_on, speaking, spans, hold=2.2):
        self.title, self.caption, self.audio = title, caption, audio
        self.press, self.rel, self.typed, self.preds = press / SR, rel / SR, typed, preds
        self.guard_on, self.speaking, self.spans = guard_on, speaking, [(a / SR, b / SR) for a, b in spans]
        self.dur = len(audio) / SR
        self.hold = hold
        self.spec = spec_image(audio)


def render_scene(sc, out_dir, no, prev_on, view=2.6):
    n_frames = int(np.ceil((sc.dur + sc.hold) * FPS))
    sx0, sy0, sw, sh = 40, 96, 800, 250
    cols_per_s = 200
    REVEAL = 0.32   # 키를 누르고 이만큼 지나야 공격자가 그 키 창(300ms)을 다 듣는다
    for f in range(n_frames):
        t = min(f / FPS, sc.dur)
        tt = f / FPS
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im, "RGBA")
        # 머리줄
        d.ellipse([40, 30, 52, 42], fill=RED if (int(tt * 2) % 2 == 0) else (120, 40, 40))
        d.text((62, 36), "녹음 중", font=F["s"], fill=TEXT2, anchor="lm")
        d.text((140, 36), sc.title, font=F["h"], fill=TEXT, anchor="lm")
        on_amt = sc.guard_on if prev_on == sc.guard_on else (spring(tt - 0.25) if sc.guard_on else 1 - spring(tt - 0.25))
        draw_toggle(d, 1110, 19, on_amt)
        if sc.speaking:
            d.rounded_rectangle([880, 22, 990, 50], radius=14, fill=(40, 46, 60))
            d.text((935, 36), "말하는 중", font=F["xs"], fill=TEXT, anchor="mm")
        # 소리 지도(오른쪽 끝이 '지금')
        d.rounded_rectangle([sx0 - 2, sy0 - 2, sx0 + sw + 2, sy0 + sh + 2], radius=10, fill=PANEL)
        c1 = int(t * cols_per_s)
        c0 = c1 - int(view * cols_per_s)
        crop = sc.spec.crop((max(c0, 0), 0, max(c1, 1), sc.spec.height))
        px = int(sw * (max(c0, 0) - c0) / (c1 - c0)) if c1 > c0 else 0
        if crop.width > 1:
            crop = crop.resize((sw - px, sh), Image.BILINEAR)
            im.paste(crop, (sx0 + px, sy0))
        d.text((sx0, sy0 - 22), "상대에게 들리는 소리 (오른쪽 끝이 지금)", font=F["xs"], fill=TEXT2)
        tx = lambda s: sx0 + sw * (s - (t - view)) / view  # noqa: E731
        for a, b in sc.spans:      # KeyGuard가 바꾼 구간
            if b > t - view and a < t:
                xa, xb = max(tx(a), sx0), min(tx(min(b, t)), sx0 + sw)
                if xb > xa:
                    d.rectangle([xa, sy0, xb, sy0 + sh], fill=BLUE + (46,))
                    d.line([xa, sy0, xb, sy0], fill=BLUE, width=3)
        # 공격자 상자
        shown = [i for i, p in enumerate(sc.press) if t >= p + REVEAL]
        for i, p in enumerate(sc.press):
            if p - 0.075 > t or p + 0.3 < t - view:
                continue
            xa, xb = tx(p - 0.075), tx(min(p + 0.3, t))
            if i in shown:
                ch, pr = sc.preds[i][0]
                ok = ch == sc.typed[i]
                col = RED if ok else TEXT2
                d.rectangle([max(xa, sx0), sy0 + 40, min(xb, sx0 + sw), sy0 + sh - 10], outline=col + (220,), width=2)
                lab = f"{ch} {pr * 100:.0f}%"
                lx = max(min(xa + 4, sx0 + sw - 70), sx0 + 4)
                d.rounded_rectangle([lx - 4, sy0 + 14, lx + text_w(d, lab, FM["bar"]) + 6, sy0 + 38], radius=5, fill=col + (235,))
                d.text((lx + 1, sy0 + 26), lab, font=FM["bar"], fill=(15, 16, 20), anchor="lm")
            elif p <= t:
                d.rectangle([max(xa, sx0), sy0 + 40, min(xb, sx0 + sw), sy0 + sh - 10], outline=TEXT2 + (120,), width=1)
        d.line([sx0 + sw, sy0, sx0 + sw, sy0 + sh], fill=TEXT, width=2)
        # 오른쪽: 공격자 화면
        rx, ry = 872, sy0 - 22
        d.text((rx, ry), "실제로 친 것", font=F["xs"], fill=TEXT2)
        typed_now = "".join(c for c, p in zip(sc.typed, sc.press) if p <= t)
        d.text((rx, ry + 16), typed_now + ("▏" if int(tt * 3) % 2 == 0 and t < sc.dur else ""), font=FM["typed"], fill=TEXT)
        d.text((rx, ry + 72), "공격자가 소리로 복원한 것", font=F["xs"], fill=TEXT2)
        xx = rx
        for i in shown:
            ch = sc.preds[i][0][0]
            ok = ch == sc.typed[i]
            d.text((xx, ry + 88), ch, font=FM["typed"], fill=RED if ok else TEXT3)
            xx += text_w(d, "m", FM["typed"]) + 1
        if shown:
            acc = np.mean([sc.preds[i][0][0] == sc.typed[i] for i in shown])
            num = f"{acc * 100:.0f}%"
            d.text((rx, ry + 146), num, font=FM["num"], fill=RED if acc > 0.3 else TEXT2)
            d.text((rx + text_w(d, num, FM["num"]) + 12, ry + 186), "맞힘", font=F["s"], fill=TEXT2)
            last = shown[-1]
            d.text((rx, ry + 218), f"마지막 키 후보 · 정답 {sc.typed[last]}", font=F["xs"], fill=TEXT2)
            for j, (ch, pr) in enumerate(sc.preds[last]):
                yb = ry + 238 + j * 20
                d.text((rx, yb), ch, font=FM["bar"], fill=TEXT)
                d.rectangle([rx + 22, yb + 3, rx + 22 + 260 * pr, yb + 15], fill=(RED if ch == sc.typed[last] else TEXT3) + (255,))
                d.text((rx + 30 + 260 * pr, yb), f"{pr * 100:.0f}%", font=FM["bar"], fill=TEXT2)
        # 키보드
        pressed = {}
        for c, p, r in zip(sc.typed, sc.press, sc.rel):
            if p <= t <= r + 0.12:
                pressed[c] = max(pressed.get(c, 0), 1.0 if t <= r else 1 - (t - r) / 0.12)
        guessed = {}
        for i in shown:
            age = t - (sc.press[i] + REVEAL)
            if age < 0.6:
                ch = sc.preds[i][0][0]
                guessed[ch] = max(guessed.get(ch, 0), 1 - age / 0.6)
        draw_keyboard(d, 340, 384, pressed, guessed)
        d.rounded_rectangle([40, 400, 54, 414], radius=3, fill=(235, 235, 235))
        d.text((62, 407), "실제로 누른 키", font=F["xs"], fill=TEXT2, anchor="lm")
        d.rounded_rectangle([40, 424, 54, 438], radius=3, outline=RED, width=2)
        d.text((62, 431), "공격자가 짐작한 키", font=F["xs"], fill=RED, anchor="lm")
        if sc.spans:
            d.rectangle([40, 448, 54, 462], fill=BLUE + (90,), outline=BLUE)
            d.text((62, 455), "KeyGuard가 바꾼 구간", font=F["xs"], fill=BLUE, anchor="lm")
        # 자막
        d.rectangle([0, H - 64, W, H], fill=(6, 7, 10))
        d.text((W / 2, H - 32), sc.caption, font=F["cap"], fill=TEXT, anchor="mm")
        im.save(out_dir / f"f{no + f:05d}.png")
    return n_frames


def card(out_dir, no, draw_fn, seconds):
    n = int(seconds * FPS)
    for f in range(n):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im, "RGBA")
        draw_fn(d, f / FPS, im)
        im.save(out_dir / f"f{no + f:05d}.png")
    return n


def intro(d, t, im):
    a = min(t / 0.6, 1)
    xs = np.linspace(140, 1140, 400)
    ys = 470 + 38 * np.sin(xs / 37 + t * 5) * np.exp(-((xs - 640) / 330) ** 2) * a
    for k in range(len(xs) - 1):
        spike = 1.0 if int((xs[k] - 140) / 100) % 3 == 1 and abs(np.sin(t * 9 + k)) > 0.97 else 0
        d.line([xs[k], ys[k] - spike * 30, xs[k + 1], ys[k + 1]], fill=BLUE + (int(255 * a),), width=3)
    d.text((140, 250), "KeyGuard", font=F["huge"], fill=TEXT + (int(255 * a),))
    d.text((146, 380), "화상회의로 새는 키보드 소리, 소리만으로 무엇을 쳤는지 알 수 있다", font=F["card"], fill=TEXT2 + (int(255 * a),))


def ending(blocks, foot):
    """blocks: [(숫자, 꼬리표, 색)]. 하나씩 튕겨 들어오고 숫자가 올라간다."""
    def fn(d, t, im):
        d.text((100, 120), "직접 녹음한 맥북 900타로 잰 결과", font=F["card"], fill=TEXT2)
        cw = (W - 200) // len(blocks)
        for i, (val, lab, col) in enumerate(blocks):
            k = spring(t - 0.18 * i)
            a = int(255 * min(max((t - 0.18 * i) / 0.3, 0), 1))
            x, y = 100 + i * cw, 250 + (1 - k) * 40
            d.line([x, y - 18, x + cw - 40, y - 18], fill=col + (a,), width=3)
            show = val
            try:
                head, unit = (val[:-1], "%") if val.endswith("%") else (val, "")
                show = f"{float(head) * min(1, max(0, (t - 0.18 * i) / 0.9)):.{len(head.split('.')[1]) if '.' in head else 0}f}{unit}"
            except ValueError:
                pass
            d.text((x, y), show, font=F["big"], fill=col + (a,))
            for j, ln in enumerate(lab.split("\n")):
                d.text((x, y + 92 + j * 28), ln, font=F["s"], fill=TEXT2 + (a,))
        d.text((100, 560), foot, font=F["s"], fill=TEXT2)
    return fn


def ending_lines():
    R = ROOT / "results"
    try:
        cv = json.loads((R / "m5pro_cv.json").read_text())["top1"]
        e = json.loads((R / "e2e_m5pro_g2.json").read_text())
    except FileNotFoundError:
        return None
    p = lambda v: f"{v * 100:.1f}%"  # noqa: E731
    blocks = [(p(cv), "공격\n같은 기종 맥북이면", RED),
              (p(e["attack_silent"]["adaptive_guarded"]), "KeyGuard\n말 없을 때", BLUE),
              (p(e["attack_speech"]["adaptive_guarded"]), "KeyGuard\n말하면서 칠 때", BLUE)]
    fc = R / "fill_compare.json"
    if fc.exists():
        s = json.loads(fc.read_text()).get("speech", {})
        best = FILL if FILL in s else None
        if best and "noise" in s:
            blocks.append((f"{s[best]['estoi']:.2f}", f"말 알아듣기(ESTOI)\n잡음 채움이면 {s['noise']['estoi']:.2f}", TEXT))
    return blocks, "방어를 알고 다시 학습한 공격자 기준 · 찍기 2.8% · github.com/jae-2025-9/keyguard"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--word", default="korea2026")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--key-gain", type=float, default=4.0, help="말하는 장면: 키 봉우리 / 말소리 평균")
    ap.add_argument("--talk-fill", default="dfhole", help="말하는 중 구멍 채우기: dfhole(구멍 안만 키 소리 걷어 냄) | noise")
    ap.add_argument("--preview", type=int, default=0, help="N이면 N장마다 한 장만 그려 배치 확인(소리 없음)")
    a = ap.parse_args()
    global FILL
    FILL = a.talk_fill
    rng = np.random.default_rng(7)
    d = np.load(a.data)
    X, y, up = d["X"], d["y"], d["up"]
    up = np.where(up >= 0, up, BEFORE + int(0.1 * SR))

    held = np.zeros(len(y), bool)
    for k in range(len(KEYS)):
        held[rng.choice(np.where(y == k)[0], 4, replace=False)] = True
    files = sorted(a.speech.rglob("*.flac"))
    rng.shuffle(files)
    pool = speech_pool(files[1:], 60)
    Xtr, ytr, uptr = X[~held], y[~held], up[~held]
    kp = key_peak(Xtr)

    pick, used = [], set()
    for ch in a.word:
        cands = [i for i in np.where(held & (y == KEYS.index(ch)))[0] if i not in used]
        pick.append(cands[0])
        used.add(cands[0])
    audio, press, rel = synth(X, up, pick, rng)
    audio = audio + room_noise(X[held], len(audio), rng)     # 키 사이도 실제 방 소리(디지털 무음이 아니게)
    audio = audio / np.abs(audio).max() * 0.6
    guarded, gspans = guard_offline(audio, press, rel, "mute")
    s, _ = librosa.load(files[0], sr=SR)
    s = np.pad(s, (0, max(0, len(audio) - len(s))))[: len(audio)]
    s = s / active_rms(s) * (key_peak(cut(audio, press)) / a.key_gain)
    talk = audio + s
    talk_guarded, tspans = talk_defense(talk, press, rel, a.talk_fill)

    print("공격 모델 학습", flush=True)
    model = fit(features(Xtr), ytr, a.epochs)
    # 말하는 장면 공격자: 말소리 1.2초 가운데에 키를 섞은 창과, 같은 창에 KeyGuard(말하는 중 모드)를 건 창으로 함께 학습
    L, C = X.shape[1], int(0.45 * SR)
    mixw, gw = np.empty_like(Xtr), np.empty_like(Xtr)
    for i in range(len(Xtr)):
        sp = pool[rng.integers(len(pool))]
        o = rng.integers(0, len(sp) - int(1.2 * SR))
        clip = (sp[o:o + int(1.2 * SR)] * (kp / a.key_gain)).astype(np.float32)
        clip[C:C + L] += Xtr[i]
        mixw[i] = clip[C:C + L]
        gw[i] = talk_defense(clip, [C + BEFORE], [C + int(uptr[i])], a.talk_fill)[0][C:C + L]
        if i % 100 == 0:
            print(f"  학습 창 {i}/{len(Xtr)}", end="\r", flush=True)
    model_talk = fit(features(np.concatenate([mixw, gw])), np.concatenate([ytr, ytr]), a.epochs)

    scenes = [
        Scene("장면 1 · 말없이 비밀번호 입력", "상대는 통화를 녹음만 했다. 공격 모델이 키 소리만 듣고 비밀번호를 복원한다",
              audio, press, rel, a.word, predict(model, audio, press), False, False, []),
        Scene("장면 2 · 같은 입력", "KeyGuard: 운영체제가 아는 키 시각으로, 치는 동안을 배경 소리로 바꾼다",
              guarded, press, rel, a.word, predict(model, guarded, press), True, False, gspans),
        Scene("장면 3 · 말하면서 입력", "말소리가 키 소리를 일부 가려도 공격은 남는다 (방어를 아는 공격자)",
              talk, press, rel, a.word, predict(model_talk, talk, press), False, True, []),
        Scene("장면 4 · 같은 입력", "KeyGuard: 키 소리 구간에서 키 소리만 걷어 낸다. 말은 그대로 이어진다",
              talk_guarded, press, rel, a.word, predict(model_talk, talk_guarded, press), True, True, tspans),
    ]
    for sc in scenes:
        print(sc.title, "".join(p[0][0] for p in sc.preds), flush=True)

    frames = ROOT / "data/demo_frames"
    if frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True)
    tracks, no = [], 0
    no += card(frames, no, intro, 3.0)
    tracks.append(np.zeros(3 * SR, np.float32))
    prev = False
    for sc in scenes:
        n = render_scene(sc, frames, no, prev)
        no += n
        prev = sc.guard_on
        seg = np.zeros(n * SR // FPS, np.float32)
        seg[: len(sc.audio)] = sc.audio[: len(seg)]
        tracks.append(seg)
    lines = ending_lines()
    if lines:
        no += card(frames, no, ending(*lines), 6.0)
        tracks.append(np.zeros(6 * SR, np.float32))
    if a.preview:
        keep = sorted(frames.glob("f*.png"))[::a.preview]
        sheet = Image.new("RGB", (W // 2 * 3, H // 2 * ((len(keep) + 2) // 3)), (60, 60, 60))
        for k, f in enumerate(keep):
            sheet.paste(Image.open(f).resize((W // 2, H // 2)), ((k % 3) * W // 2, (k // 3) * H // 2))
        sheet.save(a.out.with_suffix(".png"))
        print(a.out.with_suffix(".png"))
        return
    wav = ROOT / "data/demo_audio.wav"
    audio_all = np.concatenate(tracks)
    sf.write(wav, audio_all / max(np.abs(audio_all).max(), 1e-6) * 0.8, SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "f%05d.png"),
                    "-i", str(wav), "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(a.out)], check=True)
    print(a.out)


if __name__ == "__main__":
    main()
