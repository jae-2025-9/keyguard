"""시연 영상: 공격이 소리만 듣고 단어를 맞히는 장면 → KeyGuard를 켜면 무너지는 장면 → 말하면서 칠 때.

실제 녹음(record.py)의 키 소리로 단어를 치는 소리를 만든다. 영상에 쓰는 키 소리는 학습에서 뺀 것만 쓴다(키마다 4개씩 따로 둠).
KeyGuard 처리는 guard.py의 처리기(Guard)를 그대로 쓰고, 키 이벤트는 녹음에 기록된 누름·뗌 시각이다.

    .venv/bin/python -I src/demo_video.py data/processed/m5pro.npz results/demo.mp4 --word korea2026
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard as G  # noqa: E402
from segment import BEFORE, KEYS, SR, cut  # noqa: E402
from train import features, fit  # noqa: E402
from tradeoff_speech import active_rms  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
for name in ["Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "Malgun Gothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break

BG, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, RED, WAVE = "#257de0", "#ec4647", "#9fb8d6"
FPS = 30


def synth(X, up, idx, rng, gap=(0.30, 0.45)):
    """키 소리 창들을 사람이 치는 간격으로 이어 붙인다. 누름·뗌 시각(샘플)을 같이 돌려준다."""
    t = int(0.6 * SR)
    press, rel = [], []
    for _ in idx:
        press.append(t)
        t += int(rng.uniform(*gap) * SR)
    n = press[-1] + X.shape[1] + int(0.6 * SR)
    y = np.zeros(n, np.float32)
    for p, i in zip(press, idx):
        y[p - BEFORE:p - BEFORE + X.shape[1]] += X[i]
        rel.append(p - BEFORE + int(up[i]))
    return y, np.array(press), np.array(rel)


def guard_offline(y, press, rel, mode):
    cfg = G.Config(mode=mode, sr=SR)
    g = G.Guard(cfg, None)
    ev = sorted([(p, "down") for p in press] + [(r - int(0.01 * SR), "up") for r in rel])
    out, k = [], 0
    for s in range(0, len(y), 256):
        while k < len(ev) and ev[k][0] < s + 256:
            (g.key_down if ev[k][1] == "down" else g.key_up)(ev[k][0])
            k += 1
        out.append(g.feed(y[s:s + 256]))
    out.append(g.feed(np.zeros(g.D, np.float32)))
    return np.concatenate(out)[g.D:g.D + len(y)]


def predict(model, y, press):
    import torch
    W = cut(y, np.array(press))  # cut은 누름 시점 앞 BEFORE부터 자른다
    with torch.no_grad():
        model.eval()
        dev = next(model.parameters()).device
        return [KEYS[i] for i in model(features(W).to(dev)).argmax(1).cpu().tolist()]


def render_scene(frames_dir, start_no, title, sub, y, press, word, pred, note, warn=None):
    dur = len(y) / SR
    n_frames = int(np.ceil(dur * FPS))
    t = np.arange(len(y)) / SR
    step = max(1, len(y) // 4000)
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    for f in range(n_frames):
        now = f / FPS
        fig.clf()
        fig.text(0.06, 0.90, title, fontsize=26, color=TEXT, weight="bold")
        fig.text(0.06, 0.85, sub, fontsize=14, color=TEXT2)
        ax = fig.add_axes([0.06, 0.48, 0.88, 0.30])
        ax.plot(t[::step], y[::step], color=WAVE, lw=0.8)
        played = t[::step] <= now
        ax.plot(t[::step][played], y[::step][played], color=BLUE, lw=0.8)
        ax.axvline(now, color=TEXT, lw=1)
        for p in press:
            ax.axvline(p / SR, color=GRID, lw=0.8, zorder=0)
        lim = max(np.abs(y).max(), 1e-3) * 1.1
        ax.set_ylim(-lim, lim)
        ax.set_xlim(0, dur)
        ax.axis("off")
        n_shown = int(np.sum(press / SR <= now))
        x0 = 0.06
        fig.text(x0, 0.36, "실제로 친 키", fontsize=13, color=TEXT2)
        fig.text(x0, 0.20, "공격 모델이 소리만 듣고 맞힌 키", fontsize=13, color=TEXT2)
        for i in range(len(word)):
            xx = x0 + i * 0.062
            fig.text(xx, 0.28, word[i] if i < n_shown else "·", fontsize=30, color=TEXT, family="monospace")
            if i < n_shown:
                ok = pred[i] == word[i]
                fig.text(xx, 0.12, pred[i], fontsize=30, color=BLUE if ok else RED, family="monospace", weight="bold")
        if n_shown == len(word):
            acc = np.mean([a == b for a, b in zip(pred, word)])
            fig.text(0.94, 0.12, f"{acc * 100:.0f}% 맞힘", fontsize=22, color=BLUE if acc > 0.5 else RED, ha="right", weight="bold")
        fig.text(0.06, 0.04, note, fontsize=12, color=TEXT2)
        if warn and now > press[1] / SR:
            fig.text(0.94, 0.90, warn, fontsize=14, color=RED, ha="right", weight="bold")
        fig.savefig(frames_dir / f"f{start_no + f:05d}.png", facecolor=BG)
    plt.close(fig)
    return n_frames


def title_card(frames_dir, start_no, lines, seconds=2.5):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    for i, (txt, size, color) in enumerate(lines):
        fig.text(0.06, 0.62 - i * 0.12, txt, fontsize=size, color=color, weight="bold" if i == 0 else "normal")
    fig.savefig(frames_dir / "card.png", facecolor=BG)
    plt.close(fig)
    n = int(seconds * FPS)
    for f in range(n):
        shutil.copy(frames_dir / "card.png", frames_dir / f"f{start_no + f:05d}.png")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="segment_logged.py 결과(npz, 실제 녹음)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--word", default="korea2026")
    ap.add_argument("--speech", type=Path, default=ROOT / "data/speech/LibriSpeech/dev-clean-2")
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    rng = np.random.default_rng(7)
    d = np.load(a.data)
    X, y, up = d["X"], d["y"], d["up"]
    up = np.where(up >= 0, up, BEFORE + int(0.1 * SR))

    # 키마다 4개를 학습에서 빼 둔다. 영상의 키 소리는 여기서만 고른다
    held = np.zeros(len(y), bool)
    for k in range(len(KEYS)):
        held[rng.choice(np.where(y == k)[0], 4, replace=False)] = True
    model = fit(features(X[~held]), y[~held], a.epochs)
    pick, used = [], set()
    for ch in a.word:
        cands = [i for i in np.where(held & (y == KEYS.index(ch)))[0] if i not in used]
        pick.append(cands[0])
        used.add(cands[0])
    audio, press, rel = synth(X, up, pick, rng)
    audio = audio / np.abs(audio).max() * 0.6

    guarded = guard_offline(audio, press, rel, "mute")
    files = sorted(a.speech.rglob("*.flac"))
    rng.shuffle(files)
    s, _ = librosa.load(files[0], sr=SR)
    s = s[: len(audio)] if len(s) >= len(audio) else np.pad(s, (0, len(audio) - len(s)))
    s = s / active_rms(s) * np.sqrt(np.mean(audio[press[0]:press[-1]] ** 2)) * 1.5
    talk = audio + s
    talk_guarded = guard_offline(talk, press, rel, "holes")

    scenes = [
        ("1. 공격: 소리만 듣고 맞힌다", "맥북 키보드 소리 → 학습한 모델 (영상의 키 소리는 학습에 안 쓴 녹음)", audio,
         "키마다 소리가 조금씩 다르다. 그 차이를 CNN이 배운다.", None),
        ("2. KeyGuard: 말이 없을 때", "키를 누른 순간부터 뗄 때까지 배경 잡음으로 바꿔 회의 앱에 넘긴다", guarded,
         "운영체제가 아는 키 시각을 쓴다. 소리를 추측하지 않는다.", None),
        ("3. KeyGuard: 말하면서 칠 때", "말은 살리고 누름·뗌 순간만 80ms씩 지운다", talk_guarded,
         "말소리를 지키려면 덜 지워야 해서 보호가 약하다 → 경고를 띄운다.", "⚠ 말하면서 입력 중: 보호가 약합니다"),
    ]
    frames = ROOT / "data/demo_frames"
    if frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True)
    tracks, no = [], 0
    gap = np.zeros(int(2.5 * SR), np.float32)
    no += title_card(frames, no, [("KeyGuard", 44, TEXT), ("화상회의에서 새는 키보드 소리, 소리만으로 무엇을 쳤는지 알 수 있다", 18, TEXT2)])
    tracks.append(gap)
    for title, sub, sig, note, warn in scenes:
        pred = predict(model, sig, press)
        print(title, "".join(pred), flush=True)
        no += render_scene(frames, no, title, sub, sig, press, a.word, pred, note, warn)
        tracks.append(sig.astype(np.float32))
        n_pad = int(np.ceil(len(sig) / SR * FPS)) * SR // FPS - len(sig)
        if n_pad > 0:
            tracks.append(np.zeros(n_pad, np.float32))
    wav = ROOT / "data/demo_audio.wav"
    sf.write(wav, np.concatenate(tracks), SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "f%05d.png"),
                    "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                    "-shortest", str(a.out)], check=True)
    print(a.out)


if __name__ == "__main__":
    main()
