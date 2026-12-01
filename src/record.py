"""키 소리 수집 도구 (윈도우·맥 공통).

화면에 나온 글자를 따라 치면 마이크 녹음과 키를 누른 시각·뗀 시각을 같이 저장한다.
라벨은 화면 글자가 아니라 실제로 누른 키로 붙이므로 오타가 나도 그대로 치면 된다.

    맥:     .venv/bin/python -I src/record.py data/mine/mac1 --reps 25
    윈도우: .venv\\Scripts\\python -I src\\record.py data\\mine\\win1 --reps 25

- 키 36개(1–0, a–z)를 키마다 --reps번씩 섞어서 보여 준다.
- 한 키씩 띄엄띄엄(초당 2타 정도) 친다. 키 소리가 서로 겹치지 않게 하기 위해서다.
- Esc로 중단하면 그때까지 친 것은 저장된다.
- 이 도구가 켜져 있는 동안 친 키는 창과 상관없이 전부 기록된다. 실제 비밀번호나 대화는 치지 않는다.
- 맥은 터미널 앱에 '입력 모니터링'과 '마이크' 권한이 필요하다(시스템 설정 > 개인정보 보호 및 보안).

저장: <out>.wav(마이크 원본), <out>.keys.csv(key, t_down, t_up: 녹음 시작부터의 초).
"""
import argparse
import csv
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

KEYS = "1234567890qwertyuiopasdfghjklzxcvbnm"
LINE = 12


class Console:
    """입력한 글자가 화면에 찍히지 않게 하고, 남은 입력은 버린다."""

    def __enter__(self):
        if os.name == "nt":
            return self
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        new = termios.tcgetattr(self.fd)
        new[3] &= ~termios.ECHO
        termios.tcsetattr(self.fd, termios.TCSADRAIN, new)
        return self

    def drain(self):
        if os.name == "nt":
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios
            termios.tcflush(self.fd, termios.TCIFLUSH)

    def __exit__(self, *exc):
        self.drain()
        if os.name != "nt":
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)


# 맥 키 코드(kVK_ANSI_*) → 글자. 한글 입력 상태면 char가 한글로 와서 키 코드로 찾는다.
MAC_VK = {0: "a", 1: "s", 2: "d", 3: "f", 4: "h", 5: "g", 6: "z", 7: "x", 8: "c", 9: "v", 11: "b",
          12: "q", 13: "w", 14: "e", 15: "r", 16: "y", 17: "t", 18: "1", 19: "2", 20: "3", 21: "4",
          22: "6", 23: "5", 25: "9", 26: "7", 28: "8", 29: "0", 31: "o", 32: "u", 34: "i", 35: "p",
          37: "l", 38: "j", 40: "k", 45: "n", 46: "m"}


def keychar(k):
    vk = getattr(k, "vk", None)
    if vk is not None:
        if sys.platform == "darwin":
            return MAC_VK.get(vk)
        if os.name == "nt" and (0x30 <= vk <= 0x39 or 0x41 <= vk <= 0x5A):
            return chr(vk).lower()
    c = getattr(k, "char", None)
    if c and c.lower() in KEYS:
        return c.lower()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="저장 경로(확장자 없이)")
    ap.add_argument("--reps", type=int, default=25, help="키마다 몇 번")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--device", default=None, help="입력 장치 이름 일부(기본: 시스템 기본 마이크)")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)

    seq = list(KEYS) * a.reps
    random.shuffle(seq)

    chunks, anchors = [], []  # anchors: (이 버퍼 첫 샘플의 스트림 시각, 누적 샘플 번호)
    total = [0]
    lock = threading.Lock()

    def cb(indata, frames, t, status):
        with lock:
            anchors.append((t.inputBufferAdcTime, total[0]))
            chunks.append(indata[:, 0].copy())
            total[0] += frames

    stream = sd.InputStream(samplerate=a.sr, channels=1, dtype="float32", callback=cb, device=a.device)
    events = queue.Queue()
    down = {}      # 누르고 있는 키 → 누른 시각
    rows = []      # (키, 누른 시각, 뗀 시각) — 스트림 시각
    stop = threading.Event()

    def on_press(k):
        now = stream.time
        if k == keyboard.Key.esc:
            stop.set()
            events.put(None)
            return
        c = keychar(k)
        if c and c not in down:  # 꾹 누르고 있을 때 반복 입력은 무시
            down[c] = now
            events.put(c)

    def on_release(k):
        now = stream.time
        c = keychar(k)
        if c and c in down:
            rows.append((c, down.pop(c), now))

    print(f"장치: {sd.query_devices(stream.device)['name']}  {a.sr}Hz  총 {len(seq)}타.  Esc=중단")
    print("시작하려면 아무 글자 키나 누르세요.")
    stream.start()
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    done = 0
    with Console() as con:
        try:
            events.get(timeout=20)
        except queue.Empty:
            print("키 입력이 잡히지 않습니다. 맥이면 터미널 앱에 '입력 모니터링' 권한을 주고 터미널을 다시 여세요.")
            stop.set()
        rows.clear()
        down.clear()
        i = 0
        while i < len(seq) and not stop.is_set():
            line = seq[i:i + LINE]
            sys.stdout.write(f"[{i:4d}/{len(seq)}]  " + " ".join(line) + "\n          ")
            sys.stdout.flush()
            j = 0
            while j < len(line):
                c = events.get()
                if c is None:
                    break
                sys.stdout.write(c + " ")
                sys.stdout.flush()
                j += 1
            con.drain()
            i += len(line)
            sys.stdout.write("\n")
        time.sleep(0.5)  # 마지막 키의 뗌 소리·꼬리까지
    listener.stop()
    stream.stop()
    stream.close()

    with lock:
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        anc = np.array(anchors)

    def to_sec(t):  # 스트림 시각 → 녹음 시작부터의 초. 버퍼마다 기록한 기준점으로 맞춘다
        k = max(np.searchsorted(anc[:, 0], t) - 1, 0)
        return round(float(anc[k, 1] + (t - anc[k, 0]) * a.sr) / a.sr, 5)

    rows.sort(key=lambda r: r[1])
    sf.write(f"{a.out}.wav", audio, a.sr, subtype="FLOAT")
    with open(f"{a.out}.keys.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "t_down", "t_up"])
        w.writerows((c, to_sec(td), to_sec(tu)) for c, td, tu in rows)
    hold = np.array([tu - td for _, td, tu in rows]) * 1000 if rows else np.zeros(1)
    print(f"\n저장: {a.out}.wav ({len(audio) / a.sr:.0f}초), {a.out}.keys.csv ({len(rows)}타, 누르고 있던 시간 중앙 {np.median(hold):.0f}ms)")


if __name__ == "__main__":
    main()
