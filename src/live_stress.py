"""실시간 부하 시험: 실제 오디오 장치(마이크 → KeyGuard → 가상 마이크)에 가짜 키보드가 초당 5타를 친다.

처음 8초는 '말 없음'(내 키 소리 조각 모으기), 그 뒤는 '말하는 중'으로 고정해(음성 검출기를 흉내 냄)
신경망으로 키 소리만 걷어 내는 구멍과 가짜 키(리듬 숨기기 켬)가 실시간으로 함께 도는 가장 무거운 경우를 본다.
신경망 조각이 출력 전에 나오지 못한 표본 수(df_miss)와 오디오 끊김, 섞은 가짜 키 수를 기록한다. 사람이 칠 필요 없다.

    .venv/bin/python -I src/live_stress.py --seconds 30 --out results/live_stress.json
"""
import argparse
import json
import os
import signal
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class FakeListener:
    """pynput 대신: 1.5초 뒤부터 0.2초마다 누르고 80ms 뒤 뗀다(키 7개를 돌아가며)."""

    def __init__(self, on_press, on_release):
        self.p, self.r, self.stop = on_press, on_release, threading.Event()

    def __enter__(self):
        def run():
            time.sleep(1.5)
            k = 0
            while not self.stop.is_set():
                key = f"k{k % 7}"
                self.p(key)
                time.sleep(0.08)
                self.r(key)
                time.sleep(0.12)
                k += 1
        threading.Thread(target=run, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--in-device", default="MacBook Pro")
    ap.add_argument("--out-device", default="BlackHole")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    kb = types.SimpleNamespace(Listener=FakeListener)
    sys.modules["pynput"] = types.SimpleNamespace(keyboard=kb)
    sys.modules["pynput.keyboard"] = kb
    os.environ.setdefault("KEYGUARD_STATE", str(Path(tempfile.gettempdir()) / "keyguard_stress.json"))
    import guard as G

    class FakeVAD:  # 처음 8초는 말 없음, 그 뒤는 계속 말하는 중
        def __init__(self, sr):
            self.sr, self.pos, self.last_speech = sr, 0, -10**12

        def feed(self, x):
            self.pos += len(x)
            if self.pos > 8 * self.sr:
                self.last_speech = self.pos
    G.SpeechDetector = FakeVAD

    def stopper():
        time.sleep(a.seconds)
        os.kill(os.getpid(), signal.SIGINT)
    threading.Thread(target=stopper, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        G.run_live(G.Config(mode="auto", calibrate=False, decoys=True), in_device=a.in_device, out_device=a.out_device, save=tmp)
        m = json.loads((Path(tmp) / "meta.json").read_text())
    res = {k: m[k] for k in ["seconds", "keys", "keys_while_speaking", "decoys", "xruns", "xrun_at", "df_miss", "talk_fill", "devices", "sr"]}
    res["df_miss_ms"] = m["df_miss"] / m["sr"] * 1000
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
