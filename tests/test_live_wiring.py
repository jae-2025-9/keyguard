"""실시간 모드(run_live) 연결 테스트: 가짜 오디오 장치와 가짜 키보드로 처음부터 끝까지 돌린다.

실제 마이크·가상 오디오 장치 없이 확인하는 것:
- 키 이벤트 시각(stream.time) → 녹음 샘플 위치 변환
- VAD 스레드(Silero)와 오디오 콜백이 함께 돌아도 멈추지 않는다
- 말 없는 상태에서 친 키 구간만 지워지고 나머지는 그대로 나간다
"""
import sys
import threading
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import guard as G  # noqa: E402

SR = 48000
BLOCK = 256


class FakeTime:
    def __init__(self, t):
        self.inputBufferAdcTime = t
        self.currentTime = t


def make_fakes(x, key_events):
    """x: 마이크로 들어올 소리. key_events: [(초, 'down'|'up')]."""
    state = {"listener": None, "done": threading.Event(), "now": 0.0, "out": []}

    class Stream:
        def __init__(self, samplerate, blocksize, channels, dtype, device, callback, latency):
            self.cb = callback
            self.device = (0, 1)

        @property
        def time(self):
            return state["now"]

        def __enter__(self):
            def run():
                while state["listener"] is None:
                    pass
                ev = sorted(key_events)
                k = 0
                for s in range(0, len(x) - BLOCK + 1, BLOCK):
                    t = s / SR
                    while k < len(ev) and ev[k][0] <= t:  # 이 블록 전에 일어난 키 이벤트
                        state["now"] = ev[k][0]
                        lst = state["listener"]
                        (lst.on_press if ev[k][1] == "down" else lst.on_release)(object())
                        k += 1
                    state["now"] = t
                    out = np.zeros((BLOCK, 1), np.float32)
                    self.cb(x[s:s + BLOCK, None], out, BLOCK, FakeTime(t), None)
                    state["out"].append(out[:, 0].copy())
                state["done"].set()
            threading.Thread(target=run, daemon=True).start()
            return self

        def __exit__(self, *a):
            return False

    devs = [{"name": "가짜 마이크", "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": SR},
            {"name": "BlackHole 2ch", "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": SR}]
    sd = types.SimpleNamespace(
        query_devices=lambda i=None: devs if i is None else devs[i],
        default=types.SimpleNamespace(device=(0, 1)),
        Stream=Stream,
    )

    class Listener:
        def __init__(self, on_press, on_release):
            self.on_press, self.on_release = on_press, on_release

        def __enter__(self):
            state["listener"] = self
            return self

        def __exit__(self, *a):
            return False

    keyboard = types.SimpleNamespace(Listener=Listener)
    return sd, keyboard, state


def test_run_live_end_to_end(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, SR * 3).astype(np.float32)  # 조용한 방(말 없음)
    keys = [(1.0, "down"), (1.08, "up"), (1.30, "down"), (1.38, "up")]
    sd, keyboard, state = make_fakes(x, keys)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=keyboard))
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)

    def fake_sleep(_):
        if state["done"].wait(timeout=60):
            raise KeyboardInterrupt
    monkeypatch.setattr(G.time, "sleep", fake_sleep)

    G.run_live(G.Config(mode="auto"), out_device="BlackHole")
    y = np.concatenate(state["out"])
    D = int(0.06 * SR)
    y = y[D:]                      # 출력은 60ms 늦게 나온다
    x = x[: len(y)]
    changed = np.abs(y - x) > 1e-7
    a, b = int((1.0 - 0.03) * SR), int((1.38 + 0.25) * SR)   # 첫 누름−30ms ~ 마지막 뗌+250ms
    assert changed[a:b].mean() > 0.99, changed[a:b].mean()
    assert not changed[: a - BLOCK].any()
    assert not changed[b + BLOCK:].any()
