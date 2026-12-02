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
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import guard as G  # noqa: E402

SR = 48000
BLOCK = 256


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYGUARD_STATE", str(tmp_path / "keyguard.json"))


class FakeTime:
    def __init__(self, t):
        self.inputBufferAdcTime = t
        self.currentTime = t


def make_fakes(x, key_events):
    """x: 마이크로 들어올 소리. key_events: [(초, 'down'|'up')]. 키는 모두 같은 키 'k'로 친다."""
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
                        (lst.on_press if ev[k][1] == "down" else lst.on_release)("k")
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
    D = int(0.1 * SR)
    y = y[D:]                      # 출력은 100ms 늦게 나온다(말하는 중 구멍을 신경망으로 채우는 기본 설정)
    x = x[: len(y)]
    changed = np.abs(y - x) > 1e-7
    a, b = int((1.0 - 0.03) * SR), int((1.38 + 0.25) * SR)   # 첫 누름−30ms ~ 마지막 뗌+250ms
    assert changed[a:b].mean() > 0.99, changed[a:b].mean()
    assert not changed[: a - BLOCK].any()
    assert not changed[b + BLOCK:].any()


def click(x, t, amp):
    """키 소리 흉내: t초에 시작해 25ms 동안 잦아드는 잡음."""
    i, n = int(t * SR), int(0.025 * SR)
    x[i:i + n] += (np.random.default_rng(int(t * 1000)).normal(0, amp, n) * np.exp(-np.arange(n) / (n / 4))).astype(np.float32)


def test_run_live_save_and_check(monkeypatch, tmp_path):
    """--save 기록을 live_check가 읽어 '키 소리가 지워졌다'고 판정하는지."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.003, SR * 8).astype(np.float32)
    keys = []
    for i in range(24):
        t = 1.0 + i * 0.25
        keys += [(t, "down"), (t + 0.08, "up")]
        click(x, t + 0.003, 0.3)      # 소리는 이벤트보다 3ms 늦게 시작
        click(x, t + 0.083, 0.15)
    sd, keyboard, state = make_fakes(x, keys)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=keyboard))
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)

    def fake_sleep(_):
        if state["done"].wait(timeout=60):
            raise KeyboardInterrupt
    monkeypatch.setattr(G.time, "sleep", fake_sleep)

    G.run_live(G.Config(mode="auto"), out_device="BlackHole", save=tmp_path / "s")
    import live_check
    res = live_check.analyze(tmp_path / "s")
    assert res["keys_logged"] == 24 and res["keys_heard"] == 24, res
    assert res["press_erased"] == 1.0 and res["release_erased"] == 1.0, res
    assert -10 < res["lag_ms_median"] < 5, res
    assert res["xruns"] == 0 and res["pass"], res
