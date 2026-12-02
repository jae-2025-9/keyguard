"""키 시각 자동 보정: 소리가 키 이벤트보다 47ms 늦게 들어오는 장치(맥북 내장 마이크 48kHz 실측)에서
보정이 그 어긋남을 찾아, 말하는 중 모드의 짧은 구멍이 키 소리를 덮게 되는지."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import guard as G  # noqa: E402

SR, BLOCK, LATE = 48000, 256, 0.047


def run(calibrate):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.002, SR * 12).astype(np.float32)
    downs = [1.0 + k * 0.4 for k in range(25)]
    n = int(0.06 * SR)  # 실제 키 소리처럼 수십 ms 울림
    for t in downs:  # 누른 소리, 80ms 뒤 뗀 소리(둘 다 이벤트보다 LATE만큼 늦게 들어옴)
        for at, amp in [(t, 0.3), (t + 0.08, 0.15)]:
            s = int((at + LATE) * SR)
            x[s:s + n] += (rng.normal(0, amp, n) * np.exp(-np.arange(n) / (n / 3))).astype(np.float32)
    g = G.Guard(G.Config(sr=SR, mode="holes", talk_fill="noise", calibrate=calibrate))  # 구멍 모드, VAD 없음(=말 없음으로 보정)
    ev = sorted([(int(t * SR), "down") for t in downs] + [(int((t + 0.08) * SR), "up") for t in downs])
    outs, k = [], 0
    for s in range(0, len(x), BLOCK):
        while k < len(ev) and ev[k][0] < s + BLOCK:
            (g.key_down if ev[k][1] == "down" else g.key_up)(ev[k][0])
            k += 1
        outs.append(g.feed(x[s:s + BLOCK]))
    outs.append(g.feed(np.zeros(g.D, np.float32)))
    y = np.concatenate(outs)[g.D:g.D + len(x)]
    # 보정이 자리 잡은 뒤(10번째 키부터) 누른 소리·뗀 소리 첫 40ms가 원본보다 얼마나 줄었나
    drops = []
    for t in downs[10:]:
        for at in [t, t + 0.08]:
            a = int((at + LATE) * SR)
            b = a + int(0.04 * SR)
            drops.append(20 * np.log10(np.sqrt(np.mean(x[a:b] ** 2)) / np.sqrt(np.mean(y[a:b] ** 2) + 1e-12)))
    return g.stats.offset_ms, float(np.min(drops))


def test_calibration_finds_device_delay():
    off, worst = run(True)
    assert 30 < off < 45, off            # 47ms − 목표 위치 10ms ≈ 37ms
    assert worst > 20, worst             # 모든 키 소리가 20dB 넘게 줄어든다


def test_without_calibration_tail_leaks():
    off, worst = run(False)
    assert off == 0
    assert worst < 10, worst             # 보정 없으면 뗌 구멍이 뗀 소리 뒷부분을 놓친다
