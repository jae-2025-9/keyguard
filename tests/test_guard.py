"""KeyGuard 처리기(Guard) 테스트. 마이크 없이 블록 단위로 넣어 본다.

    .venv/bin/python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import guard as G  # noqa: E402

SR = 48000


def run(x, events, mode, block=256, **kw):
    """events: [(도착 샘플, 이벤트 샘플, 'down'|'up')]. 도착 샘플이 들어온 블록에서 이벤트를 알린다(실시간과 같은 순서)."""
    g = G.Guard(G.Config(sr=SR, mode=mode, **kw), None)
    ev = sorted(events)
    out, k = [], 0
    for s in range(0, len(x), block):
        while k < len(ev) and ev[k][0] < s + block:
            _, i, kind = ev[k]
            (g.key_down if kind == "down" else g.key_up)(i)
            k += 1
        out.append(g.feed(x[s:s + block]))
    out.append(g.feed(np.zeros(g.D, np.float32)))
    return np.concatenate(out)[g.D:g.D + len(x)], g


def signal(n=SR * 2, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 0.1, n)).astype(np.float32)


def changed(a, b):
    return np.abs(a - b) > 1e-7


def test_off_is_exact_passthrough():
    x = signal()
    y, _ = run(x, [(SR // 2, SR // 2, "down")], "off")
    assert np.array_equal(x, y)


def test_mute_erases_from_down_minus_pre_to_up_plus_hang():
    x = signal()
    d, u = SR // 2, SR // 2 + int(0.08 * SR)
    y, g = run(x, [(d, d, "down"), (u, u, "up")], "mute")
    c = changed(x, y)
    a, b = d - g.down_pre, u + g.hang
    assert c[a:b].mean() > 0.99            # 그 구간은 전부 바뀜
    assert not c[: a - 10].any()           # 앞은 그대로
    assert not c[b + 10:].any()            # 뒤도 그대로


def test_holes_mode_erases_two_short_spans_only():
    x = signal()
    d, u = SR // 2, SR // 2 + int(0.1 * SR)
    y, g = run(x, [(d, d, "down"), (u, u, "up")], "holes", hole_ms=40)
    c = changed(x, y)
    assert c[d - g.down_pre:d + g.hole].mean() > 0.99
    assert c[u - g.up_pre:u - g.up_pre + g.hole].mean() > 0.99
    gap = c[d + g.hole + 10:u - g.up_pre - 10]
    assert len(gap) > 0 and not gap.any()  # 두 구멍 사이 말소리는 남는다
    assert c.sum() < 2 * (g.hole + max(g.down_pre, g.up_pre)) + 2 * 256


def test_late_event_still_catches_onset():
    """이벤트가 늦게 도착해도 '늦음 + 앞 여유(30ms) ≤ 출력 지연(60ms)'이면 소리 시작부터 지운다.
    실측 시차는 -7.6~+5.5ms(10–90%)라 이 여유 안에 든다."""
    x = signal()
    d = SR // 2
    late = int(0.025 * SR)
    y, g = run(x, [(d + late, d, "down"), (d + late + 4000, d + 4000, "up")], "mute")
    c = changed(x, y)
    assert c[d - g.down_pre:d + 4000].mean() > 0.99


def test_too_late_event_misses_only_the_overdue_part():
    """여유를 넘겨 늦으면(45ms) 이미 내보낸 앞부분만 못 지우고, 아직 안 나간 부분은 지운다."""
    x = signal()
    d = SR // 2
    late = int(0.045 * SR)
    y, g = run(x, [(d + late, d, "down"), (d + late + 4000, d + 4000, "up")], "mute")
    c = changed(x, y)
    overdue = late + g.down_pre - g.D  # 이미 나간 샘플 수(블록 단위 오차 있음)
    assert c[d - g.down_pre + overdue + 256:d + 4000].mean() > 0.99


def test_burst_keeps_muting_between_keys():
    """말 없을 때 모드: 키 사이(hang 안)도 이어서 지워 키 간격이 드러나지 않는다."""
    x = signal()
    ev = []
    for k in range(5):
        t = SR // 2 + k * int(0.2 * SR)
        ev += [(t, t, "down"), (t + 3600, t + 3600, "up")]
    y, g = run(x, ev, "mute")
    c = changed(x, y)
    first, last = SR // 2, SR // 2 + 4 * int(0.2 * SR) + 3600
    assert c[first - g.down_pre:last + g.hang].mean() > 0.99


def test_output_length_and_delay():
    x = signal()
    y, g = run(x, [], "auto")
    assert len(y) == len(x)
    assert g.D == int(0.06 * SR)
