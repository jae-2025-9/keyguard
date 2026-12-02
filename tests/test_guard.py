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
    y, g = run(x, [], "auto", talk_fill="noise")
    assert len(y) == len(x)
    assert g.D == int(0.06 * SR)
    _, g2 = run(x[:SR // 10], [], "auto")          # 말하는 중 구멍을 신경망으로 채우면 조각 계산을 기다리려고 100ms
    assert g2.D == int(0.1 * SR)


def test_dfhole_keeps_speech_removes_click():
    """말하는 중 구멍(dfhole): 구멍 안에서 말(배음 있는 소리)은 남고 키 소리(딸깍)는 줄어야 한다. 파일 처리는 늦는 조각이 없다."""
    sr = 48000
    rng = np.random.default_rng(0)
    t = np.arange(sr * 3) / sr
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    voice = sum(0.05 / k * np.sin(2 * np.pi * k * np.cumsum(f0) / sr) for k in range(1, 12)).astype(np.float32)
    voice *= (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t) ** 2).astype(np.float32)
    click = np.zeros_like(voice)
    downs = [1.0, 1.5, 2.0]
    n = int(0.03 * sr)
    for d in downs:
        s = int((d + 0.01) * sr)
        click[s:s + n] += (rng.normal(0, 0.4, n) * np.exp(-np.arange(n) / (n / 5))).astype(np.float32)
    x = voice + click
    g = G.Guard(G.Config(sr=sr, mode="holes", calibrate=False, talk_fill="dfhole"))
    ev = sorted([(int(d * sr), "down") for d in downs] + [(int((d + 0.08) * sr), "up") for d in downs])
    outs, k = [], 0
    for s in range(0, len(x), 256):
        while k < len(ev) and ev[k][0] < s + 256:
            (g.key_down if ev[k][1] == "down" else g.key_up)(ev[k][0])
            k += 1
        outs.append(g.feed(x[s:s + 256]))
    outs.append(g.feed(np.zeros(g.D, np.float32)))
    y = np.concatenate(outs)[g.D:g.D + len(x)]
    assert g.stats.df_miss == 0
    for d in downs:
        a, b = int((d + 0.01) * sr), int((d + 0.04) * sr)
        resid = y[a:b] - voice[a:b]
        click_db = 20 * np.log10(np.sqrt(np.mean(click[a:b] ** 2)) / np.sqrt(np.mean(resid ** 2)))
        assert click_db > 6, click_db                     # 키 소리(와 오차)가 6dB 넘게 줄어든다
        a2, b2 = int((d + 0.05) * sr), int((d + 0.09) * sr)  # 딸깍이 끝난 구멍 뒷부분: 말이 남아 있다
        corr = np.corrcoef(y[a2:b2], voice[a2:b2])[0, 1]
        assert corr > 0.7, corr


def test_decoys_collected_when_silent_and_mixed_when_speaking():
    """말없이 친 키로 조각을 모으고, 말하면서 칠 때 키마다 가짜 키 하나를 섞어 구멍까지 낸다."""
    import types
    sr = 48000
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.01, sr * 5).astype(np.float32)
    n = int(0.03 * sr)
    downs = [0.5 + 0.3 * k for k in range(6)] + [3.0 + 0.3 * k for k in range(4)]
    for d in downs:
        s = int((d + 0.005) * sr)
        x[s:s + n] += (rng.normal(0, 0.3, n) * np.exp(-np.arange(n) / (n / 5))).astype(np.float32)
    vad = types.SimpleNamespace(last_speech=-10**12, feed=lambda blk: None)
    g = G.Guard(G.Config(sr=sr, mode="auto", calibrate=False, decoys=True), vad)
    ev = sorted([(int(d * sr), "down") for d in downs] + [(int((d + 0.08) * sr), "up") for d in downs])
    k = 0
    out = []
    for s in range(0, len(x), 256):
        if s >= int(2.8 * sr):
            vad.last_speech = s                       # 2.8초부터 '말하는 중'
        while k < len(ev) and ev[k][0] < s + 256:
            (g.key_down if ev[k][1] == "down" else g.key_up)(ev[k][0])
            k += 1
        out.append(g.feed(x[s:s + 256]))
    assert len(g.snips) == 6                          # 말없이 친 6타에서 조각
    assert all(abs(h - 0.08 * sr) <= 2 for _, h in g.snips)            # 실제로 누르고 있던 시간을 같이 기록
    assert all(abs(len(sn) - (0.075 + 0.08 + 0.08) * sr) <= 3 for sn, _ in g.snips)  # 누름 75ms 앞 ~ 뗌 80ms 뒤
    assert g.stats.keys_while_speaking == 4
    assert g.stats.decoys == 4                        # 말하면서 친 4타마다 가짜 키 하나
    assert g.stats.df_miss == 0
    assert np.isfinite(np.concatenate(out)).all()



def test_decoy_snippets_skip_keys_with_neighbors():
    """조각 안에 다른 키 소리가 섞이면 그 키는 걷히지 않고 새므로, 앞뒤로 가까운 키가 있는 누름은 조각으로 쓰지 않는다."""
    import types
    sr = 48000
    x = np.random.default_rng(2).normal(0, 0.01, sr * 2).astype(np.float32)
    vad = types.SimpleNamespace(last_speech=-10**12, feed=lambda blk: None)
    g = G.Guard(G.Config(sr=sr, mode="auto", calibrate=False, decoys=True), vad)
    downs = [0.5, 0.62, 1.2]                          # 앞 둘은 120ms 간격(겹침), 마지막만 고립
    ev = sorted([(int(d * sr), "down") for d in downs] + [(int((d + 0.08) * sr), "up") for d in downs])
    k = 0
    for s in range(0, len(x), 256):
        while k < len(ev) and ev[k][0] < s + 256:
            (g.key_down if ev[k][1] == "down" else g.key_up)(ev[k][0])
            k += 1
        g.feed(x[s:s + 256])
    assert len(g.snips) == 1
