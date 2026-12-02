"""시차 측정에 쓰는 소리 시작 찾기가 합성 클릭의 실제 시작을 1ms 안으로 맞히는지."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from segment import SR  # noqa: E402
from segment_logged import envelope, onset_fine  # noqa: E402


def test_onset_fine_on_clicks():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.003, SR * 4)
    starts = [0.5 + i * 0.3 for i in range(10)]
    n = int(0.025 * SR)
    for t in starts:
        s = int(t * SR)
        y[s:s + n] += rng.normal(0, 0.3, n) * np.exp(-np.arange(n) / (n / 4))
    env = envelope(y)
    bg = float(np.percentile(env, 20))
    err = [(onset_fine(env, t + 0.01, bg) / SR - t) * 1000 for t in starts]  # 이벤트가 10ms 늦게 와도
    assert max(abs(e) for e in err) < 1.0, err
