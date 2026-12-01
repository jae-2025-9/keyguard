"""방어 연산 모음. 공격 실험(키 소리 창)과 말소리 실험(긴 녹음)에서 같은 정의를 쓴다.

모든 방어는 '키를 누른 시각(press)과 뗀 시각(release)을 안다'는 전제다(실제로는 OS 키 이벤트).
- holes(L): 누름 [press−5ms, press+L], 뗌 [release−15ms, release−15ms+L] 두 구멍
- long(L):  누름부터 [press−5ms, press+L] 한 구멍(뗀 시각을 모를 때)
- burst:    타이핑하는 동안(첫 누름−5ms ~ 마지막 뗌+60ms) 통째로. 말이 없을 때 쓰는 모드
구멍은 무음(zero) 또는 일정한 크기의 잡음(noise)으로 채운다. 잡음 크기를 창마다 바꾸면
그 크기 자체가 정보가 될 수 있어서 호출하는 쪽이 고정값을 준다.
"""
import sys
import types

import numpy as np

PRE = 0.005
REL_PRE = 0.015


def spans_for(press, release, mode, L_ms, sr):
    """지울 구간 목록 [(시작, 끝)] (샘플)."""
    L = int(L_ms / 1000 * sr)
    out = []
    if mode == "holes":
        for p, r in zip(press, release):
            out.append((p - int(PRE * sr), p + L))
            a = r - int(REL_PRE * sr)
            out.append((a, a + L))
    elif mode == "long":
        for p in press:
            out.append((p - int(PRE * sr), p + L))
    elif mode == "burst":
        out.append((min(press) - int(PRE * sr), max(release) + int(0.06 * sr)))
    else:
        raise ValueError(mode)
    return out


def apply(x, spans, fill, level, rng):
    x = x.copy()
    n = len(x)
    for a, b in spans:
        a, b = max(a, 0), min(b, n)
        if b <= a:
            continue
        x[a:b] = 0 if fill == "zero" else rng.normal(0, level, b - a)
    return x


def muted_samples(spans, n):
    m = np.zeros(n, bool)
    for a, b in spans:
        m[max(a, 0):min(b, n)] = True
    return int(m.sum())


_df = None


def deepfilter(x, sr):
    """DeepFilterNet3 신경망 잡음 제거(비교군). 48kHz로 올려 처리한 뒤 원래 표본화율로 내린다."""
    global _df
    import librosa
    import torch
    if _df is None:
        # deepfilternet이 옛 torchaudio 경로를 타입 힌트로만 가져와서 빈 모듈로 막아 둔다
        m = types.ModuleType("torchaudio.backend")
        c = types.ModuleType("torchaudio.backend.common")
        c.AudioMetaData = object
        m.common = c
        sys.modules.setdefault("torchaudio.backend", m)
        sys.modules.setdefault("torchaudio.backend.common", c)
        from df.enhance import enhance, init_df
        model, state, _ = init_df(log_level="ERROR")
        _df = (model, state, enhance)
    model, state, enhance = _df
    y = librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=state.sr())
    y = enhance(model, state, torch.from_numpy(y)[None]).numpy()[0]
    y = librosa.resample(y, orig_sr=state.sr(), target_sr=sr)
    return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
