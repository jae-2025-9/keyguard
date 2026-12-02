"""방어 연산 모음. 공격 실험(키 소리 창)과 말소리 실험(긴 녹음)에서 같은 정의를 쓴다.

모든 방어는 '키를 누른 시각(press)과 뗀 시각(release)을 안다'는 전제다(실제로는 OS 키 이벤트).
- holes(L): 누름 [press−5ms, press+L], 뗌 [release−15ms, release−15ms+L] 두 구멍
- long(L):  누름부터 [press−5ms, press+L] 한 구멍(뗀 시각을 모를 때)
- burst:    타이핑하는 동안(첫 누름−5ms ~ 마지막 뗌+60ms) 통째로. 말이 없을 때 쓰는 모드
구멍은 무음(zero), 일정한 크기의 잡음(noise), 또는 말소리 이어 붙이기(plc)로 채운다.
잡음 크기를 창마다 바꾸면 그 크기 자체가 정보가 될 수 있어서 호출하는 쪽이 고정값을 준다.
plc는 인터넷 전화가 잃어버린 음성 조각을 메우는 방식(packet loss concealment)이다: 구멍 바로 앞의
내보낸 소리만 보고 이어 붙이므로 구멍 안의 키 소리는 한 표본도 쓰지 않는다.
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


class Concealer:
    """구멍 앞 소리(hist, 이미 내보낸 소리)만으로 구멍을 이어 채운다.

    - 목소리(주기가 뚜렷함): 마지막 음높이 주기들을 겹쳐 이어 붙인다(WSOLA처럼 1~3주기 전 조각을 번갈아 써서
      한 주기만 되풀이할 때의 웅웅거림을 줄임). 20ms 뒤부터 천천히 줄이며 같은 음색의 잡음과 섞는다.
    - 목소리가 아님(자음·숨·배경): 앞 소리의 음색(LPC 16차)을 따른 잡음.
    키 소리는 구멍 안에 있으므로 이 조각에는 들어가지 않는다.
    """

    def __init__(self, hist, sr, rng):
        self.sr, self.rng = sr, rng
        h = np.asarray(hist, np.float64)
        self.level = float(np.sqrt(np.mean(h[-int(0.02 * sr):] ** 2)) + 1e-9)
        lo, hi = int(sr / 400), int(sr / 70)          # 음높이 70~400Hz
        seg = h[-int(0.03 * sr):]
        self.T, self.voiced = lo, False
        if len(h) >= hi + len(seg) and self.level > 1e-5:
            cs = []
            for lag in range(lo, hi + 1):
                a, b = h[-len(seg):], h[-len(seg) - lag:-lag]
                cs.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
            cs = np.array(cs)
            best = float(cs.max())
            peaks = [k for k in range(1, len(cs) - 1) if cs[k] >= cs[k - 1] and cs[k] >= cs[k + 1] and cs[k] >= 0.9 * best]
            bl = lo + (peaks[0] if peaks else int(np.argmax(cs)))  # 가장 짧은 주기의 봉우리(두 배 주기로 잡는 실수 방지)
            self.T, self.voiced = bl, best > 0.5
        self.hist = h
        # 같은 음색의 잡음: LPC 필터
        order = 16
        w = h[-int(0.03 * sr):] * np.hanning(min(len(h), int(0.03 * sr)))
        r = np.correlate(w, w, "full")[len(w) - 1:len(w) + order]
        self.lpc = None
        if len(w) > order and r[0] > 1e-12:
            from scipy.linalg import solve_toeplitz
            try:
                r = r.copy()
                r[0] *= 1.001                                    # 잡음 보정(필터가 터지지 않게)
                a = solve_toeplitz(r[:order], -r[1:order + 1])
                a = a * 0.94 ** np.arange(1, order + 1)         # 대역폭 넓히기(극점을 원 안쪽으로)
                if np.all(np.abs(np.roots(np.concatenate([[1.0], a]))) < 0.999):
                    self.lpc = np.concatenate([[1.0], a])
            except Exception:
                self.lpc = None
        self.zi = None
        self.pos = 0

    def _noise(self, n):
        from scipy.signal import lfilter, lfilter_zi
        e = self.rng.normal(0, 1, n)
        if self.lpc is None:
            return e * self.level
        if self.zi is None:
            self.zi = lfilter_zi([1.0], self.lpc) * 0
        y, self.zi = lfilter([1.0], self.lpc, e, zi=self.zi)
        rms = np.sqrt(np.mean(y ** 2))
        if not np.isfinite(rms) or rms <= 0:
            self.lpc = None
            return e * self.level
        return y / rms * self.level

    def _voiced(self, n):
        """마지막 1~3주기 전 조각(길이 2T)을 hann 창으로 T마다 겹쳐 더한다. 위상은 주기 단위로 맞으므로 이음매가 매끄럽다."""
        T, h = self.T, self.hist
        win = np.hanning(2 * T + 2)[1:-1]
        out = np.zeros(n + 3 * T)
        k, t = 0, 0
        while t < n + T:
            back = (1, 2, 3, 2)[k % 4] * T
            if len(h) < back + T:
                back = T
            out[t:t + 2 * T] += h[len(h) - back - T:len(h) - back + T] * win
            t += T
            k += 1
        return out[T:T + n]

    def next(self, n):
        i = self.pos + np.arange(n)
        self.pos += n
        noise = self._noise(n)
        if not self.voiced:
            return noise * np.clip(1 - (i / self.sr - 0.06) / 0.2, 0.3, 1)   # 60ms 뒤부터 천천히 줄임
        v = self._voiced(int(self.pos))[-n:]
        g = np.clip(1 - (i / self.sr - 0.02) / 0.12, 0.0, 1.0)               # 20ms 뒤부터 120ms 동안 목소리를 줄이고
        return v * g + noise * (1 - g) * 0.5                                  # 같은 음색 잡음으로 넘어감


def merge(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def conceal(x, spans, sr, rng, hist_ms=60, xfade_ms=8):
    """구멍을 시간 순서대로 이어 붙이기로 채운다. 앞 구멍을 채운 결과가 다음 구멍의 '앞 소리'가 된다."""
    y = np.asarray(x, np.float64).copy()
    n, H, X = len(y), int(hist_ms / 1000 * sr), int(xfade_ms / 1000 * sr)
    for a, b in merge(spans):
        a, b = max(a, 0), min(b, n)
        if b <= a:
            continue
        c = Concealer(y[max(0, a - H):a], sr, rng)
        fill = c.next(b - a + X)
        # 구멍 시작: 앞 소리에서 이어지게 짧게 겹침
        y[a:b] = fill[: b - a]
        # 구멍 끝: 이어 붙인 소리에서 실제 소리로 X 동안 넘어감
        e = min(X, n - b)
        if e > 0:
            w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, e))
            y[b:b + e] = (1 - w) * fill[b - a:b - a + e] + w * y[b:b + e]
    return y.astype(np.float32)


def harmonic(x, sr, margin=2.0):
    """타격음(키 소리처럼 짧고 넓은 대역) 성분을 걸러 내고 울림(모음처럼 이어지는) 성분만 남긴다(HPSS, 시간축 중앙값 필터)."""
    import librosa
    S = librosa.stft(np.asarray(x, np.float32), n_fft=1024, hop_length=256)
    H, _ = librosa.decompose.hpss(S, margin=margin)
    y = librosa.istft(H, hop_length=256, length=len(x))
    return y.astype(np.float32)


def splice(x, z, spans, sr, xfade_ms=5):
    """구멍 안만 z(예: 신경망 잡음 제거 결과)로 바꾼다. 가장자리는 짧게 겹쳐 넘어간다."""
    y = np.asarray(x, np.float32).copy()
    n, X = len(y), int(xfade_ms / 1000 * sr)
    m = np.zeros(n)
    for a, b in merge(spans):
        a, b = max(a, 0), min(b, n)
        if b > a:
            m[a:b] = 1
    if X > 1:
        k = np.hanning(2 * X + 1)
        k /= k.sum()
        m = np.clip(np.convolve(m, k, mode="same") * 1.0, 0, 1)
        for a, b in merge(spans):  # 구멍 안은 반드시 1(키 소리가 가장자리로 새지 않게)
            m[max(a, 0):min(b, n)] = 1
    return (1 - m) * y + m * z[:n]


def apply(x, spans, fill, level, rng, sr=None):
    if fill == "plc":
        return conceal(x, spans, sr, rng)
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
