"""KeyGuard: 화상회의로 새는 키 소리를 지우는 방어 프로그램 (윈도우·맥 공통).

마이크와 회의 앱 사이에 끼어서, 운영체제가 알려 주는 키 누름·뗌 시각에 맞춰 그 구간 소리를 지우고
가상 마이크로 넘긴다. 회의 앱(줌 등)에서는 마이크를 가상 장치로 고른다.

    맥:     BlackHole 2ch 설치 →  python src/guard.py live --out-device "BlackHole"
    윈도우: VB-CABLE 설치     →  python src\\guard.py live --out-device "CABLE Input"
    파일:   python src/guard.py file 녹음.wav 녹음.keys.csv 결과.wav   (record.py 녹음을 그대로 처리)
    시험:   python src/guard.py live --out-device "BlackHole" --save results/live1
            → python src/live_check.py results/live1   (실제 장치에서 키 소리가 제때 지워졌는지 판정)

두 모드를 자동으로 고른다(음성 구간 검출은 Silero VAD, 키 소리를 말로 착각하지 않음).
- 말이 없을 때: 타이핑하는 동안 소리를 통째로 배경 잡음으로 바꾼다. 공격 정확도가 찍기 수준까지 떨어진다.
- 말하는 중일 때: 누를 때·뗄 때 80ms 구간 안에서만 신경망 잡음 제거(DeepFilterNet3)로 키 소리를 걷어 내고 말은 남긴다.
  --decoys(리듬 숨기기)를 켜면 말없이 칠 때 모아 둔 내 키 소리를 가짜 키로 섞고 똑같이 걷어 내,
  남는 찌꺼기로 타이핑 리듬이 드러나지 않게 한다(말 알아듣기가 조금 준다).
  (--talk-fill noise면 예전처럼 그 구간을 잡음으로 채운다. 말이 끊겨 들리므로 경고를 띄운다.)

처리는 입력을 --delay ms만큼 늦춰 내보낸다(신경망을 쓰면 최소 100ms). 키 이벤트가 소리보다 조금 늦게 와도
그 소리가 나가기 전에 처리할 수 있게 하는 여유다. 장치마다 다른 키 시각 어긋남은 말없이 친 키로 스스로 맞춘다.
"""
import argparse
import csv
import json
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Config:
    sr: int = 48000
    delay_ms: float = 60.0      # 출력 지연(키 이벤트가 늦게 와도 지울 수 있는 여유)
    down_pre_ms: float = 30.0   # 누름 이벤트보다 이만큼 앞부터 지운다(소리가 이벤트보다 먼저 시작할 수 있음)
    up_pre_ms: float = 15.0
    hole_ms: float = 80.0       # 말하는 중 모드의 구멍 길이(누름·뗌 각각)
    hang_ms: float = 250.0      # 말 없을 때 모드: 마지막 키 뒤 이만큼 더 지운다(뗌 소리·울림·다음 키까지)
    speech_hold_ms: float = 600.0  # 이 시간 안에 말이 있었으면 '말하는 중'
    mode: str = "auto"          # auto | mute | holes | off
    calibrate: bool = True      # 말 없을 때 친 키로 키 시각과 실제 소리의 어긋남(장치 지연)을 스스로 잰다
    offset_ms: float = 0.0      # 처음 쓸 어긋남(이전 실행에서 잰 값). 키 시각에 더한다
    talk_fill: str = "dfhole"   # 말하는 중 구멍 채우기: dfhole(구멍 안만 신경망 잡음 제거, 말은 남기고 키 소리만 걷음) | noise
    decoys: bool = False        # 리듬 숨기기(선택): 말하는 중 내 키 소리 조각을 가짜 키로 섞고 진짜와 똑같이 걷어 낸다(dfhole일 때).
                                # 진짜·가짜 구별 49%로 타이핑 리듬이 숨지만, 말 알아듣기가 조금 준다(끝에서 끝까지 0.78 → 0.72)
    decoy_pre_ms: float = 75.0  # 가짜 키 조각: 누름 이만큼 앞부터
    decoy_post_ms: float = 80.0 #               뗌 이만큼 뒤까지


@dataclass
class Stats:
    keys: int = 0
    keys_while_speaking: int = 0
    muted: int = 0
    total: int = 0
    warnings: list = field(default_factory=list)
    decisions: list = field(default_factory=list)  # (누름 샘플 번호, 말하는 중으로 판정했나)
    offset_ms: float = 0.0      # 지금 쓰는 키 시각 보정
    cal_n: int = 0              # 보정에 쓴 키 수
    df_miss: int = 0            # 말하는 중 구멍에서 신경망 계산이 늦어 잡음으로 채운 표본 수
    decoys: int = 0             # 섞은 가짜 키 수


class SpeechDetector:
    """Silero VAD를 16kHz 512샘플 단위로 돌린다. 마지막으로 말이 들린 입력 샘플 위치를 기억한다."""

    def __init__(self, sr):
        import torch
        from silero_vad import load_silero_vad
        self.torch = torch
        torch.set_num_threads(1)  # 작은 모델이라 한 스레드면 충분, 여러 스레드가 오디오 콜백과 CPU를 다투지 않게
        self.model = load_silero_vad()
        with torch.no_grad():  # 첫 계산이 느려 실시간 시작 직후 소리가 끊기지 않게 미리 한 번 돌린다
            for _ in range(3):
                self.model(torch.zeros(512), 16000)
        self.model.reset_states()
        self.sr = sr
        self.buf = np.zeros(0, np.float32)
        self.pos = 0                # 지금까지 판정한 입력 샘플 수(원래 표본화율)
        self.last_speech = -10**12  # 마지막으로 말이 들린 입력 샘플 번호

    def feed(self, x):
        from math import gcd

        from scipy.signal import resample_poly
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)])
        n_in = int(round(512 * self.sr / 16000))
        g = gcd(16000, self.sr)
        while len(self.buf) >= n_in:
            chunk, self.buf = self.buf[:n_in], self.buf[n_in:]
            y = chunk if self.sr == 16000 else resample_poly(chunk, 16000 // g, self.sr // g)[:512]
            if len(y) < 512:
                y = np.pad(y, (0, 512 - len(y)))
            with self.torch.no_grad():
                p = self.model(self.torch.from_numpy(y.astype(np.float32)), 16000).item()
            self.pos += n_in
            if p > 0.5:
                self.last_speech = self.pos


class Guard:
    """블록 단위 처리기. 실시간·파일 모드가 같은 처리기를 쓴다.

    feed(block): 입력 블록을 받아 delay만큼 늦은 출력 블록을 돌려준다.
    key_down(i) / key_up(i): 입력 샘플 번호 i에 키 이벤트.
    """

    def __init__(self, cfg: Config, vad: SpeechDetector | None = None, on_warn=None):
        self.c = cfg
        self.vad = vad
        self.feed_vad = True  # 실시간 모드에선 VAD를 별도 스레드가 먹인다
        self.on_warn = on_warn or (lambda msg: None)
        ms = lambda v: int(v / 1000 * cfg.sr)  # noqa: E731
        self.df_on = cfg.talk_fill == "dfhole" and cfg.mode in ("auto", "holes")
        delay = max(cfg.delay_ms, 100.0) if self.df_on else cfg.delay_ms  # 신경망 조각이 나오기를 기다릴 여유
        self.D, self.down_pre, self.up_pre = ms(delay), ms(cfg.down_pre_ms), ms(cfg.up_pre_ms)
        self.hole, self.hang, self.hold = ms(cfg.hole_ms), ms(cfg.hang_ms), ms(cfg.speech_hold_ms)
        self.ring = np.zeros(self.D + cfg.sr, np.float32)  # 지연선
        self.n_in = 0           # 지금까지 받은 입력 샘플 수
        self.spans = []         # 지울 구간 [시작, 끝) (입력 샘플 번호)
        self.burst_start = None
        self.burst_until = -1
        self.noise_level = 3e-4
        self.rng = np.random.default_rng()
        self.stats = Stats()
        self.lock = threading.Lock()
        self.last_warn = -10**12
        self.ms = ms
        self.offset = ms(cfg.offset_ms)   # 키 시각(입력 샘플 번호)에 더할 보정
        self.stats.offset_ms = cfg.offset_ms
        self.cal_pending = []             # 보정에 쓸 후보 누름(보정 전 샘플 번호)
        self.downs = []                   # 최근 누름(겹침 확인용)
        self.cal_lags = []
        # 말하는 중 구멍(dfhole): 구멍 자리만 신경망 잡음 제거 결과로 바꾼다. 20ms 조각마다 앞 300ms·뒤 40ms를 함께 넣어 계산한다
        self.holes = []
        self.CH, self.LA, self.CTX, self.XF = ms(20), ms(40), ms(250), ms(2.5)
        self.df_buf = np.zeros(len(self.ring), np.float32)
        self.df_ok = np.zeros(len(self.ring), bool)
        self.df_req = set()
        self.df_queue = None      # 실시간에서는 작업 스레드가 계산(start_df_worker), 파일 처리는 그 자리에서 계산
        # 가짜 키: 말없이 칠 때 앞뒤로 다른 키가 없는 내 키 소리 조각(누름 75ms 앞 ~ 뗌 80ms 뒤)을 뗀 시각과 함께 모아 두고,
        # 말하면서 칠 때마다 하나씩 0.11~0.26초 뒤 입력에 섞은 뒤 진짜 키와 똑같은 자리에 구멍을 낸다.
        # 남는 찌꺼기가 같은 키보드 소리라 진짜와 구별되지 않는다. 조각 안에 다른 키 소리가 들어가면 걷히지 않고 새므로 고립된 키만 쓴다
        self.decoy_on = self.df_on and cfg.decoys
        self.snips, self.snip_pending = [], []     # snips: (소리, 누르고 있던 표본 수)
        self.downs_adj = []                         # 최근 누름(실제 소리 위치 기준)
        self.add_buf = np.zeros(len(self.ring), np.float32)
        self.SN_PRE, self.SN_POST = ms(cfg.decoy_pre_ms), ms(cfg.decoy_post_ms)
        if self.df_on:
            import torch
            torch.set_num_threads(1)                 # 오디오 콜백과 CPU를 다투지 않게
            self._df(np.zeros(ms(100), np.float32))  # 모델을 미리 올려 둔다

    def _df(self, x):
        import defense_ops as DO
        return DO.deepfilter(x, self.c.sr)

    def start_df_worker(self):
        self.df_queue = queue.Queue()

        def work():  # 밀린 조각은 이어진 것끼리 묶어 한 번에 계산한다(앞뒤 문맥을 한 번만 넣으므로 빠름)
            while True:
                cs = [self.df_queue.get()]
                while not self.df_queue.empty():
                    cs.append(self.df_queue.get_nowait())
                if None in cs:
                    return
                cs.sort()
                run = [cs[0]]
                for c in cs[1:] + [None]:
                    if c is not None and c - run[-1] <= self.CH:
                        run.append(c)
                        continue
                    self._df_compute(run[0], run[-1])
                    if c is not None:
                        run = [c]
        threading.Thread(target=work, daemon=True).start()

    def stop_df_worker(self):
        if self.df_queue is not None:
            self.df_queue.put(None)

    def _df_compute(self, c, c_last=None):
        """조각 c부터 c_last까지(20ms씩) 신경망 잡음 제거. 앞 문맥 CTX, 뒤 여유 LA를 붙여 한 번에 계산한다."""
        c_last = c if c_last is None else c_last
        L = len(self.ring)
        lo = max(c - self.CTX, self.n_in - L + self.D + 1, 0)
        hi = c_last + self.CH + self.LA
        if lo >= c:
            return
        z = self._df(self.ring[np.arange(lo, hi) % L])
        idx = np.arange(c, c_last + self.CH) % L
        self.df_buf[idx] = z[c - lo:c_last + self.CH - lo]
        self.df_ok[idx] = True

    def _df_schedule(self, n_avail, out_start):
        with self.lock:
            hs = list(self.holes)
        for a, b in hs:
            c = (max(a, out_start) // self.CH) * self.CH
            while c < b:
                if c not in self.df_req and c + self.CH + self.LA <= n_avail:
                    self.df_req.add(c)
                    if self.df_queue is None:
                        self._df_compute(c)
                    else:
                        self.df_queue.put(c)
                c += self.CH
        if len(self.df_req) > 512:
            self.df_req = {c for c in self.df_req if c > out_start - self.c.sr}

    def _quiet(self, i):
        return self.vad is None or i - self.vad.last_speech >= self.hold

    def _calibrate(self, upto):
        """말 없을 때 친 키의 실제 소리 시작을 입력에서 찾아, 키 시각과의 어긋남을 맞춘다.

        운영체제 키 시각을 녹음 샘플 위치로 바꿀 때 오디오 장치가 알려 주는 지연을 쓰는데, 이 값이 장치마다 틀릴 수 있다
        (맥북 내장 마이크 48kHz 실측: 소리가 약 47ms 늦게 들어옴). 앞뒤로 다른 키가 없는 누름만 쓰고, 최근 25개의 중앙값으로
        키 시각이 소리 시작 10ms 앞에 오게 맞춘다(녹음 실험에서 잰 위치).
        """
        ms, L = self.ms, len(self.ring)
        while self.cal_pending and self.cal_pending[0] + ms(200) <= upto:
            i = self.cal_pending.pop(0)
            a, b = i - ms(60), i + ms(180)
            if a < max(0, upto - L + 1) or any(d != i and -ms(150) < d - i < ms(200) for d in self.downs):
                continue
            x = self.ring[np.arange(a, b) % L].astype(np.float64)
            w = ms(1)
            c = np.concatenate([[0.0], np.cumsum(x * x)])
            env = np.sqrt((c[w:] - c[:-w]) / w)
            p = int(np.argmax(env))
            bg = self.noise_level
            if env[p] < 4 * bg:
                continue
            thr = bg + 0.1 * (env[p] - bg)
            q = p
            while q > 0 and env[q - 1] > thr and p - q < ms(30):
                q -= 1
            self.cal_lags = (self.cal_lags + [a + q - i])[-25:]
            self.stats.cal_n += 1
            if len(self.cal_lags) >= 5:
                self.offset = int(np.clip(np.median(self.cal_lags) - ms(10), -ms(40), ms(150)))
                self.stats.offset_ms = self.offset / self.c.sr * 1000

    def _speaking(self, i):
        if self.c.mode == "holes":
            return True
        if self.c.mode == "mute" or self.vad is None:
            return False
        return i - self.vad.last_speech < self.hold

    def key_down(self, i):
        if self.c.mode == "off":
            return
        with self.lock:
            self.stats.keys += 1
            spk = self._speaking(i)
            self.stats.decisions.append((i, spk))
            self.downs = [d for d in self.downs if d > i - self.c.sr] + [i]
            if self.c.calibrate and self._quiet(i):
                self.cal_pending.append(i)
            i = i + self.offset  # 여기부터는 실제 소리 위치 기준
            self.downs_adj = [d for d in self.downs_adj if d > i - self.c.sr] + [i]
            if spk:
                self.stats.keys_while_speaking += 1
                (self.holes if self.df_on else self.spans).append((i - self.down_pre, i + self.hole))
                if self.decoy_on and self.snips:
                    self._decoy(i)
                if not self.df_on and i - self.last_warn > self.c.sr * 5:  # 잡음으로 채울 때만: 말이 끊겨 들린다
                    self.last_warn = i
                    msg = "말하면서 입력 중: 입력하는 동안 말소리가 조금씩 끊겨 들립니다. 비밀번호는 말을 멈추고 입력하면 가장 안전합니다."
                    self.stats.warnings.append((i / self.c.sr, msg))
                    self.on_warn(msg)
            else:
                if self.decoy_on and len(self.snips) + len(self.snip_pending) < 60:
                    self.snip_pending.append({"d": i, "up": None})
                if self.burst_start is None or i - self.down_pre > self.burst_until:
                    self.burst_start = i - self.down_pre
                self.burst_until = max(self.burst_until, i + self.hang)
                self.spans.append((self.burst_start, self.burst_until))

    def _capture_snips(self, avail, L):
        """뗀 뒤 80ms까지 들어온 조각을 뜬다. 앞 150ms·뗌 뒤 150ms 안에 다른 누름이 있으면 버린다."""
        keep = []
        for sp in self.snip_pending:
            d, up = sp["d"], sp["up"]
            if up is None:
                if avail - d < self.c.sr:          # 뗌을 아직 못 받음(1초 넘으면 버림)
                    keep.append(sp)
                continue
            a, b = d - self.SN_PRE, up + self.SN_POST
            if b > avail:
                keep.append(sp)
                continue
            if a < max(0, avail - L) or any(o != d and d - int(0.15 * self.c.sr) < o < up + int(0.15 * self.c.sr) for o in self.downs_adj):
                continue
            x = self.ring[np.arange(a, b) % L].copy()
            f_in, f_out = int(0.005 * self.c.sr), int(0.01 * self.c.sr)
            x[:f_in] *= np.linspace(0, 1, f_in)
            x[-f_out:] *= np.linspace(1, 0, f_out)
            self.snips.append((x, up - d))
        self.snip_pending = keep

    def _decoy(self, i):
        """가짜 키 하나: 조각을 앞으로 들어올 입력 자리에 더하고 진짜 키처럼 누름·뗌 구멍을 낸다(lock 안에서 부름)."""
        sn, hold = self.snips[int(self.rng.integers(len(self.snips)))]
        d = i + int(self.rng.uniform(0.11, 0.26) * self.c.sr)
        start = max(d - self.SN_PRE, self.n_in + self.CH)   # 아직 안 들어온 자리에만 더할 수 있다
        d = start + self.SN_PRE
        L = len(self.ring)
        self.add_buf[np.arange(start, start + len(sn)) % L] += sn
        up = d + hold                                        # 그 조각을 칠 때 실제로 누르고 있던 시간
        self.holes.append((d - self.down_pre, d + self.hole))
        self.holes.append((up - self.up_pre, up - self.up_pre + self.hole))
        self.stats.decoys += 1

    def key_up(self, i):
        if self.c.mode == "off":
            return
        with self.lock:
            spk = self._speaking(i)
            i = i + self.offset
            if spk:
                a = i - self.up_pre
                (self.holes if self.df_on else self.spans).append((a, a + self.hole))
            else:
                for sp in reversed(self.snip_pending):  # 조각으로 뜰 누름의 뗀 시각
                    if sp["up"] is None and sp["d"] < i < sp["d"] + int(0.6 * self.c.sr):
                        sp["up"] = i
                        break
                if self.burst_start is None:
                    self.burst_start = i - self.up_pre
                self.burst_until = max(self.burst_until, i + self.hang)
                self.spans.append((self.burst_start, self.burst_until))

    def feed(self, x):
        x = np.asarray(x, np.float32)
        n = len(x)
        if self.vad is not None and self.feed_vad:
            self.vad.feed(x)
        # 채울 잡음 크기 = 방 배경 크기. 키를 치거나 말하는 블록은 빼고, 조용한 블록에서만 따라간다
        # (올라갈 땐 천천히, 내려갈 땐 빨리: 잠깐 큰 소리에 끌려가지 않게)
        r = float(np.sqrt(np.mean(x ** 2)) + 1e-9)
        with self.lock:
            busy = any(a < self.n_in + n and b > self.n_in for a, b in self.spans + self.holes)
        speaking = self.vad is not None and self.n_in - self.vad.last_speech < self.hold
        if not busy and not speaking:
            k = 0.002 if r > self.noise_level else 0.05
            self.noise_level += k * (r - self.noise_level)
        # 지연선에 넣고, D만큼 늦은 구간을 꺼낸다
        L = len(self.ring)
        idx = (self.n_in + np.arange(n)) % L
        if self.decoy_on:
            add = self.add_buf[idx]
            if add.any():
                x = x + add
                self.add_buf[idx] = 0
        self.ring[idx] = x
        if self.snip_pending:
            self._capture_snips(self.n_in + n, L)
        self.df_ok[idx] = False                  # 이 자리에 새 소리가 들어왔으니 옛 계산은 무효
        out_start = self.n_in - self.D           # 이번에 내보낼 입력 샘플 번호의 시작
        if self.df_on and self.holes:
            self._df_schedule(self.n_in + n, out_start)
        oidx = (out_start + np.arange(n)) % L
        y = self.ring[oidx].copy()
        if out_start < 0:
            y[: min(-out_start, n)] = 0
        with self.lock:
            keep = []
            for a, b in self.spans:
                lo, hi = max(a, out_start), min(b, out_start + n)
                if hi > lo:
                    y[lo - out_start:hi - out_start] = self.rng.normal(0, self.noise_level, hi - lo)
                    self.stats.muted += hi - lo
                if b > out_start + n:
                    keep.append((a, b))
            self.spans = keep
            keep = []
            for a, b in merge_spans(self.holes):
                lo, hi = max(a, out_start), min(b, out_start + n)
                if hi > lo:
                    pos = np.arange(lo, hi)
                    ok = self.df_ok[pos % L]
                    fill = np.where(ok, self.df_buf[pos % L], self.rng.normal(0, self.noise_level, hi - lo)).astype(np.float32)
                    self.stats.df_miss += int((~ok).sum())   # 계산이 늦은 자리는 잡음(키 소리가 새지 않게)
                    w = np.clip(np.minimum(pos - a, b - 1 - pos) / max(self.XF, 1), 0, 1)  # 구멍 가장자리 2.5ms만 겹쳐 넘어감
                    seg = y[lo - out_start:hi - out_start]
                    y[lo - out_start:hi - out_start] = w * fill + (1 - w) * seg
                    self.stats.muted += hi - lo
                if b > out_start + n:
                    keep.append((a, b))
            self.holes = keep
        if self.c.calibrate and self.cal_pending:
            with self.lock:
                self._calibrate(self.n_in + n)
        self.n_in += n
        self.stats.total += n
        return y


def merge_spans(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def run_file(inp, keys_csv, out, cfg, use_vad=True, block=256, event_latency_ms=0.0):
    """녹음 파일을 실시간과 같은 순서로 처리한다: 블록을 넣다가, 키 이벤트가 '도착한' 블록에서 이벤트를 알린다."""
    import soundfile as sf
    x, sr = sf.read(inp, dtype="float32", always_2d=True)
    x = x[:, 0]
    cfg.sr = sr
    vad = SpeechDetector(sr) if use_vad and cfg.mode == "auto" else None
    g = Guard(cfg, vad)
    ev = []
    for r in csv.DictReader(open(keys_csv)):
        td = float(r.get("t_down", r.get("t")))
        ev.append((int(td * sr), "down"))
        if r.get("t_up"):
            ev.append((int(float(r["t_up"]) * sr), "up"))
    lat = int(event_latency_ms / 1000 * sr)
    ev.sort()
    outs, k = [], 0
    for s in range(0, len(x), block):
        while k < len(ev) and ev[k][0] + lat < s + block:  # 이 블록이 들어올 때까지 도착한 이벤트
            (g.key_down if ev[k][1] == "down" else g.key_up)(ev[k][0])
            k += 1
        outs.append(g.feed(x[s:s + block]))
    outs.append(g.feed(np.zeros(g.D, np.float32)))
    y = np.concatenate(outs)[g.D:g.D + len(x)]
    sf.write(out, y, sr, subtype="FLOAT")
    return g.stats


def state_path():
    return Path(os.environ.get("KEYGUARD_STATE", Path.home() / ".keyguard.json"))


def load_state():
    """마이크별로 잰 키 시각 보정(ms). 다음 실행은 이 값으로 시작한다."""
    try:
        return json.loads(state_path().read_text())
    except Exception:
        return {}


def save_state(state):
    try:
        state_path().write_text(json.dumps(state, ensure_ascii=False, indent=2))
    except OSError:
        pass


def save_session(out_dir, rec, sr, D, stats, cfg, devices):
    """실시간 시험 기록 저장: 마이크 원본(raw.wav), 내보낸 소리(guarded.wav, 지연을 빼서 원본과 시각을 맞춤), 키 기록(keys.csv)."""
    import soundfile as sf
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = np.concatenate(rec["raw"]) if rec["raw"] else np.zeros(0, np.float32)
    out = np.concatenate(rec["out"])[D:] if rec["out"] else np.zeros(0, np.float32)
    n = min(len(raw), len(out))
    sf.write(out_dir / "raw.wav", raw[:n], sr, subtype="FLOAT")
    sf.write(out_dir / "guarded.wav", out[:n], sr, subtype="FLOAT")
    rows, open_ = [], {}
    for kind, idx, name, spk in rec["ev"]:  # 같은 키의 누름·뗌을 짝짓는다
        if kind == "down":
            open_[name] = len(rows)
            rows.append([name, idx / sr, "", spk])
        elif name in open_:
            rows[open_.pop(name)][2] = idx / sr
    with open(out_dir / "keys.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "t_down", "t_up", "speaking"])
        w.writerows(rows)
    meta = {"sr": sr, "seconds": n / sr, "mode": cfg.mode, "delay_ms": cfg.delay_ms, "hole_ms": cfg.hole_ms,
            "hang_ms": cfg.hang_ms, "xruns": rec["xruns"], "keys": stats.keys,
            "keys_while_speaking": stats.keys_while_speaking, "warnings": len(stats.warnings), "devices": devices,
            "offset_ms": round(stats.offset_ms, 1), "cal_n": stats.cal_n, "xrun_at": rec.get("xrun_at", []),
            "talk_fill": cfg.talk_fill, "df_miss": int(getattr(stats, "df_miss", 0)), "decoys": int(getattr(stats, "decoys", 0))}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    return out_dir


def run_live(cfg, in_device=None, out_device=None, block=256, save=None):
    import sounddevice as sd
    from pynput import keyboard

    out_dev = None
    if out_device:
        cands = [i for i, d in enumerate(sd.query_devices()) if out_device.lower() in d["name"].lower() and d["max_output_channels"] > 0]
        if not cands:
            sys.exit(f"출력 장치 '{out_device}'를 찾지 못했습니다. 가상 오디오 장치(맥 BlackHole, 윈도우 VB-CABLE)를 설치했는지 확인하세요.")
        out_dev = cands[0]
    in_dev = None
    if in_device:
        cands = [i for i, d in enumerate(sd.query_devices()) if in_device.lower() in d["name"].lower() and d["max_input_channels"] > 0]
        in_dev = cands[0] if cands else None
    in_idx = in_dev if in_dev is not None else sd.default.device[0]
    sr = int(sd.query_devices(in_idx)["default_samplerate"])
    try:  # 화상회의 앱 표준인 48kHz를 먼저 쓴다(맥북 마이크 기본값은 96kHz라 그대로 두면 가상 마이크까지 96kHz로 바뀜)
        sd.check_input_settings(device=in_idx, samplerate=48000, channels=1, dtype="float32")
        if out_dev is not None:
            sd.check_output_settings(device=out_dev, samplerate=48000, channels=1, dtype="float32")
        sr = 48000
    except Exception:
        pass
    cfg.sr = sr
    vad = SpeechDetector(sr) if cfg.mode == "auto" else None
    g = Guard(cfg, vad, on_warn=lambda m: print(f"\n[경고] {m}", flush=True))
    g.feed_vad = False
    vq = queue.Queue(maxsize=200)
    anchors = [(0.0, 0)]
    pending = queue.Queue()
    rec = {"raw": [], "out": [], "ev": [], "xruns": 0, "xrun_at": []} if save else None

    def vad_worker():  # VAD는 오디오 콜백 밖에서 돌린다(콜백이 밀리면 소리가 끊김)
        while True:
            blk = vq.get()
            if blk is None:
                return
            vad.feed(blk)

    if vad is not None:
        threading.Thread(target=vad_worker, daemon=True).start()
    if g.df_on:
        g.start_df_worker()

    def cb(indata, outdata, frames, t, status):
        anchors[-1] = (t.inputBufferAdcTime, g.n_in)
        while not pending.empty():
            kind, st, name = pending.get_nowait()
            idx = int(anchors[-1][1] + (st - anchors[-1][0]) * sr)
            (g.key_down if kind == "down" else g.key_up)(idx)
            if rec is not None:  # 누름이면 그때 '말하는 중'으로 판정했는지도 남긴다
                d = g.stats.decisions
                spk = int(d[-1][1]) if kind == "down" and d and d[-1][0] == idx else ""
                rec["ev"].append((kind, idx, name, spk))
        x = indata[:, 0].copy()
        if vad is not None:
            try:
                vq.put_nowait(x)
            except queue.Full:
                pass
        y = g.feed(x)
        outdata[:] = y[:, None]
        if rec is not None:
            rec["raw"].append(x)
            rec["out"].append(y)
            if status and (status.input_overflow or status.input_underflow or status.output_underflow
                           or status.output_overflow):  # 소리 끊김(시작할 때 붙는 priming 표시는 빼고)
                rec["xruns"] += 1
                rec["xrun_at"].append(round(g.n_in / sr, 2))

    stream = sd.Stream(samplerate=sr, blocksize=block, channels=(1, 1), dtype="float32",
                       device=(in_dev, out_dev), callback=cb, latency="low")
    held = set()

    def on_press(k):
        name = str(k)
        if name in held:  # 꾹 누를 때 반복 입력 무시
            return
        held.add(name)
        pending.put(("down", stream.time, name))

    def on_release(k):
        name = str(k)
        held.discard(name)
        pending.put(("up", stream.time, name))

    devices = {"in": sd.query_devices(stream.device[0])["name"], "out": sd.query_devices(stream.device[1])["name"]}
    state, state_key = load_state(), f"{devices['in']}@{sr}"
    if cfg.calibrate and state_key in state:  # 이 마이크에서 지난번에 잰 보정으로 시작
        g.offset = g.ms(state[state_key])
        g.stats.offset_ms = state[state_key]
    print(f"KeyGuard 실행 중  입력: {devices['in']}  →  출력: {devices['out']}")
    print(f"모드 {cfg.mode}, 지연 {cfg.delay_ms:.0f}ms. 회의 앱의 마이크를 출력 장치로 고르세요. Ctrl+C로 종료.")
    with stream, keyboard.Listener(on_press=on_press, on_release=on_release):
        try:
            while True:
                time.sleep(1)
                s = g.stats
                sys.stdout.write(f"\r키 {s.keys}타 (말하면서 {s.keys_while_speaking}타)  지운 비율 {s.muted / max(s.total, 1) * 100:.1f}%"
                                 f"  키 시각 보정 {s.offset_ms:+.0f}ms   ")
                sys.stdout.flush()
        except KeyboardInterrupt:
            print("\n종료")
    vq.put(None)
    g.stop_df_worker()
    if g.stats.cal_n >= 5:
        state[state_key] = round(g.stats.offset_ms, 1)
        save_state(state)
    if rec is not None:
        d = save_session(save, rec, sr, g.D, g.stats, cfg, devices)
        print(f"저장: {d}  (raw.wav, guarded.wav, keys.csv, meta.json)  확인: python src/live_check.py {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["live", "file"]:
        p = sub.add_parser(name)
        p.add_argument("--mode", default="auto", choices=["auto", "mute", "holes", "off"])
        p.add_argument("--delay", type=float, default=60.0, help="출력 지연(ms)")
        p.add_argument("--hole", type=float, default=80.0, help="말하는 중 모드 구멍 길이(ms)")
        p.add_argument("--hang", type=float, default=250.0, help="말 없을 때 모드: 마지막 키 뒤 더 지우는 시간(ms)")
        p.add_argument("--talk-fill", default="dfhole", choices=["dfhole", "noise"],
                       help="말하는 중 구멍 채우기: dfhole(키 소리만 걷고 말은 남김) | noise(잡음)")
        p.add_argument("--decoys", action="store_true", help="리듬 숨기기: 내 키 소리로 가짜 키를 섞고 똑같이 걷어 냄")
        if name == "live":
            p.add_argument("--in-device", default=None, help="입력 장치 이름 일부(기본: 시스템 마이크)")
            p.add_argument("--out-device", default=None, help="출력 장치 이름 일부(가상 마이크)")
            p.add_argument("--save", type=Path, default=None, help="시험용: 마이크 원본·내보낸 소리·키 기록을 이 폴더에 저장")
        else:
            p.add_argument("input", type=Path)
            p.add_argument("keys", type=Path)
            p.add_argument("output", type=Path)
            p.add_argument("--latency", type=float, default=10.0, help="키 이벤트 도착 지연 흉내(ms)")
    a = ap.parse_args()
    cfg = Config(delay_ms=a.delay, hole_ms=a.hole, hang_ms=a.hang, mode=a.mode, talk_fill=a.talk_fill, decoys=a.decoys)
    if a.cmd == "live":
        run_live(cfg, a.in_device, a.out_device, save=a.save)
    else:
        s = run_file(a.input, a.keys, a.output, cfg, event_latency_ms=a.latency)
        print(f"{a.output}: 키 {s.keys}타 (말하면서 {s.keys_while_speaking}타), 지운 비율 {s.muted / max(s.total, 1) * 100:.1f}%, 경고 {len(s.warnings)}번")


if __name__ == "__main__":
    main()
