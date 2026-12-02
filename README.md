# KeyGuard

화상회의 오디오 스트림으로 유출되는 키보드 타건음의 음향 부채널 공격을 재현하고, 운영체제(OS) 키 이벤트 동기화로 이를 실시간 차단하는 오디오 방어 시스템입니다.  
제28회 컴퓨터소프트웨어학과 학술제(CODE ON STAGE) 출품작.

![보안성-음성 품질 트레이드오프](docs/tradeoff.png)

- 발표자료 (단일 오프라인 HTML, 영상 내장): [`docs/index.html`](docs/index.html)
- 백업 PDF: [`docs/KeyGuard_발표.pdf`](docs/KeyGuard_발표.pdf)
- PPT (화면 그대로, 발표자 노트·시연 영상 포함): [`docs/KeyGuard_발표.pptx`](docs/KeyGuard_발표.pptx)
- 시연 영상: [`docs/demo.mp4`](docs/demo.mp4)

## 핵심 요약

- **공격 재현**: 자체 녹음한 MacBook Pro (M5 Pro) 900타 데이터셋에서 Log-Mel 스펙트로그램 기반 CNN이 36개 키를 **92.2%** 정확도로 분류합니다 (Top-5 **99.3%**, 무작위 추측 2.8%).
- **OS 이벤트 기반 방어**: 오디오에서 타건을 추정하지 않고 OS가 제공하는 Key-down / Key-up 타임스탬프로 해당 구간만 처리해 가상 마이크로 송출합니다. 비발화 구간에서 방어 출력을 재학습한 Adaptive 공격자 정확도를 **5.4%**까지 낮춥니다.
- **발화 중 음성 보존**: 발화 중에는 Key-down / Key-up 80ms 창 안에서만 선택적으로 DeepFilterNet3를 적용해 타건음만 제거하고 음성은 보존합니다. End-to-End 평가 기준 Adaptive 공격 **2.8%**, 음성 명료도 ESTOI **0.84 → 0.78**를 유지합니다 (초기 잡음 채움 방식은 초당 4타 조건에서 ESTOI 0.28까지 하락).
- **타이핑 리듬 은닉 (`--decoys`, 선택 옵션)**: 비발화 시 수집한 본인 타건음을 발화 중 가짜 키로 주입한 뒤 실제 키와 동일하게 제거합니다. 진위 판별 CNN 정확도를 **49%**(50% = 판별 불가)까지 낮추지만, ESTOI가 0.78 → 0.72로 소폭 감소하므로 기본값은 비활성화되어 있습니다.

## 실험 결과

문서 내 모든 수치는 `results/*.json`에서 `docs/build_docs.py`가 자동으로 읽어 생성합니다.

### 1. 음향 부채널 공격 재현

| 평가 조건 | Top-1 정확도 |
|---|---:|
| 자체 녹음 M5 Pro 900타 (단일 세션 무작위 녹음, 5-Fold CV) | **92.2%** |
| 공개 데이터셋 (Harrison et al., 2023, M1 Pro) Zoom / Phone | 99.2% / 99.7% |
| 동일 기기 · 녹음 경로 변경 (Phone → Zoom / Zoom → Phone) | 6.1% / 7.0% |
| 이기종 모델 간 전이 (M1 Pro → M5 Pro / M5 Pro → M1 Pro) | 4.7% / 4.8% |
| 무작위 추측 기준선 (1/36) | 2.8% |

동일 기종·동일 녹음 경로에서는 높은 정확도로 키 입력을 복원하지만, 기기나 오디오 경로가 달라지면 일반화 성능이 급감합니다. 다만 MacBook처럼 모델 SKU가 적은 환경에서는 공격자가 동일 기종으로 사전 학습셋을 구축하기 쉽습니다.

**공개 데이터셋의 Session Leakage 진단.** Harrison 공개 데이터셋은 키별로 녹음 세션이 분리되어 있어, 타건음을 제외하고 직전 배경 소음 50ms만 입력해도 23%가 분류되는 누설이 존재했습니다. 모든 샘플에 배경의 10배 크기 균일 잡음을 추가해(`src/equalize.py`) 배경 단독 분류율을 6.6%로 평준화한 뒤에도 타건음 분류율은 98.4%로 유지되었습니다. 자체 M5 Pro 녹음은 36개 키를 무작위 순서로 단일 세션 녹음해 배경 단독 분류율을 5.0%로 억제했습니다.

### 2. 기존 방어 vs. OS 이벤트 동기화

실측 결과 `pynput` 키 이벤트는 실제 오디오 시작점(1ms 포락선이 배경 대비 피크의 5%를 넘는 지점)보다 중앙값 **9.8ms** 먼저 도착합니다 (10–90% 구간: -14.5~-4.7ms, 최악 지연 +15.6ms). KeyGuard는 Key-down 30ms 이전부터 보호 구간을 잡아 이벤트 지연을 완전히 흡수합니다.

방어 성능은 반드시 방어 출력으로 재학습한 **Adaptive 공격자** 기준으로 평가해야 합니다.

| 방어 기법 (M5 Pro, 3-Fold CV · 80 epochs) | Naive 공격자 | Adaptive 공격자 |
|---|---:|---:|
| 방어 없음 (Baseline) | 85.7% | 85.7% |
| Key-down 40ms 마스킹 (Ducking 유사) | 37.2% | 59.0% |
| DeepFilterNet3 전 구간 적용 | 3.7% | 25.9% |
| Key-down / Key-up 각 80ms 마스킹 (비발화 최악 조건) | 3.7% | 7.3% |
| 타건 버스트 전체 배경 치환 (비발화 모드) | **2.8%** | **2.8%** |

신경망 노이즈 제거를 비발화 타건음에 단독 적용하면 Naive 공격은 막지만 Adaptive 공격자는 잔여 흔적으로 25.9%를 복원합니다. 반면 Key-down과 Key-up을 각각 80ms씩 마스킹하면 평균 키 유지 시간(77ms)과 겹쳐 타건음을 대부분 커버합니다.

**이중 모드 및 VAD 선택.** 비발화 구간에서는 타건 버스트 전체를 배경 소음으로 치환하고, 발화 중에는 Key-down/up 80ms 창 안에서만 선택적으로 DeepFilterNet3를 적용합니다. 모드 전환에는 Silero VAD를 사용했습니다 (타건음 단독 비발화 판정 100%, 발화+타건 판정 100%). `webrtcvad`는 타건음을 음성으로 오인해 비발화 판정 0%를 기록해 배제했습니다.

### 3. 발화 중 음성 보존: 마스킹 구간 복원 전략 비교

동일한 마스킹 구간(Key-down `-5~+80ms`, Key-up `-15~+65ms`)에 채우기 방식만 달리해 비교했습니다(`src/fill_compare.py`). 발화 40건에 키 10타(초당 약 4타, 타건 피크 = 발화 RMS의 2배)를 합성해 ESTOI·DNSMOS·PLCMOS를 측정했고, 공격 평가는 900타를 각각 1.2초 발화 중앙에 합성한 뒤 3-Fold Adaptive 재학습으로 수행했습니다.

| 복원 전략 | ESTOI | DNSMOS | PLCMOS | Adaptive 공격 |
|---|---:|---:|---:|---:|
| 방어 없음 | 0.71 | 1.90 | 2.97 | 25.6% |
| 배경 잡음 채움 (초기 v1) | 0.28 | 1.75 | 2.50 | 6.1% |
| 앞 음성 이어 붙이기 (PLC) | 0.30 | 1.92 | 2.48 | 3.2% |
| **타건 구간 선택적 DeepFilterNet (KeyGuard)** | **0.77** | **2.64** | **3.11** | **4.0%** |
| 전 구간 DeepFilterNet (비교군) | 0.83 | 3.09 | 4.26 | 2.7% |

비발화 조건에서는 DeepFilterNet3 잔여 흔적이 25.9%까지 복원되었지만, 발화 중에는 음성이 잔여 흔적을 마스킹해 Adaptive 공격률이 4.0%로 잡음 채움(6.1%)과 동등한 수준으로 떨어집니다. 발화 음량을 낮춘 최악 조건(타건 피크 = 발화 RMS의 8배)에서도 방어 없음 59.4% → 선택적 DeepFilterNet 5.8%(잡음 채움 9.0%, ESTOI 0.19 → 0.52)를 기록했다. VoIP 패킷 손실 은닉(PLC)은 빠른 연타 시 구간 절반 가까이를 메워야 해 음질 개선 효과가 없었고, HPSS(타격음 성분 분리) 추가는 오히려 음질을 손상시켰습니다(`dfhpss`, ESTOI 0.55).

**타이핑 리듬 은닉 (`--decoys`).** 키 문자를 알 수 없더라도 타건 시점이 드러나면 리듬 정보가 유출됩니다. 처리된 오디오에서 타건 위치 0.3초와 임의 구간 0.3초를 구분하는 CNN(`src/rhythm_check.py`)은 방어 없음 100%, 잡음 채움 100%, 선택적 DeepFilterNet 100%로 모두 타건 시점을 탐지했습니다. `--decoys` 옵션을 켜면 비발화 구간에서 수집한 고립 타건음(실제 Key-up 시각 포함)을 발화 중 무작위 시점에 가짜 키로 삽입하고 실제 키와 동일하게 제거합니다. 이 경우 진위 판별 정확도는 **49%**(동전 던지기 수준)로 떨어지며, End-to-End 기준 발화 중 공격은 2.8% → 2.5%, ESTOI는 0.78 → 0.72가 됩니다.

**실시간 아키텍처 및 부하 테스트.** 워커 스레드가 20ms 청크에 전후 컨텍스트(앞 250ms, 뒤 40ms)를 붙여 DeepFilterNet을 비동기 실행하며, 100ms 출력 버퍼 내에서 완료되지 않은 구간은 잡음으로 폴백해 타건음 유출을 방지합니다. MacBook 마이크 → BlackHole 경로에 초당 5타를 주입한 부하 테스트(`src/live_stress.py`, 29초 · 129타 · 발화 중 98타 · Decoy 98타 활성)에서 Deadline miss **0건**, 버퍼 언더런(xrun) **0회**를 기록했습니다.

### 4. End-to-End 파이프라인 평가

자체 녹음한 17분·900타 연속 오디오에 1분 단위로 LibriSpeech 발화를 교차 합성하고, 이벤트 지연 +10ms 조건에서 `src/guard.py`를 그대로 통과시킨 뒤 Adaptive 공격자로 평가했습니다.

- **비발화 구간**: 방어 없음 76.7% → KeyGuard **5.4%**
- **발화 중 구간 (433타)**: 방어 없음 40.2% → KeyGuard **2.8%**
- **VAD 모드 판정 정확도**: **96.1%** · **ESTOI** (1분 발화 전체, 약 1타/초): 0.84 → **0.78**

타건 피크 대비 발화 RMS 비율을 달리한 민감도 평가 (발화 중 구간, 방어 없음 → KeyGuard):

| 타건 / 발화 음량 비율 | Adaptive 공격 (전 → 후) | ESTOI (전 → 후) |
|---|---:|---:|
| 2× (일반 통화) | 40.2% → **2.8%** | 0.84 → 0.78 |
| 4× (작은 목소리) | 51.5% → **6.5%** | 0.74 → 0.64 |
| 8× (극단적 타건음) | 68.4% → **6.9%** | 0.60 → 0.51 |

세 조건 모두 비발화 구간은 4.1~5.4%, 발화 중 구간은 한 자릿수 공격률을 유지했습니다.

### 5. 실기기 가상 마이크 검증 및 자동 보정

MacBook 내장 마이크 → KeyGuard → BlackHole 실시간 경로에서 두 차례 실기기 테스트를 수행했습니다(`src/live_test.py`, 비발화 5문장 + 발화 5문장 입력).

- **1차 (보정 없음, 90초 292타 · 발화 중 128타)**: PortAudio 보고 지연과 실제 오디오 도달 시각 사이에 **47ms**의 오차가 발생해 발화 중 Key-down 91.3%, Key-up 80.6%만 제거됨 (판정 기준: ≥ 12dB 감쇠).
- **자동 보정 구현 및 리플레이 검증**: 비발화 단독 타건음으로 장치 지연 오차를 자동 추정해 보정하도록 개선했습니다. 1차 녹음 리플레이(`src/live_replay.py`)에서 +39ms를 자동 추정해 Key-down 100.0%, Key-up 100.0%를 제거했습니다.
- **2차 (자동 보정 활성, 82초 297타 · 발화 중 133타, 잡음 채움 시점 측정)**: 24타 만에 +39ms를 보정해 전체 Key-down **100.0%** (발화 중 **100.0%**), Key-up **99.6%**를 제거했습니다 (실행 중 xrun 1회).

추정된 보정값은 마이크 장치별로 `~/.keyguard.json`에 캐싱되어 다음 실행부터 즉시 적용됩니다.

## 실행 방법

`물리 마이크 → KeyGuard → 가상 마이크 → 화상회의 앱(가상 마이크 선택)` 구조로 동작합니다.

```bash
# 실시간 KeyGuard 실행 의존성: requirements-guard.txt (DeepFilterNet3 포함)
# macOS: BlackHole 2ch 설치 (brew install --cask blackhole-2ch), 터미널에 마이크·입력 모니터링 권한 부여
.venv/bin/python src/guard.py live --out-device "BlackHole"

# Windows: VB-CABLE 설치 (vb-audio.com/Cable)
.venv\Scripts\python src\guard.py live --out-device "CABLE Input"

# 녹음 파일 오프라인 처리
.venv/bin/python src/guard.py file input.wav input.keys.csv output.wav
```

실기기 검증 도구(`live_test.py`)를 실행하면 화면에 제시되는 10개 문장(비발화 5개 + 발화 5개)을 입력하는 동안 원본·출력 오디오와 키 로그를 기록하고, 타건별 감쇠량·지연 오차·xrun을 자동 판정합니다.

```bash
.venv/bin/python src/live_test.py
```

주요 옵션: `--mode auto|mute|holes|off`, `--talk-fill dfhole|noise` (기본 `dfhole`), `--decoys` (리듬 은닉 활성화), `--hole 80`, `--hang 250`, `--delay 60` (`dfhole` 사용 시 최소 100ms).

## 실험 재현 및 디렉터리 구성

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

# 1. 공개 데이터셋 전처리
git clone https://github.com/JBFH-Dev/Keystroke-Datasets data/harrison
.venv/bin/python -I src/segment.py data/harrison/MBPWavs data/processed/phone.npz --skip 0
.venv/bin/python -I src/segment.py data/harrison/Zoom data/processed/zoom.npz

# 2. 자체 키보드 녹음 (macOS / Windows 공통)
.venv/bin/python -I src/record.py data/mine/my_mac --reps 25
.venv/bin/python -I src/segment_logged.py data/mine/my_mac data/processed/mine.npz

# 3. 공격·방어 및 End-to-End 평가
.venv/bin/python -I src/train.py data/processed/mine.npz
.venv/bin/python -I src/tradeoff_attack.py data/processed/mine.npz --out results/tradeoff_attack_mine.json
.venv/bin/python -I src/tradeoff_speech.py --keys data/processed/mine.npz --out results/tradeoff_speech_mine.json
.venv/bin/python -I src/e2e_eval.py data/mine/my_mac --out results/e2e_mine.json
```

발화 합성 데이터: [LibriSpeech dev-clean-2](https://www.openslr.org/31/)를 `data/speech/`에 압축 해제합니다.

| 경로 | 역할 |
|---|---|
| `src/record.py` | 크로스 플랫폼 타건음 수집기 (오디오 + Key-down/up 타임스탬프) |
| `src/segment.py`, `segment_logged.py` | 공개셋 / 자체 녹음 키 윈도우 분할 |
| `src/train.py` | Log-Mel 스펙트로그램 + CNN 학습 및 교차검증 |
| `src/equalize.py` | 공개 데이터셋 배경 소음 평준화 (Session Leakage 제거) |
| `src/defense_ops.py`, `defend*.py`, `tradeoff_*.py` | 방어 연산 및 보안성-음질 트레이드오프 실험 |
| `src/vad_check.py`, `decoy_holes.py` | Silero vs. WebRTC VAD 비교, 초기 가짜 구멍 실험 |
| `src/fill_compare.py`, `rhythm_check.py` | 발화 중 복원 전략 비교 (ESTOI/DNSMOS/PLCMOS/공격), 리듬 은닉 검증 |
| `src/guard.py`, `live_*.py` | KeyGuard 실시간·오프라인 엔진 및 실기기 검증·리플레이·부하 테스트 |
| `src/e2e_eval.py`, `lag_stats.py` | End-to-End 파이프라인 검증 및 OS 이벤트-오디오 시차 통계 |
| `src/demo_video.py`, `plot_tradeoff.py` | 시연 영상 렌더링 및 트레이드오프 그래프 생성 |
| `tests/` | 처리기·자동 보정·실시간 연결 단위 테스트 (`pytest -q tests`) |
| `docs/` | 발표자료 템플릿·빌더(`build_docs.py`), 단일 HTML(`←→` 이동, `N` 발표자 노트, `F` 전체화면), 백업 PDF |

## 해결한 한계와 향후 과제

**해결 완료:**
- 발화 중 음성 단절 → 타건 구간 선택적 DeepFilterNet 도입 (초당 4타 ESTOI 0.28 → 0.77, End-to-End 0.84 → 0.78)
- 타이핑 리듬 노출 → `--decoys` 실타건음 기반 Decoy 주입 (진위 판별률 49%, 선택 옵션)
- 실기기 오디오 입력 지연 오차 (47ms) → 비발화 타건 기반 자동 보정 (Key-up 제거율 80.6% → 99.6%)

**향후 과제:**
- Windows 노트북 및 기계식 키보드 데이터셋으로 평가 범위 확장
- 동일 가상 마이크 실시간 경로에서 Apple Voice Isolation 및 Zoom 내장 소음 억제와 1:1 직접 비교
- 본 시스템은 화상회의 원격 오디오 수신자 공격을 대상으로 하며, 근접 물리 녹음(옆자리 스마트폰 등)은 범위 외입니다.

## 참고 문헌 및 데이터

- Harrison, Toreini, Mehrnezhad, *"A Practical Deep Learning-Based Acoustic Side Channel Attack on Keyboards"*, IEEE EuroS&PW 2023. Dataset: [JBFH-Dev/Keystroke-Datasets](https://github.com/JBFH-Dev/Keystroke-Datasets) (MIT)
- LibriSpeech (CC BY 4.0), Silero VAD, DeepFilterNet3

원본 녹음 및 전처리 데이터(`data/`)와 개인 음성이 포함된 실기기 로그(`results/live_*/`)는 저장소에서 제외했습니다.
