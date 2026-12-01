# KeyGuard

화상회의로 새는 키보드 소리를 지우는 방어 프로그램과, 그 소리로 누른 키를 맞히는 공격 모델.
제28회 컴퓨터소프트웨어학과 학술제(CODE ON STAGE) 출품작.

![방어 맞바꿈 그래프](docs/tradeoff.png)

## 한 줄 요약

- **공격**: 직접 녹음한 MacBook Pro(M5 Pro) 키보드 900타로 학습한 CNN이 소리만 듣고 키 36개 중 정답을 **{{M5_CV}}%** 맞힌다(상위 5개 후보 안 {{M5_TOP5}}%).
- **방어**: 운영체제가 아는 키 누름·뗌 시각으로 그 구간 소리를 지워 가상 마이크로 넘긴다. 말이 없을 때는 방어를 아는 공격자도 **{{E2E_SIL_ADAPT}}%**(찍기 2.8%)까지 떨어진다.
- **한계**: 말하면서 칠 때는 말소리를 살리려고 덜 지워서 **{{E2E_SP_ADAPT}}%**가 남는다. 이때는 경고를 띄운다.

## 결과

모든 숫자는 `results/*.json`에서 `docs/build_docs.py`가 읽어 채운다.

### 공격

| 조건 | 키 맞힘 |
|---|---|
| 직접 녹음 M5 Pro 900타, 키를 섞어 한 번에 녹음, 5겹 교차검증 | {{M5_CV}}% |
| 공개 데이터(Harrison 외 2023, 16인치 M1 Pro) 줌 녹음 / 폰 녹음 | {{ZOOM_CV}}% / {{PHONE_CV}}% |
| 녹음 경로만 바뀜: 폰 → 줌 / 줌 → 폰 | {{P2Z}}% / {{Z2P}}% |
| 다른 맥북: 공개 데이터 → M5 Pro / M5 Pro → 공개 데이터 | {{Z2M}}% / {{M2Z}}% |
| 찍어서 맞힘 | 2.8% |

같은 기종·같은 녹음 경로면 거의 다 맞히고, 기기나 경로가 바뀌면 무너진다. 실제 공격자는 피해자와 같은 기종으로 학습해야 하는데, 맥북은 기종이 적어 이 조건을 맞추기 쉽다.

**공개 데이터셋의 배경 누설.** 공개 데이터는 키마다 따로 녹음해서, 키 소리를 지우고 직전 배경 50ms만 남겨도 {{ZOOM_BG}}%를 맞힌다. 모든 창에 배경의 10배 크기 잡음을 깔아(`src/equalize.py`) 배경만으로는 {{EQ_BG}}%로 떨어뜨린 뒤에도 키 소리로 {{EQ_CV}}%를 맞혔다. 직접 녹음은 36개 키를 섞어 한 번에 녹음해 배경만으로 {{M5_BG}}%다.

### 방어

키 이벤트(pynput)와 실제 소리 시작의 차이는 중앙값 {{LAG}}ms(10–90%: {{LAG10}}~{{LAG90}}ms)다. 방어하는 쪽은 소리를 추측할 필요 없이 언제 눌렀는지 안다.

방어는 반드시 **방어를 아는 공격자**(지워진 소리로 다시 학습)로 잰다. 모르는 공격자는 쉽게 속는다.

| 방어 (직접 녹음 M5 Pro) | 모르는 공격자 | 아는 공격자 |
|---|---|---|
| 누름 40ms만 지움 | {{H40_NAIVE}}% | {{H40_ADAPT}}% |
| 신경망 잡음 제거(DeepFilterNet3) | {{DF_NAIVE}}% | {{DF_ADAPT}}% |
| 누름·뗌 80ms씩 지움(말하는 중 모드) | — | {{H80_ADAPT}}% |
| 타이핑 동안 통째로(말 없을 때 모드) | — | {{BURST_ADAPT}}% |

신경망 잡음 제거는 말을 오히려 더 잘 들리게 하지만, 다시 학습한 공격자는 남은 흔적으로 키를 맞힌다. 위 그래프는 지우는 양에 따른 공격 정확도와 말 알아듣기(ESTOI)의 맞바꿈이다.

**두 모드.** 말이 없으면 타이핑하는 동안 통째로 지우고, 말하는 중이면 누름·뗌 순간만 80ms씩 지우고 경고를 띄운다. 모드는 Silero VAD로 고른다. 키 소리만 있을 때 "말 없음" 정답 {{VAD_SIL}}%, 말+키일 때 "말 있음" 정답 {{VAD_SP}}%. webrtcvad는 키 소리를 말로 착각해 "말 없음" 정답이 {{WEBRTC_SIL}}%였다.

### 실제 프로그램, 끝에서 끝까지

직접 녹음한 17분·{{E2E_N}}타 녹음에 1분마다 번갈아 말소리(LibriSpeech)를 덮고 `src/guard.py`에 그대로 통과시켰다(키 이벤트 10ms 늦게 도착).

- 방어 없음(말소리 섞임): {{E2E_MIX}}%
- 말 없는 구간 키: 모르는 공격자 {{E2E_SIL_NAIVE}}%, 아는 공격자 **{{E2E_SIL_ADAPT}}%**
- 말하는 구간 키({{E2E_NSP}}타): 모르는 공격자 {{E2E_SP_NAIVE}}%, 아는 공격자 **{{E2E_SP_ADAPT}}%**
- 모드 판정 정답 {{E2E_MODE}}%, 말 알아듣기(ESTOI) {{E2E_ESTOI_MIX}} → {{E2E_ESTOI_G}}

## KeyGuard 쓰기

마이크 → KeyGuard → 가상 마이크 → 회의 앱. 회의 앱의 마이크를 가상 장치로 고른다.

```bash
# 맥: BlackHole 2ch 설치 (brew install blackhole-2ch), 터미널에 마이크·입력 모니터링 권한
.venv/bin/python src/guard.py live --out-device "BlackHole"

# 윈도우: VB-CABLE 설치 (vb-audio.com/Cable)
.venv\Scripts\python src\guard.py live --out-device "CABLE Input"

# 녹음 파일로 처리(record.py 녹음 + 키 기록)
.venv/bin/python src/guard.py file 녹음.wav 녹음.keys.csv 결과.wav
```

옵션: `--mode auto|mute|holes|off`, `--hole 80`(말하는 중 구멍 ms), `--hang 250`(마지막 키 뒤 더 지우는 ms), `--delay 60`(출력 지연 ms).

## 재현

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

# 공개 데이터
git clone https://github.com/JBFH-Dev/Keystroke-Datasets data/harrison
.venv/bin/python -I src/segment.py data/harrison/MBPWavs data/processed/phone.npz --skip 0
.venv/bin/python -I src/segment.py data/harrison/Zoom data/processed/zoom.npz

# 직접 녹음 (윈도우·맥 공통, 누름·뗌 시각 기록)
.venv/bin/python -I src/record.py data/mine/내맥 --reps 25
.venv/bin/python -I src/segment_logged.py data/mine/내맥 data/processed/mine.npz

# 공격·방어 실험
.venv/bin/python -I src/train.py data/processed/mine.npz                      # 교차검증
.venv/bin/python -I src/tradeoff_attack.py data/processed/mine.npz --out results/tradeoff_attack_mine.json
.venv/bin/python -I src/tradeoff_speech.py --keys data/processed/mine.npz --out results/tradeoff_speech_mine.json
.venv/bin/python -I src/e2e_eval.py data/mine/내맥 --out results/e2e_mine.json
```

말소리 데이터: [LibriSpeech dev-clean-2](https://www.openslr.org/31/)를 `data/speech/`에 푼다.

| 파일 | 하는 일 |
|---|---|
| `src/record.py` | 키 소리 수집(마이크 + 누름·뗌 시각) |
| `src/segment.py`, `segment_logged.py` | 키 소리 창 자르기(공개 데이터 / 직접 녹음) |
| `src/train.py` | 로그 멜 + CNN 학습·평가 |
| `src/equalize.py` | 공개 데이터 배경 누설 제거 |
| `src/defense_ops.py`, `defend*.py`, `tradeoff_*.py` | 방어 연산과 맞바꿈 실험 |
| `src/vad_check.py`, `decoy_holes.py` | VAD 비교, 가짜 구멍 실험 |
| `src/guard.py` | KeyGuard 프로그램(실시간·파일) |
| `src/e2e_eval.py` | 실제 녹음으로 끝에서 끝까지 검증 |
| `src/demo_video.py` | 시연 영상 |
| `docs/` | 발표자료(`index.html`, 키보드 ←→, N=발표자 노트), 백업 PDF |

## 한계

- 말하면서 치는 입력은 충분히 못 막는다. 가짜 구멍을 섞어도 공격자가 진짜 구멍을 {{DECOY}}% 가려낸다(50%면 못 가림).
- 애플 음성 분리·줌 소음 억제는 실시간 오디오 경로가 필요해 아직 비교하지 못했다(DeepFilterNet3로 대신 쟀다).
- 직접 녹음은 맥북 1대다. 윈도우 노트북·기계식 키보드는 아직 재지 않았다.
- 옆자리에서 폰으로 녹음하는 공격은 범위 밖이다.

## 데이터·참고

- Harrison, Toreini, Mehrnezhad, "A Practical Deep Learning-Based Acoustic Side Channel Attack on Keyboards", 2023. 데이터: [JBFH-Dev/Keystroke-Datasets](https://github.com/JBFH-Dev/Keystroke-Datasets) (MIT)
- LibriSpeech (CC BY 4.0), Silero VAD, DeepFilterNet3

녹음 원본·가공 데이터는 저장소에 넣지 않았다(`data/`는 gitignore).
