# KeyGuard

화상회의로 새는 키보드 소리를 지우는 방어 프로그램과, 그 소리로 누른 키를 맞히는 공격 모델.
제28회 컴퓨터소프트웨어학과 학술제(CODE ON STAGE) 출품작.

![방어 맞바꿈 그래프](docs/tradeoff.png)

발표자료 `docs/index.html`(영상 포함 파일 하나) · 백업 PDF `docs/KeyGuard_발표.pdf` · 시연 영상 `docs/demo.mp4`

## 한 줄 요약

- **공격**: 직접 녹음한 MacBook Pro(M5 Pro) 키보드 900타로 학습한 CNN이 소리만 듣고 키 36개 중 정답을 **{{M5_CV}}%** 맞힌다(상위 5개 후보 안 {{M5_TOP5}}%).
- **방어**: 운영체제가 아는 키 누름·뗌 시각으로 그 구간 소리를 지워 가상 마이크로 넘긴다. 말이 없을 때는 방어를 아는 공격자도 **{{E2E_SIL_ADAPT}}%**(찍기 2.8%)까지 떨어진다.
- **말하면서 칠 때**: 누름·뗌 80ms 구간 안에서만 신경망 잡음 제거로 키 소리를 걷어 내고 말은 남긴다. 공격 **{{E2E_SP_ADAPT}}%**, 말 알아듣기는 그대로(ESTOI {{E2E_ESTOI_MIX}} → {{E2E_ESTOI_G}}). 구멍을 잡음으로 채우던 첫 방식은 같은 조건에서 말 알아듣기가 {{FC_NOISE_ESTOI}}까지 떨어졌다.
- **타이핑 리듬(선택)**: `--decoys`를 켜면 같은 키보드의 진짜 키 소리(말없이 칠 때 모아 둔 내 키 소리)를 가짜로 섞고 똑같이 걷어 내, 공격자가 진짜·가짜 키 자리를 **{{RH_DECOY}}%**(50% = 못 가림)로만 가려낸다. 대신 말 알아듣기가 {{E2E_ESTOI_G}} → {{DEC_ESTOI}}로 조금 줄어 기본값은 끈다.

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

키 이벤트(pynput)는 실제 소리보다 먼저 온다. 소리가 들리기 시작하는 곳(1ms 포락선이 배경에서 봉우리까지의 5%를 넘는 곳)과 비교하면 중앙 {{LAG_ABS}}ms 먼저다(이벤트 − 소리 시작 10–90%: {{LAG10}}~{{LAG90}}ms). 가장 늦게 온 이벤트도 소리보다 {{LAGMAX}}ms 늦어, KeyGuard가 누름 30ms 앞부터 지우는 여유 안에 든다. 방어하는 쪽은 소리를 추측할 필요 없이 언제 눌렀는지 안다.

방어는 반드시 **방어를 아는 공격자**(지워진 소리로 다시 학습)로 잰다. 모르는 공격자는 쉽게 속는다.

| 방어 (직접 녹음 M5 Pro, 3겹 교차검증·80에폭) | 모르는 공격자 | 아는 공격자 |
|---|---|---|
| 방어 없음 | {{ATK_BASE}}% | {{ATK_BASE}}% |
| 누름 40ms만 지움 | {{H40_NAIVE}}% | {{H40_ADAPT}}% |
| 신경망 잡음 제거(DeepFilterNet3) | {{DF_NAIVE}}% | {{DF_ADAPT}}% |
| 누름·뗌 80ms씩 지움(말하는 중 모드, 말소리 없이 잰 최악) | {{H80_NAIVE}}% | {{H80_ADAPT}}% |
| 타이핑 동안 통째로(말 없을 때 모드) | {{BURST_NAIVE}}% | {{BURST_ADAPT}}% |

신경망 잡음 제거는 말을 오히려 더 잘 들리게 하지만, 다시 학습한 공격자는 남은 흔적으로 키를 맞힌다. 누름·뗌 80ms씩 지우면 누르고 있는 시간(중앙 {{HOLD}}ms)과 두 구멍이 겹쳐 키 소리를 거의 덮는다. 위 그래프는 지우는 양에 따른 공격 정확도와 말 알아듣기(ESTOI, 초당 4타로 몰아 친 구간)의 맞바꿈이다. 공개 데이터로 같은 실험을 하면 80ms 두 구멍 뒤에도 40% 넘게 남는 것처럼 보이는데, 배경 누설과 녹음에서 추정한 뗀 시각의 오차 탓이었다.

**두 모드.** 말이 없으면 타이핑하는 동안 통째로 배경 소리로 바꾸고, 말하는 중이면 누름·뗌 80ms 구간 안에서 키 소리만 걷어 낸다(아래). 모드는 Silero VAD로 고른다. 키 소리만 있을 때 "말 없음" 정답 {{VAD_SIL}}%, 말+키일 때 "말 있음" 정답 {{VAD_SP}}%. webrtcvad는 키 소리를 말로 착각해 "말 없음" 정답이 {{WEBRTC_SIL}}%였다.

### 말이 끊기지 않게: 구멍을 무엇으로 채울까

구멍 자리(누름 −5~+80ms, 뗌 −15~+65ms)는 그대로 두고 채우는 것만 바꿨다(`src/fill_compare.py`). 말소리 40개에 키 10타를 초당 약 4타로 섞어(키 소리 = 말소리 2배) 타이핑 구간의 말 알아듣기(ESTOI), 통화 품질(DNSMOS), 조각 메우기 자연스러움(PLCMOS)을 쟀다. 공격은 키 900타를 하나씩 말소리 1.2초 가운데에 섞고 방어를 건 뒤 3겹으로 다시 학습한 공격자다.

| 구멍 채우기 | ESTOI | DNSMOS | PLCMOS | 다시 학습한 공격자 |
|---|---|---|---|---|
| 방어 없음 | {{FC_NONE_ESTOI}} | {{FC_NONE_DNS}} | {{FC_NONE_PLC}} | {{FC_NONE_ATK}}% |
| 잡음으로 채움(첫 방식) | {{FC_NOISE_ESTOI}} | {{FC_NOISE_DNS}} | {{FC_NOISE_PLC}} | {{FC_NOISE_ATK}}% |
| 앞 말소리 이어 붙이기(PLC) | {{FC_PLC_ESTOI}} | {{FC_PLC_DNS}} | {{FC_PLC_PLCM}} | {{FC_PLC_ATK}}% |
| **구멍 안만 신경망 잡음 제거(KeyGuard)** | **{{FC_DF_ESTOI}}** | **{{FC_DF_DNS}}** | **{{FC_DF_PLC}}** | **{{FC_DF_ATK}}%** |
| 신경망 잡음 제거를 통째로(비교) | {{FC_DFALL_ESTOI}} | {{FC_DFALL_DNS}} | {{FC_DFALL_PLC}} | {{FC_DFALL_ATK}}% |

앞에서 신경망 잡음 제거는 다시 학습한 공격자에게 {{DF_ADAPT}}%가 새었지만 그건 키 소리만 있을 때다. 말하는 중에는 말소리가 남은 흔적을 덮어 {{FC_DF_ATK}}%로, 잡음 채움({{FC_NOISE_ATK}}%)과 같은 수준이다.{{FC8_README}} 앞 말소리를 이어 붙이는 방식(인터넷 전화의 조각 메우기)은 빠르게 칠 때 구간의 절반 가까이를 메워야 해서 거의 도움이 안 됐다. 구멍 안 신경망 위에 타격음 성분 걸러 내기(HPSS)를 더하면 오히려 말이 손해였다(`dfhpss`, ESTOI {{FC_HPSS_ESTOI}}).

**타이핑 리듬.** 키를 어느 것인지 몰라도 언제 쳤는지가 드러나면 리듬(간격)이 샌다. 처리된 소리에서 키 친 자리 0.3초와 아무 자리 0.3초를 가려내는 CNN(`src/rhythm_check.py`): 방어 없음 {{RH_NONE}}%, 잡음 채움 {{RH_NOISE}}%, 구멍 안 신경망 {{RH_DF}}%로 모두 드러난다(신경망을 통째로 걸어도 그대로였다). 그래서 리듬 숨기기(`--decoys`, 선택)를 넣었다. 말없이 칠 때 앞뒤로 다른 키가 없는 내 키 소리 조각을 실제 뗀 시각과 함께 모아 두고, 말하면서 칠 때 진짜 키 사이에 섞어 진짜와 같은 자리에 구멍을 낸다. 공격자가 진짜 키 자리와 가짜 키 자리를 가려내는 정확도는 **{{RH_DECOY}}%**(50% = 못 가림)다. 대가는 말 알아듣기다: 짧은 실험에서 {{FC_DF_ESTOI}} → {{FC_DECOY_ESTOI}}, 실제 녹음으로 끝에서 끝까지 {{E2E_ESTOI_G}} → {{DEC_ESTOI}}(말하는 중 공격은 {{E2E_SP_ADAPT}}% → {{DEC_SP_ADAPT}}%). 그래서 기본값은 끈다.

**실시간.** 신경망은 20ms 조각마다 앞 250ms·뒤 40ms를 붙여 별도 스레드에서 계산하고, 출력을 100ms 늦춰 조각이 나올 시간을 둔다. 제때 안 나온 자리는 잡음으로 채워 키 소리가 새지 않게 한다. 실제 장치(맥북 마이크 → BlackHole)에 가짜 키보드로 초당 5타를 치는 부하 시험(`src/live_stress.py`, 처음 8초 말 없음 → 그 뒤 말하는 중): {{STRESS_SEC}}초 {{STRESS_KEYS}}타(말하는 중 {{STRESS_SPK}}타, 리듬 숨기기 켜고 가짜 키 {{STRESS_DECOYS}}타)에서 늦은 조각 {{STRESS_MISS}}, 오디오 끊김 {{STRESS_XRUN}}번.

### 실제 프로그램, 끝에서 끝까지

직접 녹음한 17분·{{E2E_N}}타 녹음에 1분마다 번갈아 말소리(LibriSpeech)를 덮고 `src/guard.py`에 그대로 통과시켰다(키 이벤트 10ms 늦게 도착). 공격자는 방어를 알고 같은 조건의 녹음으로 다시 학습한다.

- 말 없는 구간 키: 방어 없음 {{E2E_SIL_MIX}}% → KeyGuard **{{E2E_SIL_ADAPT}}%**
- 말하는 구간 키({{E2E_NSP}}타): 방어 없음 {{E2E_SP_MIX}}% → KeyGuard **{{E2E_SP_ADAPT}}%**
- 모드 판정 정답 {{E2E_MODE}}%, 말 알아듣기(ESTOI, 1분 말소리 구간 전체, 약 1초에 1타) {{E2E_ESTOI_MIX}} → {{E2E_ESTOI_G}}

말소리 크기를 바꿔 봤다. 키 누름 봉우리가 말소리 평균의 2·4·8배일 때(말하는 구간 키, 방어 없음 → KeyGuard):

- 2배: {{E2E_SP_MIX}}% → {{E2E_SP_ADAPT}}%, ESTOI {{E2E_ESTOI_MIX}} → {{E2E_ESTOI_G}}
- 4배: {{G4_SP_MIX}}% → {{G4_SP_ADAPT}}%, ESTOI {{G4_ESTOI_MIX}} → {{G4_ESTOI_G}}
- 8배: {{G8_SP_MIX}}% → {{G8_SP_ADAPT}}%, ESTOI {{G8_ESTOI_MIX}} → {{G8_ESTOI_G}}

말소리가 작을수록 방어가 없을 때 공격은 세지지만 KeyGuard를 거치면 한 자릿수로 남는다. 말 없는 구간은 세 경우 모두 {{SIL_RANGE}}다. 이 결과는 최종 KeyGuard 기본값(말하는 중 구멍 안만 신경망으로 걷어 내기) 그대로다.

### 실제 장치 시험

맥북 내장 마이크 → KeyGuard → BlackHole로 실시간 시험을 두 번 했다(`src/live_test.py`, 화면 문장을 말없이 5개, 소리 내 읽으며 5개 친다).

- 1차({{LIVE1_SEC}}초 {{LIVE1_KEYS}}타, 말하면서 {{LIVE1_SPK}}타): 실제 소리가 키 이벤트보다 {{LIVE_LAG}}ms 늦게 들어왔다(앞뒤로 다른 키가 없는 누름 기준). 오디오 장치가 알려 주는 지연과 실제가 달라서다. 그 탓에 말하는 중 누른 소리를 {{NOCAL_SPK}}%, 뗀 소리를 {{NOCAL_REL}}%만 지웠다(12dB 넘게 줄면 지운 것으로 셈).
- 그래서 KeyGuard가 말 없을 때 친 키 소리로 이 어긋남을 스스로 재게 했다. 1차 녹음을 다시 통과시키면 +{{REPLAY_OFF}}ms를 잡고 누른 소리 {{REPLAY_PRESS}}%, 뗀 소리 {{REPLAY_REL}}%를 지운다(`src/live_replay.py`).
- 2차({{LIVE2_SEC}}초 {{LIVE2_KEYS}}타, 말하면서 {{LIVE2_SPK}}타, 자동 보정 켬, 말하는 중 구멍은 잡음 채움이던 때): {{LIVE_CALN}}타로 +{{LIVE_OFF}}ms를 잡았고, 누른 소리 {{CAL_PRESS}}%(말하는 중 {{CAL_SPK}}%), 뗀 소리 {{CAL_REL}}%를 지웠다. 쓰는 중 오디오 끊김은 {{LIVE2_XRUN}}번이었다(켠 직후 1초 안의 끊김은 따로 셈).

잰 보정 값은 마이크별로 `~/.keyguard.json`에 남아 다음 실행은 그 값으로 시작한다.

## KeyGuard 쓰기

마이크 → KeyGuard → 가상 마이크 → 회의 앱. 회의 앱의 마이크를 가상 장치로 고른다.

```bash
# KeyGuard만 쓸 때 필요한 패키지: requirements-guard.txt (말하는 중 신경망 잡음 제거 DeepFilterNet3 포함)
# 맥: BlackHole 2ch 설치 (brew install blackhole-2ch), 터미널에 마이크·입력 모니터링 권한
.venv/bin/python src/guard.py live --out-device "BlackHole"

# 윈도우: VB-CABLE 설치 (vb-audio.com/Cable)
.venv\Scripts\python src\guard.py live --out-device "CABLE Input"

# 녹음 파일로 처리(record.py 녹음 + 키 기록)
.venv/bin/python src/guard.py file 녹음.wav 녹음.keys.csv 결과.wav
```

실제 장치 시험: `live_test.py`를 실행하고 화면에 나오는 문장 10개를 따라 친다(앞 5개는 말없이, 뒤 5개는 소리 내 읽으면서).
KeyGuard를 켜서 마이크 원본과 내보낸 소리를 저장하고, 끝나면 키마다 누른·뗀 소리가 지워졌는지, 키 이벤트 시차, 소리 끊김을 판정한다.

```bash
.venv/bin/python src/live_test.py
```

옵션: `--mode auto|mute|holes|off`, `--talk-fill dfhole|noise`(말하는 중 구멍 채우기, 기본 dfhole), `--decoys`(리듬 숨기기), `--hole 80`(말하는 중 구멍 ms), `--hang 250`(마지막 키 뒤 더 지우는 ms), `--delay 60`(출력 지연 ms, dfhole이면 최소 100).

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
| `src/vad_check.py`, `decoy_holes.py` | VAD 비교, 가짜 구멍 실험(잡음 채움 시절) |
| `src/fill_compare.py`, `rhythm_check.py` | 말하는 중 구멍 채우기 비교(말소리 품질·공격), 타이핑 위치 노출과 가짜 키 |
| `src/guard.py`, `live_test.py`, `live_check.py`, `live_replay.py`, `live_stress.py` | KeyGuard 프로그램(실시간·파일), 실제 장치 시험 안내·판정·보정 전후 비교·부하 시험 |
| `src/e2e_eval.py` | 실제 녹음으로 끝에서 끝까지 검증 |
| `src/lag_stats.py` | 키 이벤트와 실제 소리 시작의 시차 |
| `src/demo_video.py` | 시연 영상 |
| `src/plot_tradeoff.py` | 맞바꿈 그래프 |
| `tests/` | KeyGuard 처리기·실시간 모드 연결 테스트(`.venv/bin/python -m pytest -q tests`) |
| `docs/` | 발표자료(`index.html` 파일 하나, ←→로 넘김, N=발표자 노트 창, F=전체 화면), 백업 PDF, 시연 영상. `build_docs.py`가 결과 JSON으로 채운다 |

## 고친 것과 다음 단계

처음에 한계로 적었던 것 중 셋을 고쳤다.

- 말하면서 칠 때 말이 끊김 → 구멍 안만 키 소리 걷어 내기: 말 알아듣기 {{FC_NOISE_ESTOI}} → {{FC_DF_ESTOI}}(끝에서 끝까지 {{E2E_ESTOI_MIX}} → {{E2E_ESTOI_G}})
- 타이핑 리듬 노출 → 리듬 숨기기(선택, 내 키 소리로 만든 가짜 키): 진짜·가짜 구별 {{RH_DECOY}}%
- 실제 장치의 지연 어긋남 47ms → 자동 보정: 뗀 소리 지움 {{NOCAL_REL}}% → {{CAL_REL}}%

다음 단계:

- 윈도우 노트북·기계식 키보드로 녹음을 넓힌다(녹음 도구 `record.py`는 윈도우·맥 공통).
- 같은 실시간 경로(가상 마이크)에서 애플 음성 분리·줌 소음 억제와 직접 비교한다. 지금은 DeepFilterNet3로 대신 쟀다.
- 범위: 화상회의 상대가 녹음하는 공격. 옆자리에서 폰으로 녹음하는 공격은 다루지 않는다.

## 데이터·참고

- Harrison, Toreini, Mehrnezhad, "A Practical Deep Learning-Based Acoustic Side Channel Attack on Keyboards", 2023. 데이터: [JBFH-Dev/Keystroke-Datasets](https://github.com/JBFH-Dev/Keystroke-Datasets) (MIT)
- LibriSpeech (CC BY 4.0), Silero VAD, DeepFilterNet3

녹음 원본·가공 데이터는 저장소에 넣지 않았다(`data/`는 gitignore).
