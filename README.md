# keystroke-acoustic

타이핑 소리로 누른 키를 알아내는 공격 모델과, 키를 누르고 뗀 시각으로 그 소리를 지우는 방어.

## 녹음 (윈도우·맥 공통)

키를 누른 시각과 뗀 시각, 마이크 소리를 같이 저장한다. 영문·한글 입력 상태 상관없음.

맥 (터미널 앱에 마이크·입력 모니터링 권한 필요):

    cd ~/scratch/keystroke-acoustic
    .venv/bin/python -I src/record.py data/mine/mac1 --reps 25

윈도우 (PowerShell, Python 3.12):

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-record.txt
    .venv\Scripts\python -I src\record.py data\mine\win1 --reps 25

## 처리

    .venv/bin/python -I src/segment_logged.py data/mine/mac1 data/processed/mac1.npz   # 자르기
    .venv/bin/python -I src/train.py data/processed/mac1.npz                            # 같은 녹음 안 5겹 교차검증
    .venv/bin/python -I src/defend.py data/processed/mac1.npz                           # 긴 구간 하나 지우기
    .venv/bin/python -I src/defend_holes.py data/processed/mac1.npz                     # 누름·뗌 짧은 구간 두 개

공개 데이터: `data/harrison` (Harrison et al. 2023, github.com/JBFH-Dev/Keystroke-Datasets) → `src/segment.py`.
