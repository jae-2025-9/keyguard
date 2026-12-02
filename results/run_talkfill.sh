#!/bin/bash
# 최종 KeyGuard(말하는 중: 구멍 안만 신경망으로 키 소리 걷기 + 가짜 키) 검증 묶음
cd ~/scratch/keystroke-acoustic
for g in 2 4 8; do
  .venv/bin/python -I src/e2e_eval.py data/mine/Mac17_9_1202_0008 --key-gain $g --workdir data/e2e_g$g --out results/e2e_m5pro_g$g.json
done
.venv/bin/python -I src/fill_compare.py --key-gain 8 --variants none,noise,dfhole,df --out results/fill_compare_g8.json
.venv/bin/python -I src/rhythm_check.py --variants none,noise,dfhole,dfdecoy --out results/rhythm_check.json
echo DONE
