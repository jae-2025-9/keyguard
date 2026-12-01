#!/bin/bash
# 끝에서 끝까지 검증: 말소리 크기 세 가지(키 봉우리 = 말소리 평균의 2·4·8배)
cd ~/scratch/keystroke-acoustic
for g in 2 4 8; do
  .venv/bin/python -I src/e2e_eval.py data/mine/Mac17_9_1202_0008 --key-gain $g --workdir data/e2e_g$g --out results/e2e_m5pro_g$g.json
done
echo DONE
