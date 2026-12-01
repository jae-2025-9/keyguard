#!/bin/bash
# 배경 평준화(잡음 10배) 데이터로 공격 기준선과 방어 맞바꿈 공격 정확도를 다시 잰다
cd ~/scratch/keystroke-acoustic
P=".venv/bin/python -I"
$P src/train.py data/processed/zoom_eq10.npz --out results/zoom_eq10_cv.json
# 방어 맞바꿈은 실제 녹음(run_m5.sh)이 대신해 도중에 멈췄다(run_eq.log의 Terminated)
# $P src/tradeoff_attack.py data/processed/zoom_eq10.npz --out results/tradeoff_attack_zoom_eq10.json
echo DONE
