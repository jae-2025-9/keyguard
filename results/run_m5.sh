#!/bin/bash
# 실제 녹음(M5 Pro 맥북, 키 섞어 한 번에 녹음, 누름·뗌 시각 기록)으로 전부 다시 잰다
cd ~/scratch/keystroke-acoustic
P=".venv/bin/python -I"
$P src/train.py data/processed/m5pro.npz --out results/m5pro_cv.json
$P src/train.py data/processed/m5pro_bgonly.npz --folds 3 --epochs 60 --out results/m5pro_bgonly_cv.json
$P src/train.py data/processed/zoom.npz --test data/processed/m5pro.npz --out results/zoom_to_m5pro.json
$P src/train.py data/processed/m5pro.npz --test data/processed/zoom.npz --out results/m5pro_to_zoom.json
$P src/tradeoff_attack.py data/processed/m5pro.npz --out results/tradeoff_attack_m5pro.json
echo DONE
