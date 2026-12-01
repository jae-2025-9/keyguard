#!/bin/bash
# 마무리 실행: 시연 영상(결과 요약 화면 포함), 실제 녹음 키 소리로 가짜 구멍 실험
cd ~/scratch/keystroke-acoustic
P=".venv/bin/python -I"
$P src/demo_video.py data/processed/m5pro.npz results/demo.mp4 --word korea2026
$P src/decoy_holes.py --keys data/processed/m5pro.npz --out results/decoy_m5pro.json
echo DONE
