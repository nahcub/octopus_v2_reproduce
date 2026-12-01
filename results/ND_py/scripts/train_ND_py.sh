#!/bin/bash
# ND-py 본 학습 (750 step). 중간 저장이 있으면 --resume 으로 이어서 한다.
# GPU 온도·메모리를 1분마다 runs/logs/gpu_ND_py.csv 에 남긴다 (학습이 끝나면 같이 끝남).
cd "$(git rev-parse --show-toplevel)"   # 저장소 루트
nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active \
  --format=csv -l 60 >> runs/logs/gpu_ND_py.csv 2>&1 &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
echo "=== $(date '+%F %T') ND_py 본 학습 시작" >> runs/logs/summary.txt
bash runs/logs/run_py.sh src.train_py --format py --no-list --json-desc --batch-size 2 --grad-accum 8 \
  --optim adamw_torch_fused --save-steps 250 --output-dir runs/ND_py "$@" >> runs/logs/ND_py.log 2>&1
rc=$?
grep -aE "train_runtime|최대 메모리" runs/logs/ND_py.log | tr '\r' '\n' | grep -aE "train_runtime|최대 메모리" | tail -2 >> runs/logs/summary.txt
echo "=== $(date '+%F %T') ND_py 본 학습 끝 (exit $rc)" >> runs/logs/summary.txt
exit $rc
