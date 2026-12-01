#!/bin/bash
# ND-py 실행기 (기존 runs/logs/run_local.sh·run_eval.sh 를 본떠 만든 내 복사본. 원본은 그대로)
# 사용: bash runs/logs/run_py.sh <모듈> <인자...>      예) bash runs/logs/run_py.sh src.train_py --format py ...
# - GPU 0 한 장 (GPU 1 은 화면 출력용)
# - temp_guard: 82°C 이상이면 70°C 까지 쉼, 실행 중 절전 막음
# - VRAM 한도 97%: Windows 가 넘친 메모리를 시스템 RAM 으로 넘겨 느려지는 대신 진짜 OOM 이 나게
cd "$(git rev-parse --show-toplevel)"   # 저장소 루트
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1 HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 GUARD_GPU=0 PYTHONPATH=.
PY=/c/DPO/octopus_v2_reproduce/.venv/Scripts/python.exe
CAP='import sys, runpy, torch; sys.path.insert(0, "runs/logs"); import temp_guard; torch.cuda.set_per_process_memory_fraction(0.97, 0); m = sys.argv[1]; sys.argv = [m] + sys.argv[2:]; runpy.run_module(m, run_name="__main__")'
exec $PY -c "$CAP" "$@"
