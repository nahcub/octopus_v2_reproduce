#!/bin/bash
# 밤 작업(night_queue.sh)이 끝나기를 기다렸다가, 최종 저장이 없는 seed 모델을 메모리 절약 옵션으로 다시 학습하고 채점한다.
# (2026-12-01 01시: ND_py_s1 이 이어서 학습 중 355 step 에서 OOM. --gradient-checkpointing 은 계산 결과가 같고 메모리만 줄임)
cd "$(git rev-parse --show-toplevel)"   # 저장소 루트
L=runs/logs; R="bash $L/run_py.sh"; FS=runs/fieldswap
note() { echo "=== $(date '+%F %T') [retry] $*" >> $L/summary.txt; }
nl() { [ -f "$1" ] && wc -l < "$1" || echo -1; }
note "대기 시작 (밤 작업 끝나면 실행)"
until grep -aq "밤 작업 모두 끝" $L/summary.txt; do sleep 60; done
nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active \
  --format=csv -l 60 >> $L/gpu_night.csv 2>&1 &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
ev() {
  local kind=$1 model=$2 test=$3 out=$4 log=$L/eval_$5.log n
  n=$(nl $test)
  [ "$(nl $out/probs.jsonl)" = "$n" ] && [ "$(nl $out/preds.jsonl)" = "$n" ] && return 0
  mkdir -p $out; note "채점 $5 시작"
  case $kind in
    py)    gen="src.general_py generate"; prb="src.general_py probs" ;;
    json)  gen="src.general generate";    prb="src.general probs" ;;
    token) gen="src.evaluate generate";   prb="src.probs generate" ;;
  esac
  { $R $gen --model $model --test-file $test --out $out/preds.jsonl &&
    $R src.evaluate score --test-file $test --preds $out/preds.jsonl --out $out &&
    $R $prb --model $model --test-file $test --preds $out/preds.jsonl --out $out/probs.jsonl; } >> $log 2>&1 \
    && note "채점 $5 끝" || { note "!!! 채점 $5 실패"; return 1; }
}
for s in 1 2; do
  for spec in "py:ND_py" "token:ours_a6000" "json:ND"; do
    IFS=: read kind base <<< "$spec"; name=${base}_s$s
    if [ ! -f runs/$name/model.safetensors.index.json ]; then
      case $kind in
        py)    mod=src.train_py; opts="--format py --no-list --json-desc" ;;
        json)  mod=src.train;    opts="--format json --no-list --json-desc" ;;
        token) mod=src.train;    opts="" ;;
      esac
      note "다시 학습 $name (seed $s, gradient checkpointing) 시작"
      $R $mod $opts --gradient-checkpointing --batch-size 2 --grad-accum 8 --optim adamw_torch_fused --save-steps 250 --seed $s --resume \
         --output-dir runs/$name >> $L/$name.log 2>&1 || { note "!!! 다시 학습 $name 실패"; continue; }
      grep -aE "train_runtime|최대 메모리" $L/$name.log | tr '\r' '\n' | grep -aE "train_runtime|최대 메모리" | tail -2 >> $L/summary.txt
      rm -rf runs/$name/checkpoint-*
      note "다시 학습 $name 끝"
    fi
    ev $kind runs/$name $FS/form_all.jsonl                    runs/seeds/$name/form     ${name}_form
    ev $kind runs/$name data/raw/official/official_test.jsonl runs/seeds/$name/official ${name}_official
  done
done
note "다시 하기 모두 끝"
