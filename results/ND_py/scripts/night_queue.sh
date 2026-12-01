#!/bin/bash
# 밤 작업 줄 (GPU 0 한 장, 하나씩). 끝난 단계는 건너뛰므로 끊기면 같은 명령으로 다시 돌리면 된다.
# A) 칸 이름 시험지: ND-py·ND   B) ours 다시 학습(A6000) + 채점   C) seed 1·2 (ND-py·ours·ND)
# 한 단계가 실패하면 summary.txt 에 적고 다음 단계로 넘어간다.
cd "$(git rev-parse --show-toplevel)"   # 저장소 루트
L=runs/logs; R="bash $L/run_py.sh"
nvidia-smi -i 0 --query-gpu=timestamp,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active \
  --format=csv -l 60 >> $L/gpu_night.csv 2>&1 &
MON=$!; trap 'kill $MON 2>/dev/null' EXIT
note() { echo "=== $(date '+%F %T') $*" >> $L/summary.txt; }
nl() { [ -f "$1" ] && wc -l < "$1" || echo -1; }
YND=/c/Octopus_8/octopus_v2_reproduce/runs/ND     # 기존 ND 모델 (읽기만)

# 채점 하나: <종류 py|json|token> <모델> <시험지> <결과폴더> <로그이름>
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

# 학습 하나: <종류> <이름> <seed>   (끝나면 중간 저장 폴더는 지워 디스크를 아낀다)
train_one() {
  local kind=$1 name=$2 seed=$3 mod opts
  [ -f runs/$name/model.safetensors.index.json ] && return 0   # 최종 저장까지 끝난 모델은 건너뜀
  case $kind in
    py)    mod=src.train_py; opts="--format py --no-list --json-desc" ;;
    json)  mod=src.train;    opts="--format json --no-list --json-desc" ;;
    token) mod=src.train;    opts="--gradient-checkpointing" ;;   # 전체 사전 loss 라 2×8 에서 OOM (2026-11-30) → 계산 결과가 같은 메모리 절약
  esac
  note "학습 $name (seed $seed) 시작"
  $R $mod $opts --batch-size 2 --grad-accum 8 --optim adamw_torch_fused --save-steps 250 --seed $seed --resume \
     --output-dir runs/$name >> $L/$name.log 2>&1 || { note "!!! 학습 $name 실패"; return 1; }
  grep -aE "train_runtime|최대 메모리" $L/$name.log | tr '\r' '\n' | grep -aE "train_runtime|최대 메모리" | tail -2 >> $L/summary.txt
  rm -rf runs/$name/checkpoint-*
  note "학습 $name 끝"
}

FS=runs/fieldswap
# A) 칸 이름 시험지
for v in orig name nokey; do
  ev py   runs/ND_py $FS/form_neg_$v.jsonl $FS/ND_py/$v fs_ND_py_$v
  ev json $YND       $FS/form_neg_$v.jsonl $FS/ND/$v    fs_ND_$v
done

# B) ours 다시 학습 (A6000, seed 0) + 원래 ours 와 비교용 채점 + 칸 이름 시험지
if train_one token ours_a6000 0; then
  ev token runs/ours_a6000 data/test.jsonl                       runs/eval/ours_a6000           ours_a6000_dev
  ev token runs/ours_a6000 data/style/dev_styled.jsonl           runs/eval/style/ours_a6000     ours_a6000_style
  ev token runs/ours_a6000 data/raw/official/official_test.jsonl runs/eval_official/ours_a6000  ours_a6000_official
  for v in orig name nokey; do ev token runs/ours_a6000 $FS/form_neg_$v.jsonl $FS/ours_a6000/$v fs_ours_a6000_$v; done
fi
note "A·B 끝 (칸 이름 실험 결과 나옴)"

# C) seed 1·2
for s in 1 2; do
  for spec in "py:ND_py" "token:ours_a6000" "json:ND"; do
    IFS=: read kind base <<< "$spec"; name=${base}_s$s
    train_one $kind $name $s || continue
    ev $kind runs/$name $FS/form_all.jsonl                     runs/seeds/$name/form     ${name}_form
    ev $kind runs/$name data/raw/official/official_test.jsonl  runs/seeds/$name/official ${name}_official
  done
done
note "밤 작업 모두 끝"
