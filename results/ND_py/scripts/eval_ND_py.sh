#!/bin/bash
# ND-py 채점: 시험지 3개마다 생성 → 채점 → 거절 점수 (기존 run_eval.sh 를 본뜬 내 복사본). 이미 끝난 시험지는 건너뛴다.
cd "$(git rev-parse --show-toplevel)"   # 저장소 루트
L=runs/logs
nl() { [ -f "$1" ] && wc -l < "$1" || echo -1; }
for spec in "dev:data/test.jsonl:runs/eval/ND_py" \
            "official:data/raw/official/official_test.jsonl:runs/eval_official/ND_py" \
            "style:data/style/dev_styled.jsonl:runs/eval/style/ND_py"; do
  IFS=: read s test out <<< "$spec"; n=$(nl $test)
  [ "$(nl $out/probs.jsonl)" = "$n" ] && [ "$(nl $out/preds.jsonl)" = "$n" ] && continue
  mkdir -p $out; echo "=== $(date '+%F %T') 채점 ND_py / $s 시작" >> $L/summary.txt
  { bash $L/run_py.sh src.general_py generate --model runs/ND_py --test-file $test --out $out/preds.jsonl &&
    bash $L/run_py.sh src.evaluate score --test-file $test --preds $out/preds.jsonl --out $out &&
    bash $L/run_py.sh src.general_py probs --model runs/ND_py --test-file $test --preds $out/preds.jsonl --out $out/probs.jsonl; } >> $L/eval_ND_py.$s.log 2>&1 \
    || { echo "!!! 채점 ND_py / $s 실패" >> $L/summary.txt; exit 1; }
  echo "=== $(date '+%F %T') 채점 ND_py / $s 끝" >> $L/summary.txt
done
echo "=== $(date '+%F %T') ND_py 채점 모두 끝" >> $L/summary.txt
