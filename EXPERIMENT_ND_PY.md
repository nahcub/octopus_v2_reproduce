# 실험 ND-py: 출력 형식을 파이썬 호출로 (2026-11-29, 논문에 없는 추가)

실험 G·ND (`EXPERIMENT_DESIGN.md` 4.5절, 브랜치 `exp/general-json`) 를 보완하는 실험.
4.5절 "한계"의 "형식(JSON) 하나만 시험한다. 여유가 있으면 파이썬 호출 모양으로도" 를 한다.
**실험 G·ND 의 파일은 고치지 않는다.** 코드는 복사본 `src/general_py.py`, `src/train_py.py` 만 쓴다.

## 바꾸는 것: ND 에서 정답 형식 하나

나머지(프롬프트(목록 없음), 정답 뒤 Function description, 학습 조건, 생성 멈춤, 평가 세트, 채점)는 ND 와 같다.

| | ours | **ND-py** | ND |
|---|---|---|---|
| 정답 | ` <nexa_0>('front')<nexa_end>` | ` take_a_photo('front')` | ` {"name": "take_a_photo", "arguments": {"camera": "front"}}` |
| 거절 | ` <nexa_20>()<nexa_end>` | ` irrelevant_function()` | ` {"name": "irrelevant_function", "arguments": {}}` |
| 인자 표기 | 위치 인자, `repr` | **ours 와 같음** | 이름 붙은 JSON |
| 학습 | (기존) | `python -m src.train_py --format py --no-list --json-desc` | `python -m src.train --format json --no-list --json-desc` |
| 거절 점수 | 전체 사전 기준 확률 | 이름 + `(` 21개 후보 softmax | 이름 + `"` 21개 후보 softmax |

ND-py 정답 = data 의 `call` 에서 `<nexa_i>` 를 함수 이름으로 바꾸고 `<nexa_end>` 를 뺀 것.
그래서 **ours 와는 함수 기호(새 토큰 vs 이름) 하나만**, **ND 와는 출력 형식(파이썬 vs JSON) 하나만** 다르다.

| 비교 | 다른 것 | 묻는 것 |
|---|---|---|
| ours vs ND-py | 함수 기호만 | 차이가 **새 토큰** 때문인가 (4.5절 ours vs ND 보다 좁은 비교) |
| ND-py vs ND | 출력 형식만 | 4.5절 결론이 **JSON 형식**에 묶여 있나 |

## 실험 G·ND 결과 (4.5절, 2026-11-30) 를 본 뒤 더하는 것 — ND-py 결과는 아직 안 봄

- 4.5절 판정 항목 ①~③ 은 ours·ND·G 모두 "공통". 다른 것은 **판정 밖의 탐색적 발견 하나**: 말투 test 양식체(form) negative 거절
  ours 82.4% (164/199) < ND 94.0% / G 91.5% → 실험 G·ND 의 가설 **H-tok**: "차이는 새 토큰 때문" (ours 와 ND 는 정답 기호만 다르다고 보아서)
- 그런데 ours 와 ND 는 사실 **두 가지**가 다르다: 기호(새 토큰 vs 이름) + 인자 표기(위치 인자 vs JSON 이름 붙은 인자).
  ND-py 는 ours 와 기호 **하나만** 다르다 → H-tok 의 "새 토큰 때문" 을 가장 좁게 시험하는 모델이 된다

| ND-py 의 양식체 negative 거절이 | 뜻 |
|---|---|
| ND 쪽 (약 94%) 에 가깝다 | 차이는 **기호**(새 토큰 vs 이름) 에서 온다 → H-tok 의 원인 해석 지지 |
| ours 쪽 (약 82%) 에 가깝다 | 차이는 **JSON 인자 표기**에서 온다 → "새 토큰 때문" 해석은 틀림 |
| 둘 사이 | 두 가지가 섞여 있다 |

- 이 비교는 실험 G·ND 의 발견처럼 판정 밖에서 나온 칸이라, ND-py 로 **다시 나오는지**를 보는 것 자체가 확인이 된다 (같은 test 를 다시 보는 것이라 새 데이터만큼 강하지는 않음)

## 판정 규칙 (돌리기 전에 정함)
- 4.5절과 같은 지표·같은 짝지은 bootstrap 95% 구간 (`src.refusal_metrics`, `negcat_report`, `style_report`)
- ours vs ND-py 는 4.5절의 ours vs ND 와 나란히 적는다
- ND-py vs ND 가 0 을 벗어나는 지표는 "형식에 따라 다르다" 로 보고하고, 4.5절 결론에서 그 지표는 "JSON 형식에서" 로 범위를 좁힌다
- **양식체 negative 거절 (H-tok 원인 확인, 2026-11-30 추가)**: 4.5절과 같은 짝지은 bootstrap (1,000회, seed 0) 으로 ND-py − ours, ND − ND-py
  - ND-py − ours 가 0 보다 크고 ND − ND-py 가 0 을 포함 → **기호 때문** (H-tok 해석 지지)
  - ND-py − ours 가 0 을 포함하고 ND − ND-py 가 0 보다 큼 → **JSON 표기 때문** (H-tok 해석 지지 안 됨)
  - 둘 다 0 보다 큼 → **둘 다 기여**. 둘 다 0 을 포함 → **가르지 못함** (199개로는 부족, 그대로 적음)
- MASSIVE·BFCL 최종 채점 때 ND-py 도 세 모델과 함께 한 번 채점해 H-tok 판정에 같은 규칙으로 더한다 (그 전에는 ND-py 의 MASSIVE·BFCL 을 보지 않는다)

## 채점·거절 점수
- 생성의 첫 빈 줄 앞을 보고 `이름(...)` 모양이면 이름만 `<nexa_i>` 로 바꾸고 `<nexa_end>` 를 붙여 기존 `src.evaluate score` 그대로 (괄호 안은 그대로 = ours 출력과 같은 모양)
- 거절 점수: ND 와 같은 방법 (함수 이름 21개를 정답 자리에 넣어 log 확률 합 → softmax). 이름 뒤 글자만 `"` → `(`. ND-py vs ND 는 같은 척도, ours 와는 AUROC·거절 개수로만 비교
- generate·probs 는 모델 폴더의 `train_args.json` 의 `format` 을 읽는다

## 장비
ND 와 같은 GPU PC A6000: `--batch-size 2 --grad-accum 8 --optim adamw_torch_fused --save-steps 250` (정답이 JSON 보다 짧아 메모리는 ND 이하, 추정).
ND 실제 기록 750 step 50분 (README 실험 G·ND 결과). ND 학습처럼 GPU 온도 82°C 를 넘으면 쉬게 한다

## 확인 (2026-11-29, 랩탑 CPU)
- 정답 7,140개(train·test·말투 test)를 파이썬으로 바꿨다 되돌리면 data 의 `call` 과 글자까지 같음. train·test 4,800개 모두 같은 채점기에서 correct
- 틀린 출력 분류: 없는 이름 → `format:unknown_token`, 인자 수 틀림 → `args:count_mismatch`, 다른 함수 → `other_function`, positive 에 `irrelevant_function()` → `missed_call`, 괄호 안 닫힘 → `format:no_nexa_end`
- 복사본의 JSON 경로는 원본 `src/general.py` 와 정답 글자가 같음 (회귀 없음)
- 직접 만든 작은 토크나이저 + 작은 무작위 Gemma 로 학습 → 생성 → 채점 → probs → `refusal_metrics` 까지 돈다. 진짜 gemma-2b 는 GPU PC 에서 확인

## 예측 (돌리기 전에 적어 둠)
- Claude 예측 (추정): ND-py 와 ND 는 거절 지표 차이가 구간 안. 출력이 짧아 생성 지연은 ND 보다 짧다. 인자 정확도는 ours 에 가깝다 (같은 표기)
- Claude 예측, 양식체 negative (2026-11-30, 실험 G·ND 결과를 본 뒤·ND-py 결과 전, 추정): ND 쪽에 가깝다 (기호 때문). 확신 낮음 — 199개에서 ND−ours 가 +11.6%p 라 기호·표기 중 어느 쪽이 큰지 가를 만큼 차이가 나지 않을 수 있다
- 사용자 예측: (돌리기 전에 채움)

## 덤으로 보는 것
정답 토큰 수·생성 지연 (온디바이스 관점), 형식 오류율

## 원본 코드에서 발견한 것 (실험 G·ND 쪽에 전달, 원본은 고치지 않음)
- `src/general.py` 의 generate 진행 출력 줄(`target_json(r)`)이 인자 정답이 비어 있는 문항(MASSIVE 의 score_args false 등)에서 KeyError 로 멈춘다.
  MASSIVE 465개 중 진행 출력 대상 4개에서 확인. 결과 파일에는 영향 없고 출력 줄만 문제. 복사본에서는 `_gold_for_log` 로 피함

## 실행 순서 (결과 폴더는 실험 G·ND 와 같은 모양: runs/eval{,_official,/style}/모델/)
```bash
# 0) 공식 210 이 없으면
python -m src.official_bench convert            # → data/raw/official/official_test.jsonl
# 1) 시험 30 step → 본 학습
python -m src.train_py --format py --no-list --json-desc --batch-size 2 --grad-accum 8 --optim adamw_torch_fused --max-steps 30 --output-dir runs/try_ND_py
python -m src.train_py --format py --no-list --json-desc --batch-size 2 --grad-accum 8 --optim adamw_torch_fused --save-steps 250 --output-dir runs/ND_py
# 2) 시험지 3개마다: 생성 → 채점 → 거절 점수
for pair in "data/test.jsonl runs/eval/ND_py" "data/raw/official/official_test.jsonl runs/eval_official/ND_py" "data/style/dev_styled.jsonl runs/eval/style/ND_py"; do
  set -- $pair
  python -m src.general_py generate --model runs/ND_py --test-file $1 --out $2/preds.jsonl
  python -m src.evaluate score --test-file $1 --preds $2/preds.jsonl --out $2
  python -m src.general_py probs --model runs/ND_py --test-file $1 --preds $2/preds.jsonl --out $2/probs.jsonl
done
# 3) 비교 (실험 G·ND 의 ours·ND 결과 폴더와 나란히)
python -m src.refusal_metrics --test data/raw/official/official_test.jsonl --dev-test data/test.jsonl \
  --model ours runs/eval_official/ours/probs.jsonl runs/eval/ours/probs.jsonl \
  --model ND runs/eval_official/ND/probs.jsonl runs/eval/ND/probs.jsonl \
  --model ND_py runs/eval_official/ND_py/probs.jsonl runs/eval/ND_py/probs.jsonl
python -m src.style_report --model ours runs/eval/style/ours/probs.jsonl --model ND runs/eval/style/ND/probs.jsonl \
  --model ND_py runs/eval/style/ND_py/probs.jsonl --out runs/eval/compare_py/style.json
# 양식체 negative bootstrap: 실험 G·ND 의 runs/eval/compare3/greedy_boot.py 를 복사해 ND_py 를 더해서 쓴다 (원본은 고치지 않음)
```

## 결과 (2026-11-30 ~ 12-01, GPU PC A6000)

원 결과·분석 스크립트·출력은 `results/ND_py/` (문항별 `preds`·`probs` 는 `eval/`, 분석은 `analysis/`, 칸 이름 시험지는 `fieldswap/`, 실행 스크립트는 `scripts/`, 정리 페이지 `report.html`). 모델 가중치는 용량 때문에 올리지 않음.
비교는 모두 같은 문항끼리 짝지은 bootstrap 1,000회 (seed 0). `*` = 95% 구간이 0 을 벗어남.

### 요약
- **양식체 negative 거절의 원인 판정: "가르지 못함".** seed 0 에서는 "JSON 표기 때문" 이었지만 seed 1·2 에서 재현되지 않았다. 세 형식(새 토큰·파이썬·JSON)을 seed 3개씩 학습하면 89~91% 근처에 모인다. H-tok 의 "새 토큰 때문" 도 지지되지 않는다.
- **seed 흔들림이 형식 차이만큼 크다.** 같은 ND-py 가 seed 만 바꿔 양식체 거절이 +15.1%p 움직였다 (seed 0 에서 본 ND − ND-py 차이 +17.1%p 와 비슷). 지금까지의 `*` 는 "문항을 다시 뽑아도" 만 확인한 것이고 "다시 학습해도" 는 확인하지 않은 것이다. 한 번 학습한 모델끼리의 작은 차이는 조심해서 읽는다.
- 4.5절의 "공통" (과잉 거절, near-miss 거절, AUROC, 말투 의존) 은 파이썬 형식에서도 같다 (seed 0).

### 1. ND-py 학습·기본 성능 (seed 0)
- 학습 전 loss 1.451 (ND 1.449), 750 step 46분 41초, 최종 평균 loss 0.0159, 최대 메모리 43.7 GiB. 새 토큰 없음 (사전 256,000 그대로)

| | ours | ND-py | ND |
|---|---|---|---|
| 우리 test 정확도 positive / negative | 88.8 / 99.8 | 87.8 / 100 | 88.8 / 100 |
| 공식 210 정확도 | 69.0 | 73.8 | 75.2 |
| 공식 positive 과잉 거절 (200) | 17 | 11 | 14 |
| near-miss negative 거절 (150) | 149 | 150 | 150 |
| AUROC 우리 test / 공식 | 1.000 / 0.994 | 0.999 / 0.988 | 1.000 / 0.997 |
| 말투별 과잉 거절 최대 − 최소 | 3.1%p | 5.8%p | 2.6%p |
| 생성 토큰 수 중앙값 | 4 | 5 | 15 |
| 생성 시간 중앙값 | 0.09초 (A100, 비교 안 함) | 2.00초 | 2.35초 |

- ND − ND-py 는 위 지표 모두 0 포함 → 판정 규칙대로 4.5절 결론은 형식에 묶여 있지 않다.

### 2. 양식체 negative 거절, seed 0 판정
- ours 164 (82.4%), ND-py 153 (76.9%), ND 187 (94.0%), G 182 (91.5%)
- ND-py − ours −5.5%p [−12.6, +1.5], ND − ND-py +17.1%p [+11.6, +22.6] * → 규칙대로 **"JSON 표기 때문"**
- 확인용 ND − ours +11.6%p, G − ours +9.0%p 가 4.5절 값과 같음
- ND-py 가 놓친 46개 중 44개는 다른 함수를 부른 것 (`function:false_call`) 이라 채점 문제 아님. 주로 `send_text_message` 14, `create_calendar_event` 8

### 3. ours 다시 학습 (A6000, 논문에 없는 추가)
원래 ours (Colab A100, batch 16, `adamw_torch`) 와 ND·ND-py·G (A6000, batch 2 × 누적 8, `adamw_torch_fused`) 의 학습 조건을 맞추려고 ours 를 A6000 에서 같은 설정으로 다시 학습 (`python -m src.train --gradient-checkpointing --batch-size 2 --grad-accum 8 --optim adamw_torch_fused`). 기본 Trainer 가 전체 사전 logits 로 loss 를 계산해 2 × 8 에서 OOM 이 나서 gradient checkpointing 을 켰다 (계산 결과는 같고 메모리만 줄임). 34분, 최대 43.8 GiB, 최종 평균 loss 0.048.

| | 원래 ours (A100) | ours_a6000 (seed 0) |
|---|---|---|
| 우리 test positive / negative | 88.8 / 99.8 | 88.8 / 100 |
| 양식체 negative 거절 | 164 (82.4%) | 182 (91.5%) |
| 다른 다섯 말투 negative 거절 | 같음 | 같음 |
| 공식 210 정확도 | 69.0 | 64.8 |
| 공식 positive 과잉 거절 | 17 | 26 |

- 양식체 거절 ours_a6000 − 원래 ours: seed 0 +9.0%p [+4.0, +14.6] *, seed 1 +7.5%p [+2.5, +12.6] *, seed 2 +6.0%p [+1.0, +11.6] *
- 원인(학습 설정 차이 vs 원래 ours 의 seed 운) 은 원래 ours 가 한 번뿐이라 가를 수 없다. 실험 S 의 "ours 는 양식체에 약하다" 는 원래 ours 한 번에 대한 사실로만 남긴다.

### 4. seed 1·2 (논문에 없는 추가)
ND-py·ours_a6000·ND 를 seed 1·2 로 더 학습 (설정은 seed 0 과 같음). 평가는 시간 때문에 양식체 390문장 (positive 191 + negative 199, `fieldswap/form_all.jsonl`) 과 공식 210 만.
ND_py_s1 은 250 step 저장에서 이어서 학습하다 355 step 에서 OOM → 같은 저장부터 `--gradient-checkpointing` 을 켜고 다시 학습.

| seed 0 / 1 / 2 | ours_a6000 | ND-py | ND |
|---|---|---|---|
| **양식체 negative 거절 (%)** | 91.5 / 89.9 / 88.4 (평균 89.9) | **76.9** / 92.0 / 89.4 (평균 86.1) | 94.0 / 91.0 / 88.4 (평균 91.1) |
| 양식체 positive 정답 (%) | 53.9 / 57.1 / 68.1 | 74.9 / 67.0 / 77.0 | 70.2 / 71.2 / 70.7 |
| 공식 210 정확도 (%) | 64.8 / 66.7 / 66.7 | 73.8 / 70.5 / 74.8 | 75.2 / 69.0 / 75.7 |
| 공식 positive 과잉 거절 (200) | 26 / 18 / 24 | 11 / 15 / 12 | 14 / 20 / 10 |

같은 seed 끼리 짝지은 차이 (양식체 negative 거절)

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| ND − ND-py | +17.1%p [+11.6, +22.6] * | −1.0%p [−5.0, +3.0] | −1.0%p [−7.0, +4.5] |
| ND-py − ours_a6000 | −14.6%p [−20.6, −9.0] * | +2.0%p [−2.0, +7.0] | +1.0%p [−3.5, +5.5] |
| ND − ours_a6000 | +2.5%p [−1.0, +6.5] | +1.0%p [−3.5, +6.0] | +0.0%p [−5.5, +6.5] |

- 같은 모델의 seed 사이 차이: ND-py s1 − s0 +15.1%p *, s2 − s0 +12.6%p *; ND s2 − s0 −5.5%p *; ours_a6000 은 모두 0 포함
- **판정: seed 0 의 "JSON 표기 때문" 은 재현되지 않음 → "가르지 못함"**
- 판정 밖 관찰 (추정): ours_a6000 은 seed 3개 모두 공식 210 정확도가 ND-py·ND 보다 낮고 과잉 거절이 많다. 다만 원래 ours 는 69.0% · 17 로 그 사이라 "새 토큰 모델이 공식 test 에 약하다" 로 일반화하지 않는다
- 실험 S 의 `topic` 끌림도 seed 를 따라 움직였다. `topic` 칸 negative 24개 거절: ours_a6000 24 / 14 / 23, ND-py 20 / 22 / 23, ND 23 / 21 / 11

### 5. 칸 이름 바꾸기 (seed 0, 논문에 없는 추가)
규칙은 돌리기 전에 정함. 양식체 negative 199개로 시험지 3개 (`fieldswap/make_fieldswap.py`)
- orig: 그대로 / name: 칸 이름 `topic`·`subject` 만 `about` 으로 (35문장 바뀜) / nokey: 칸 이름을 모두 지우고 값만 `; ` 로 이음

판정 규칙
1. name − orig (바뀐 35문장) 이 0 보다 크면 그 모델은 칸 이름에 끌렸다
2. nokey − orig (199문장) 이 0 보다 크면 `key: value` 모양 자체가 잘못 부르게 하는 단서
3. nokey 에서 ND − ND-py 가 여전히 0 보다 크면 "값을 위치 인자에 담기 쉬워서" 해석이 남고, 0 을 포함하면 차이는 `key: value` 모양에서 왔다

| 거절 수 (199 / 바뀐 35) | orig | name | nokey |
|---|---|---|---|
| ours_a6000 | 182 / 35 | 182 / 35 | 185 |
| ND-py | 153 / 26 | 157 / 30 | 185 |
| ND | 187 / 32 | 190 / 35 | 191 |

| 판정 | ours_a6000 | ND-py | ND |
|---|---|---|---|
| 1. name − orig | 0.0 (천장, 판정 불가) | +11.4%p [+2.9, +22.9] * | +8.6%p [0.0, +20.0] |
| 2. nokey − orig | +1.5%p [−1.5, +4.5] | +16.1%p [+11.1, +22.1] * | +2.0%p [−1.5, +6.0] |

- 3. nokey 에서 ND − ND-py +3.0%p [−1.0, +7.0], ND-py − ours_a6000 0.0%p → 차이는 `key: value` 모양에서 왔다. "위치 인자에 담기 쉬워서" 해석은 필요 없다
- 4절 결과 때문에 이 실험이 설명하는 것은 "seed 0 ND-py 가 왜 실패했나" 까지. 다른 seed 의 실패도 같은 모양인지는 시험하지 않았다
- Claude 사전 예측과 비교: 1 은 ND-py·ND 맞음, ours 틀림 (천장) / 2 는 ND-py 맞음, ours 틀림 / 3 맞음

### 한계
- seed 1·2 는 양식체 390문장과 공식 210 만 평가. 우리 test·near-miss·AUROC 는 seed 0 만 있다
- seed 3개로는 평균의 구간이 넓다. "차이가 없다" 가 아니라 "이 실험 크기로는 차이를 볼 수 없다"
- 원래 ours 는 한 번만 학습했고 조건(GPU·batch 구성·옵티마이저 구현) 이 달라, ours_a6000 과의 차이 원인을 가를 수 없다
- 거절 점수 척도가 ours (전체 사전) 와 ND-py·ND (이름 21개 softmax) 가 달라, ours 와는 AUROC·거절 개수로만 비교

### 남은 것
- MASSIVE·BFCL 최종 채점 (정답지 검수 뒤): ours_a6000·ND-py·ND·G 를 같은 규칙으로. 한 번 학습한 결과라 작은 차이는 조심해서 읽는다
- (선택) G 도 seed 1·2: G 의 91.5% 가 같은 흔들림 안에 있는지
