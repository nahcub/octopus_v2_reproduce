# 실험 ND-py: 출력 형식을 파이썬 호출로 (지원, 2026-11-29, 논문에 없는 추가)

유민의 실험 G·ND (`EXPERIMENT_DESIGN.md` 4.5절, 브랜치 `exp/general-json`) 를 보완하는 실험.
4.5절 "한계"의 "형식(JSON) 하나만 시험한다. 여유가 있으면 파이썬 호출 모양으로도" 를 한다.
**유민의 파일은 고치지 않는다.** 코드는 복사본 `src/general_py.py`, `src/train_py.py` 만 쓴다.

## 바꾸는 것: ND 에서 정답 형식 하나

나머지(프롬프트(목록 없음), 정답 뒤 Function description, 학습 조건, 생성 멈춤, 평가 세트, 채점)는 ND 와 같다.

| | ours | **ND-py** | ND (유민) |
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

## 판정 규칙 (돌리기 전에 정함)
- 4.5절과 같은 지표·같은 짝지은 bootstrap 95% 구간 (`src.refusal_metrics`, `negcat_report`, `style_report`)
- ours vs ND-py 는 4.5절의 ours vs ND 와 나란히 적는다
- ND-py vs ND 가 0 을 벗어나는 지표는 "형식에 따라 다르다" 로 보고하고, 4.5절 결론에서 그 지표는 "JSON 형식에서" 로 범위를 좁힌다

## 채점·거절 점수
- 생성의 첫 빈 줄 앞을 보고 `이름(...)` 모양이면 이름만 `<nexa_i>` 로 바꾸고 `<nexa_end>` 를 붙여 기존 `src.evaluate score` 그대로 (괄호 안은 그대로 = ours 출력과 같은 모양)
- 거절 점수: ND 와 같은 방법 (함수 이름 21개를 정답 자리에 넣어 log 확률 합 → softmax). 이름 뒤 글자만 `"` → `(`. ND-py vs ND 는 같은 척도, ours 와는 AUROC·거절 개수로만 비교
- generate·probs 는 모델 폴더의 `train_args.json` 의 `format` 을 읽는다

## 장비
ND 와 같은 GPU PC A6000: `--batch-size 2 --grad-accum 8 --optim adamw_torch_fused --save-steps 250` (정답이 JSON 보다 짧아 메모리는 ND 이하, 추정)

## 확인 (2026-11-29, 랩탑 CPU)
- 정답 7,140개(train·test·말투 test)를 파이썬으로 바꿨다 되돌리면 data 의 `call` 과 글자까지 같음. train·test 4,800개 모두 같은 채점기에서 correct
- 틀린 출력 분류: 없는 이름 → `format:unknown_token`, 인자 수 틀림 → `args:count_mismatch`, 다른 함수 → `other_function`, positive 에 `irrelevant_function()` → `missed_call`, 괄호 안 닫힘 → `format:no_nexa_end`
- 복사본의 JSON 경로는 원본 `src/general.py` 와 정답 글자가 같음 (회귀 없음)
- 직접 만든 작은 토크나이저 + 작은 무작위 Gemma 로 학습 → 생성 → 채점 → probs → `refusal_metrics` 까지 돈다. 진짜 gemma-2b 는 GPU PC 에서 확인

## 예측 (돌리기 전에 적어 둠)
- Claude 예측 (추정): ND-py 와 ND 는 거절 지표 차이가 구간 안. 출력이 짧아 생성 지연은 ND 보다 짧다. 인자 정확도는 ours 에 가깝다 (같은 표기)
- 사용자 예측: (돌리기 전에 채움)

## 덤으로 보는 것
정답 토큰 수·생성 지연 (온디바이스 관점), 형식 오류율

## 원본 코드에서 발견한 것 (유민에게 전달, 원본은 고치지 않음)
- `src/general.py` 의 generate 진행 출력 줄(`target_json(r)`)이 인자 정답이 비어 있는 문항(MASSIVE 의 score_args false 등)에서 KeyError 로 멈춘다.
  MASSIVE 465개 중 진행 출력 대상 4개에서 확인. 결과 파일에는 영향 없고 출력 줄만 문제. 복사본에서는 `_gold_for_log` 로 피함

## 실행 순서
```bash
python -m src.train_py --format py --no-list --json-desc --batch-size 2 --grad-accum 8 --optim adamw_torch_fused --max-steps 30 --output-dir runs/try_ND_py
python -m src.train_py --format py --no-list --json-desc --batch-size 2 --grad-accum 8 --optim adamw_torch_fused --save-steps 250 --output-dir runs/ND_py
# 시험지 3개(data/test.jsonl, data/raw/official/official_test.jsonl, data/style/dev_styled.jsonl)마다
python -m src.general_py generate --model runs/ND_py --test-file data/test.jsonl --out results/dev/ND_py/preds.jsonl
python -m src.evaluate score --test-file data/test.jsonl --preds results/dev/ND_py/preds.jsonl --out results/dev/ND_py
python -m src.general_py probs --model runs/ND_py --test-file data/test.jsonl --preds results/dev/ND_py/preds.jsonl --out results/dev/ND_py/probs.jsonl
```

## 결과
아직 없음
