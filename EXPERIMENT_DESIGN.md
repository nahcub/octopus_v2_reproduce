# 실험 설계: negative 구성이 거절 경계에 미치는 영향

(논문에 없는 추가) 재현 이후 논문용 실험이다. 재현 결과는 README.md, BFCL 테스트셋은 BFCL_TEST.md 참고.
이 문서는 **실험을 돌리기 전에** 무엇을 고정하고, 무엇을 바꾸고, 결과를 어떻게 판정할지 정해 두는 용도다.
결과를 보고 기준을 바꾸지 않도록, 바꿀 때는 맨 아래 "변경 기록"에 이유와 함께 남긴다.

## 1. 질문

| | 질문 | 이유 |
|---|---|---|
| Q1 | negative **비율**을 바꾸면 거절 경계가 좋아지는가, 아니면 기준선(문턱값)만 옮겨 가는가? | BFCL 에서 ours 는 과잉 거절, 공개 모델은 과소 거절. 문턱값을 다시 잡으면 공개 모델이 오히려 더 잘 구분했다 (BFCL_TEST.md 결과) |
| Q2 | negative **내용**을 바꾸면 (특히 positive 와 한 칸만 다른 문장, minimal pair) 경계 자체가 좋아지는가? | 두 모델 모두 near-miss 가 가장 약하고, 공개 모델은 near-miss 에서 확신을 갖고 틀린다 (선택 확률 중앙값 0.97) → 문턱값으로 못 고친다 |

용어
- **경계**: 모델이 "부를 함수가 있다 / 없다"를 가르는 선
- **기준선이 옮겨 간다**: 구분하는 능력은 그대로인데 거절을 더 자주 / 덜 자주 하게만 되는 것
- **near-miss**: 폰에 시키는 일처럼 보이지만 20개 함수에는 없는 요청 ("알람 목록 보여 줘", "에어컨 켜 줘")
- **minimal pair**: positive 문장에서 한 칸(동작·대상·기기)만 바꿔서 지원되지 않는 요청이 된 문장
  - 예: "Set an alarm for 7am" (positive) ↔ "Delete my 7am alarm" (negative, 동작만 바뀜)

## 2. 고정하는 것

모든 비교 모델에서 아래는 같다. 하나라도 다르면 그 비교는 쓰지 않는다.

| 항목 | 값 | 근거 |
|---|---|---|
| 베이스 모델 | google/gemma-2b | 재현 설정 |
| 학습 설정 | LoRA r=16, alpha=32, AdamW lr 5e-5, warm-up 10, linear, 3 epochs, batch 16, weight decay 0 | 논문 3.4절 + README "학습" (batch·weight decay 는 논문에 없는 추가) |
| 함수 명세·프롬프트 | `src/toy_api.py` 그대로 | 공개 모델 카드 |
| **positive** | 현재 `data/train.jsonl` 의 positive 2,000개 **같은 파일** | positive 가 바뀌면 negative 효과와 섞인다 |
| 학습 seed | 0 (주요 비교는 seed 0/1/2, 6절) | |
| 평가 데이터 | 아래 3절 | |

Q1 에서 positive 를 고정하고 negative 개수를 바꾸면 전체 step 수도 같이 바뀐다 (2,105개 ~ 4,000개).
step 수를 맞추면 이번에는 positive 를 보는 횟수가 달라지므로, **positive 노출을 고정하는 쪽**을 택한다. 이 점은 논문에 한계로 적는다.

## 3. 평가 데이터 역할

| 세트 | 크기 | 역할 | 사용 규칙 |
|---|---|---|---|
| 우리 test (`data/test.jsonl`) | 800 (pos 400 / neg 400) | **dev**: 문턱값 선택, 중간 확인, 회귀 확인 | 자유롭게 본다 |
| 공식 210 (`eval_official`) | 210 (neg 10) | 보조: 공개 모델 분포에서 positive 가 무너지지 않는지 | 자유롭게 본다 |
| BFCL (`data/bfcl_test.jsonl`) | 234 (pos 117 / neg 117) | **최종 test** | 모든 모델이 확정된 뒤 **한 번만** 채점. 그 결과로 데이터를 다시 고치지 않는다 |
| MASSIVE (`data/massive_test.jsonl`) | 465 (pos 233 / neg 232) | **두 번째 최종 test** (BFCL 과 독립) | BFCL 과 같은 규칙. 어떤 모델의 결과도 보기 전에 확정함 (MASSIVE_TEST.md) |

주의 (정직하게 적어 둘 것)
- 이 설계 자체가 BFCL 1차 결과(baseline 분석)를 보고 나왔다. 그래서 BFCL 이 완전히 깨끗한 test 는 아니다.
- 완화 방법: (1) 지금 이 문서로 설계를 고정한다. (2) 생성 프롬프트에 BFCL 문장·표현을 넣지 않는다. (3) minimal pair 는 **우리 positive 에서만** 만든다.
- (4) BFCL 과 다른 출처의 두 번째 test 로 **MASSIVE** 를 둔다 (아래 3.1). 이 설계를 정한 뒤에 만들고, 어떤 모델 결과도 보기 전에 확정하므로 BFCL 보다 깨끗한 test 다.

### 3.1 MASSIVE 두 번째 test (논문에 없는 추가)
- **출처**: MASSIVE 1.1 (Amazon, `alexa/massive`), 영어 `en-US.jsonl` 만 사용. 영어 부분은 SLURP 문장. 라이선스 CC BY 4.0 (받은 `LICENSE` 파일에서 확인). 논문에 쓸 때 출처를 밝힌다.
- **규모**: 영어 16,521개 (train 11,514 / dev 2,033 / test 2,974), 의도 60개. 전부 턴 1개짜리 음성 비서 질의.
- **왜 MASSIVE 인가**
  - near-miss 를 **사람이 쓴 문장으로** 충분히 모을 수 있다. 예: `alarm_set`(positive) ↔ `alarm_query`·`alarm_remove`(near-miss), `calendar_set` ↔ `calendar_query`·`calendar_remove`, 화면 밝기 ↔ `iot_hue_*`(조명), 음악 ↔ `play_podcasts`·`play_radio`·`music_query`
  - 실험 B2 의 minimal pair 는 우리가 Gemini 로 만든다. MASSIVE 의 near-miss 는 우리 생성 과정과 무관하므로 "우리가 만든 데이터에서만 좋아진 것" 이라는 반론을 확인할 수 있다
  - BFCL 은 글로 쓴 LLM 식 질의, MASSIVE 는 말로 한 음성 비서 질의라 서로 보완된다
- **positive 가 될 수 있는 의도** (괄호는 test 파티션 개수): `weather_query`(156), `play_music`(176), `alarm_set`(41), `news_query`(124), `transport_query`(51) 일부, `calendar_set`(209) 일부, `email_sendemail`(114) 일부, `audio_volume_*` 일부
  - 카메라·전화·문자·블루투스·방해 금지·Nest 온도·연기 감지기·문·영상·YouTube 에 해당하는 의도는 없다. BFCL 처럼 함수 선택을 고르게 재는 셋이 아니다
- **정답 기준**: MASSIVE 의도 라벨을 그대로 쓰지 않는다 (예: `audio_volume_up` 에 "fast", "where is the car" 가 섞여 있음). 의도 라벨은 후보를 좁히는 데만 쓰고, 정답은 BFCL_TEST.md 3절 기준과 "라벨링하면서 추가로 정한 규칙" 으로 다시 붙인다. 새 경우가 나오면 규칙을 추가하되 모델 결과를 보기 전에 정한다
- **인자**: `annot_utt` 의 칸 표시(`[time : six thirty am]`, `[place_name : paris]`)를 인자 정답 근거로 쓴다. 글자로 적힌 시간·숫자를 함수 형식("06:30")으로 바꾸는 규칙은 만들면서 정한다
- **후보·선정**: test 파티션 **전체**를 후보로 쓴다 (우리는 MASSIVE 로 학습하지 않으므로 train 파티션도 쓸 수 있지만, 원래 나눔을 존중해 test 만 쓴다). 관련 의도만 고르지 않는 이유: 의도 라벨이 틀린 문장 속에도 positive 가 있고, 잡담·계산 negative 는 `qa_*`·`general_*` 의도에서 나온다. positive 상한·negative 유형별 같은 수 추출은 BFCL_TEST.md 5절과 같은 방식, seed 0
- **후보 숫자** (`python -m src.massive_bench candidates`): test 2,974 → 같은 문장 4개 제거 → **2,970**. 의도로 본 참고 표시(hint)가 붙은 것 945 (음악 176, 일정 209, 날씨 156, 뉴스 124, 이메일 114, 볼륨 62, 경로 51, 알람 41, 연락처 12). 호출어 포함 114. 우리 train·test 와 겹치는 문장 0, BFCL 후보와 겹치는 문장 2 ("what is your name", "what time is it")
- **결과** (2026-11-18 확정, 자세한 규칙·숫자는 MASSIVE_TEST.md): 라벨 positive 615 / negative 2,036 / 제외 319 → 최종 **465 (positive 233 / negative 232)**. near-miss 68개 (BFCL 23개). 검토는 Claude 가 했고 사람 검토는 아직 안 함
- **파일**: `src/massive_bench.py`, `src/massive_labels.py`, `data/massive_test.jsonl`, `notebooks/08_eval_massive.ipynb` (git O), `data/raw/massive/` (git X). 선정·확정은 `src/bfcl_bench.py` 의 같은 코드를 쓴다
- **지표 스크립트**: `src/refusal_metrics.py` (7절 0단계의 짝지은 bootstrap·matched-recall 스크립트). BFCL 에도 `--test data/bfcl_test.jsonl` 로 같이 쓴다
- **주의 (한계로 적을 것)**
  - 음성 받아쓰기라 소문자, 숫자를 글자로 적음, 호출어("alexa", "olly")가 섞인다. positive 가 떨어지면 거절 경계 때문인지 말투가 낯설어서인지 섞일 수 있다. dev 에서 정한 문턱값을 그대로 옮겨 쓰므로 이 영향이 커질 수 있다
  - 공개 모델이 MASSIVE·SLURP 를 학습에 썼는지는 모른다 (확인 불가)

## 4. 실험 A: 비율 (Q1)

| 모델 | positive | negative | negative 비율 | 새로 필요한 것 |
|---|---|---|---|---|
| A05 | 2,000 | 105 | 5% | 학습 1회 |
| A20 | 2,000 | 500 | 20% | 학습 1회 |
| A50 = 현재 ours | 2,000 | 2,000 | 50% | 없음 (기존 `runs/full`) |

- negative 는 현재 train negative 2,000개(`negatives_v2`)에서 **범주 8개별로 같은 비율로** 뽑는다 (seed 0). → Gemini API 비용 없음
- 공개 모델의 비율은 모른다 (논문 "M = N = 1000" 이 함수당인지 전체인지 애매). 공식 210 에서 negative 는 4.8% 였다 → 공개 모델이 낮은 비율로 학습됐을 가능성 (추정). A05 는 그 상황을 흉내 내는 용도
- 필요한 코드: `build_dataset.py` 에 `--neg-fraction` (범주별 층화 추출) 옵션

**예측** (돌리기 전에 적어 둠)
- 비율이 낮을수록 기본 생성(greedy)의 거절 정확도는 떨어지고 positive 정확도는 오른다
- AUROC 와 "같은 recall 에서의 거절 정확도"는 세 모델이 비슷하다 (차이가 신뢰구간 안)
- 이렇게 나오면 → "비율은 기준선만 옮긴다" 를 주장할 수 있다
- AUROC 도 크게 달라지면 → 비율이 경계 자체에도 영향을 준다. 그대로 보고한다

### 4.1 A00: negative 0% + softmax 문턱값 (2026-11-22 추가, 논문에 없는 추가)

| 모델 | positive | negative | 거절 방법 |
|---|---|---|---|
| A00 | 2,000 (현재 train positive 전부) | 0 | `<nexa_20>` 대신 **MSP**: 1 − (함수 토큰 20개 중 최대 확률) 이 문턱값 이상이면 거절 |

- 묻는 것: 거절 클래스(`<nexa_20>`)를 negative 로 학습하는 게 경계에 도움이 되나, 아니면 negative 의 말투가 경계를 오염시키나
- MSP 는 OOD 탐지의 기본 기준선 (Hendrycks & Gimpel, ICLR 2017). 새 방법이 아니라 통제 비교용
- 학습 설정은 A50 과 같다 (3 epoch). 문장 수가 절반이라 step 도 절반 (375). A05·A20 과 같은 성격의 차이
- 코드: `src/train.py --only-kind positive`, 채점 `src/softmax_score.py`, `src/refusal_metrics.py` 의 `:msp`
- 노트북: `notebooks/09_exp_A00.ipynb`. 채점은 우선 **우리 test(dev) 와 공식 210** 만. MASSIVE·BFCL 은 7절 5단계 규칙대로 나중에
- 같은 MSP 점수를 기존 ours·공개 모델에도 계산해서 `<nexa_20>` 점수와 나란히 본다 (추가 학습 없음)

**예측** (돌리기 전에 적어 둠)
- greedy 기본 생성의 negative 정확도는 0% (`<nexa_20>` 을 배운 적이 없음). positive 정확도는 A50 과 비슷하거나 조금 높다
- dev AUROC(MSP)는 A50 의 `<nexa_20>` AUROC 보다 낮다: 같은 생성기 negative 는 말투로 거의 완벽히 가를 수 있는데 A00 은 그걸 못 배움
- negative 중 잡담·상식은 MSP 로 잘 걸러지고, 함수와 비슷한 near-miss 는 높은 확률로 호출한다 (신경망은 비슷한 입력에 확신하므로)
- 공식 210 에서는 A50 대비 차이가 dev 보다 작다 (dev 의 이점이 말투 학습에서 왔다면)

**결과** (2026-11-22, 노트북 09 커밋 `37f823e`, seed 0 한 번. 숫자는 랩탑에서 `data/raw/eval*/` 로 다시 계산)

| 예측 | 결과 | 판정 |
|---|---|---|
| greedy negative 0%, positive 는 A50 과 비슷하거나 조금 높다 | negative 0%. positive dev 89.8% (A50 88.8%), 공식 210 75.5% (A50 67.5%) | 맞음 |
| dev AUROC(MSP) < A50 `<nexa_20>` AUROC | 0.991 vs 1.000, 차이 −0.009 [−0.016, −0.004] | 방향은 맞지만 차이가 아주 작다 |
| 잡담은 MSP 로 걸러지고 near-miss 는 호출 | dev 문턱값 뒤에도 호출로 남은 negative 13개 중 12개가 near-miss (연락처 수정·삭제 → create_contact, 손전등 밝기 → 화면 밝기, TV 볼륨 등), 1개는 "volume" 단어만 겹친 수학 질문. 분류는 문항을 읽고 정함 | 대체로 맞음 |
| 공식 210 에서는 차이가 dev 보다 작다 | AUROC 0.998 vs 0.994, 차이 +0.004 (구간에 0 포함) | 맞음. 단 공식 negative 10개라 근거 약함 |

- **공식 210 positive 를 거절한 수**: greedy 로는 A50 17/200, A00 0/200 (A00 은 그 17개 중 12개를 인자까지 정답). dev 문턱값을 옮겨 쓰면 A50 65/200 (`<nexa_20>` 17 + 문턱 48), A00 42/200. 줄어들지만 없어지지 않는다. negative 학습이 낯선 말투 positive 까지 거절하게 만든다는 가설과 같은 방향 (추정)
- **확신도**: 맞힌 dev positive 의 함수 확률 중앙값 A00 0.740, A50 0.955, 공개 모델 1.000. A00 이 덜 과신한다
- **문턱값 이식**: dev 문턱값(MSP 0.364)을 공식 210 에 쓰면 A00 positive 60% 만 통과 (A50 51%). MASSIVE 에서 본 이식 실패와 같다
- **함수 이름 지어내기**: A00 은 dev negative 24개에서 함수 토큰 대신 목록에 없는 이름을 지어 `botanical('...')` 처럼 출력했다. 그 단계 함수 토큰 최대 확률 0.03~0.10
- **결과를 본 뒤 바꾼 규칙**: 위 24개를 처음엔 MSP 점수 0(가장 확신한 호출)으로 셌다 (dev AUROC 0.931). 그 단계 상위 5개의 함수 토큰 확률로 세도록 `refusal_metrics.refusal_scores` 를 고쳤다 (0.991). 10절 변경 기록 참고
- 결과 정리 아티팩트: https://claude.ai/artifact/514GReWrmTpqXKKBCxUQW5 (비공개)

### 4.2 OE: negative 를 "어느 함수도 아님"으로 학습 (2026-11-22 추가, 논문에 없는 추가)

| 모델 | positive | negative | negative 정답 | 거절 방법 |
|---|---|---|---|---|
| A50 = ours | 2,000 | 2,000 | `<nexa_20>` (21번째 함수처럼) | `<nexa_20>` 출력 또는 그 확률 |
| A00 | 2,000 | 0 | 없음 | MSP 문턱값 |
| **OE** | 2,000 | 2,000 (A50 과 같은 문장) | 없음. 함수 토큰 20개 확률이 **고를수록** loss 가 작다 | MSP 문턱값 |

- 묻는 것 (매핑 가설): A50 은 거절을 "학습 negative 에 나온 종류의 요청 → `<nexa_20>`" 의 매핑으로 외운다 (추정).
  거절을 클래스로 주지 않고 "어느 함수에도 확신하지 않음" 으로 가르치면, 외울 거절 클래스가 없어서 함수 쪽 경계를 배울까?
- 방법은 Outlier Exposure (Hendrycks, Mazeika & Dietterich, ICLR 2019) 그대로. 함수 토큰 모델에 적용한 선행 연구는 아직 못 찾음 (추정, 확인 필요)
- loss: positive 는 그대로, negative 는 함수 토큰 자리에서 20개만 놓고 softmax 한 확률과 균등분포의 cross-entropy. 전체 = positive + 0.5 × OE (원 논문 λ)
- 바뀌는 건 negative loss 하나. 데이터·step 수(750)·나머지 설정은 A50 과 같다
- 코드: `src/train.py --neg-loss oe` (`OETrainer`, `oe_loss`), `src/preprocess/masking.build_example(oe=True)`. 노트북 `notebooks/10_exp_OE.ipynb`
- 채점: 우리 test(dev)·공식 210. MASSIVE·BFCL 은 7절 5단계 규칙대로 나중에

**예측** (돌리기 전에 적어 둠)
- greedy negative 정확도 ≈ 0% (`<nexa_20>` 을 배우지 않음). greedy positive 는 A50 과 비슷
- dev AUROC(MSP): A00(0.991) 보다 높고 A50 `<nexa_20>`(1.000) 에 가깝다. 같은 생성기 negative 를 직접 봤기 때문
- dev 문턱값 뒤 남는 실수는 A00 처럼 near-miss 에 몰리지만 수는 A00(13개) 보다 적다
- 공식 210 에 dev 문턱값을 옮겨 쓰면 거절하는 positive 수는 A00(42) 과 A50(65) 사이. 거절 클래스를 외우지 않으니 낯선 말투 positive 를 negative 쪽으로 덜 끌어당긴다 (가장 불확실한 예측)
- 문턱값 이식 문제는 남는다 (확률 하나로 거절하는 방식의 공통 한계)
- 매핑 가설 자체의 검증은 이 실험이 아니라 범주 하나를 뺀 학습 (A50 vs OE, 빠진 범주를 거절하는지) 으로 한다. 이 실험은 그 전 단계로 OE 가 같은 데이터에서 제대로 학습되는지 본다

**결과** (2026-11-22, 노트북 10, seed 0 한 번, A100 80GB, 학습 447초. 숫자는 랩탑에서 `data/raw/eval*/OE/` 로 다시 계산)

| 예측 | 결과 | 판정 |
|---|---|---|
| greedy negative ≈ 0%, positive 는 A50 과 비슷 | negative 0%, positive dev 89.0% (A50 88.8%) | 맞음 |
| dev AUROC: A00 보다 높고 A50 에 가깝다 | 0.9999 (A50 1.000, A00 0.991). OE − A50 차이 0 | 맞음 |
| 문턱값 뒤 남는 실수가 A00(13개) 보다 적다 | 0개. dev negative 400개 전부 문턱값으로 거절 (A00 이 놓친 phone_settings 7·smart_home 5 포함) | 맞음. 단 같은 생성기 negative |
| 공식 210 에서 거절하는 positive 가 A00(42) 과 A50(65) 사이 | 62/200. 숫자는 사이지만 A50 과 차이 +3 (pos_recall 차이 +0.015, 구간 [−0.065, +0.090]) | 숫자만 맞고 근거("거절 클래스를 안 외우니 덜 끌어당긴다")는 지지 안 됨 |
| 문턱값 이식 문제는 남는다 | 공식 positive 통과 69% (dev 90%) | 맞음 |

- **OE loss**: 처음부터 끝까지 2.996 ≈ log 20. negative 에서 함수 토큰 20개가 처음부터 고르고 학습 내내 고르게 유지됐다 (positive loss 는 1.17 → 0.005)
- **확신도**: dev 함수 확률 중앙값 positive 0.762 (A50 0.954, A00 0.734), negative 0.048 (최대 0.159). OE 는 A00 처럼 positive 에도 덜 확신하고, negative 와는 dev 에서 완전히 갈린다
- **공식 210 에서 거절한 positive 가 누구와 겹치나**: OE 62개 중 38개가 A00 이 거절한 42개 안에 있다 (A00 거절의 90%). A50(65개)과는 32개만 겹친다. A50 만 거절한 positive 31개, OE 만 9개.
  OE·A00 이 거절하고 A50 은 통과시킨 예: `'2023-09-05-19-00'` 같은 기계식 날짜가 든 캘린더 요청, "level 6" 밝기 요청. 우리 데이터 생성에서 금지한 표기 (README 2단계)
- **해석 (추정)**: 거절 점수가 "아는 함수와 얼마나 닮았나"(OE·A00, positive 쪽 경계)인 모델은 **낯선 말투 positive** 를 거절하고, `<nexa_20>` 모델(A50)은 그 일부와 **다른 positive** 를 거절한다.
  과잉 거절의 총량은 비슷하지만 원인이 다를 수 있다
- **A50 만 거절한 31개가 학습 negative 와 닮았나** (2026-11-22, 결과를 본 뒤의 분석, `src/neg_similarity.py`, 출력 `data/raw/eval_official/neg_similarity.txt`)
  - 유사도: 각 질의와 가장 닮은 train negative / train positive 의 코사인 유사도. 의미는 bge-small-en-v1.5 임베딩, 단어는 TF-IDF

  | 공식 positive 그룹 | n | 가장 닮은 negative (의미) | 가장 닮은 positive (의미) | negative (단어) |
  |---|---|---|---|---|
  | A50 만 거절 | 31 | 0.773 | 0.871 | 0.141 |
  | OE·A00 만 거절 | 32 | 0.736 | 0.846 | 0.112 |
  | 셋 다 거절 | 17 | 0.692 | 0.768 | 0.128 |
  | 아무도 거절 안 함 | 103 | 0.720 | 0.849 | 0.117 |

  - A50 만 거절한 positive 는 아무도 거절 안 한 positive 보다 train negative 를 더 닮았다 (의미 p = 0.014, 단어 p = 0.037, 한쪽 Mann-Whitney). 단 positive 유사도를 빼면 (negative − positive) 차이가 약해진다 (p = 0.076)
  - 함수가 몰려 있다: 문 잠금 7/10, 화면 밝기 6/10, 방해 금지 6/10. 가장 닮은 train negative 가 형제 같은 near-miss 다 (문 잠금 ↔ 차고 문, 밝기 ↔ 손전등 밝기·다크 모드, 방해 금지 ↔ 비행기 모드·다크 모드)
  - 다만 이 31개는 A50 이 greedy 로는 호출했고, `<nexa_20>` 확률이 낮은 문턱값(0.0046)을 살짝 넘은 것이다 (중앙값 0.010). 강하게 거절한 17개(중앙값 0.93)는 "셋 다 거절" 그룹에 있고 negative·positive 모두와 가장 덜 닮았다 = 말투가 낯선 것
  - 전체 positive 200개에서 A50 의 `<nexa_20>` 확률과 negative 유사도의 순위상관은 −0.19 (p = 0.006): 강한 거절은 negative 를 닮아서가 아니라 모든 학습 데이터와 멀어서 생긴다
  - **해석 (추정)**: 매핑과 맞는 약한 증거. 형제 near-miss negative 가 있는 함수에서 `<nexa_20>` 확률이 조금씩 끌려 올라간다. 하지만 과잉 거절의 큰 몫은 낯선 말투이고, 이건 거절 방식과 상관없이 세 모델이 공유한다. n = 31, seed 1개, 임베딩 하나라 근거는 약하다. 직접 검증은 실험 X (4.3절)
- 공식 negative 는 10개라 공식 AUROC 비교는 근거가 약하다. 매핑 가설 검증은 4.3절 실험 X 로

### 4.3 실험 X: negative 범주 하나 빼고 학습 — 매핑 가설 확인 (2026-11-22 추가, 논문에 없는 추가)

- **매핑 가설**: `<nexa_20>` 으로 학습한 모델은 "함수 목록에 없음" 이라는 개념이 아니라 "학습 negative 에 나온 종류의 요청 → `<nexa_20>`" 을 외운다 (추정).
  함수 토큰 모델은 추론 때 함수 목록을 입력으로 보지 않는다는 구조적 사실에서 나온 가설. 단 모델 안에는 20개 함수가 학습돼 있으므로 "20개 중 어디에도 안 맞음" 을 배울 수도 있다 → 실험으로 가른다
- negative 8개 범주 중 하나를 학습에서 뺀다. 범주 라벨: `data/neg_categories.json` (생성 기록 `negatives_v2` 에서 만듦, train 2,000·test 400 전부 매칭, test 범주마다 50개)

| 모델 | 뺀 범주 | negative 학습 |
|---|---|---|
| X_token_writing | writing (글쓰기·창작, 함수와 먼 범주) | `<nexa_20>` |
| X_oe_writing | writing | OE (4.2절) |
| X_token_smart_home | smart_home (지원 안 하는 스마트홈 기기, near-miss) | `<nexa_20>` |
| X_oe_smart_home | smart_home | OE |
| 비교: ours / OE | 없음 | 각 방식 |

- negative 1,750개 (250개 적음). positive·설정은 그대로
- 채점: 우리 test 의 범주별 negative 50개. 문턱값은 같은 test positive 90% 기준 (negative 를 안 씀). 스크립트 `src/negcat_report.py`
- 노트북 `notebooks/11_exp_X_mapping.ipynb`. seed 0 한 번
- 범주를 고른 근거 (기존 결과, 4.1절 이후 봄): 전체 학습 ours 는 우리 test 의 모든 범주를 49~50/50 greedy 거절. A00(negative 0개)도 문턱값으로 knowledge·math·smalltalk·advice·writing 49~50/50, phone_settings 43, smart_home 45.
  → 먼 범주는 매핑이 없어도 거절되므로 writing 은 "차이가 없어야 하는" 대조군, smart_home 이 시험대

**예측** (돌리기 전에 적어 둠)
- X_token_writing: 뺀 writing 을 greedy 로 여전히 대부분 거절 (≥ 40/50). 먼 범주는 다른 먼 범주(knowledge·smalltalk)의 매핑으로 덮인다
- X_token_smart_home: 뺀 smart_home 의 greedy 거절이 크게 떨어진다 (49 → 25 이하). 가장 비슷한 지원 함수(Nest 온도, 문 잠금, Nest Hub)를 부른다. **이게 나오면 매핑 가설을 뒷받침**
- X_oe_smart_home: 뺀 smart_home 의 문턱값 거절이 X_token_smart_home 의 문턱값 거절(`<nexa_20>` 확률 기준)보다 높다. 단 A00 수준(45/50) 을 넘을지는 모름
- 뺀 범주 말고 다른 범주와 positive 정확도는 거의 그대로
- 반대로 X_token_smart_home 이 smart_home 을 40/50 이상 거절하면 → 매핑보다 "20개 함수의 여집합" 쪽. 그대로 보고한다

**결과** (2026-11-22, 노트북 11, seed 0, 우리 test 범주별 50개. 표 `runs/eval/X_negcat_report.txt`)

| 범주 | ours | X_token_writing | X_token_smart_home | OE | X_oe_writing | X_oe_smart_home |
|---|---|---|---|---|---|---|
| writing (greedy / @t, AUROC) | 50 / 50, 1.000 | **\*50 / 50, 1.000** | 50 / 50, 1.000 | 0 / 50, 1.000 | **\*0 / 50, 1.000** | 0 / 50, 1.000 |
| smart_home | 49 / 50, 1.000 | 50 / 50, 1.000 | **\*45 / 50, 0.998** | 0 / 50, 1.000 | 0 / 50, 1.000 | **\*0 / 48, 0.977** |
| 나머지 6개 범주 | 전부 50 / 50 | 〃 | 〃 | 〃 | 〃 | 〃 |
| 전체 positive 정확도 | 88.75% | 90.00% | 87.75% | | 86.75% | 89.00% |

(\* = 학습에서 뺀 범주. OE 계열 greedy 는 원래 0. @t = positive 90% 통과 문턱값)

- X_token_writing: 예측대로 (50/50). 먼 범주는 빼도 그대로 거절
- **X_token_smart_home: 예측 빗나감.** 45/50 greedy 거절 (예측은 25 이하). 미리 정한 기준(40 이상이면 "20개 함수의 여집합" 쪽)에 들어간다.
  ours 49/50 과의 차이 4개는 유의하지 않다 (Fisher p = 0.20). 문턱값 기준으로는 50/50
- 놓친 5개는 모두 지원 함수와 거의 같은 요청: Samsung TV 볼륨 25 → `set_volume`, 현관 초인종 카메라 영상 3개 → `play_video_on_nest_hub`·`take_a_photo`, 차고 문 자동 닫기 → `open_or_lock_door`.
  그 외 45개(다른 가전·조명·로봇청소기 등)는 학습에서 이 범주를 본 적이 없어도 p_irr 중앙값 0.989 로 거절
- **X_oe_smart_home: 예측 빗나감.** 문턱값 거절 48/50, AUROC 0.977 로 오히려 token(50/50, 0.998)보다 약간 낮다. 놓친 2개는 token 과 같은 TV 볼륨·차고 문
- positive 정확도는 범주를 빼도 거의 그대로 (87.75~90.00%)

**해석** (추정)
- 강한 매핑 가설("학습한 negative 종류만 거절한다")은 우리 test 에서는 **지지되지 않는다.** 한 범주를 통째로 빼도 그 범주를 대부분 거절한다
- 빼서 생긴 손해는 지원 함수와 거의 겹치는 요청(기기만 다르고 동작·인자가 같음) 몇 개에 몰린다. 이런 요청은 OE 로도 못 막는다 → 경계가 "종류 목록" 이라기보다 함수 쪽 경계에 가깝고, 그 경계 바로 바깥만 negative 예시가 필요하다
- 다만 우리 test 는 학습과 같은 생성기라, 뺀 범주라도 positive 와 말투가 다르다 (A00 도 smart_home 45/50 거절). 즉 이 결과는 "범주 매핑이 아니다" 까지만 말하고,
  공식 test 에서 ours 가 과잉 거절한 원인(낯선 말투, 4.2절 유사도 분석)과 함께 보면 **모델이 배운 거절 경계는 "학습 positive 의 분포 밖" 에 가깝다** 는 쪽이 더 맞아 보인다. 이것도 추정이며 seed 1번, 범주 2개만 봄

### 4.4 실험 S: 말투를 바꿔 쓴 데이터 — 거절이 말투에 기대는가 (2026-11-22 추가, 논문에 없는 추가)

- **배경**: 실험 X(4.3절)에서 negative 범주를 통째로 빼도 거의 다 거절했다. 공식 test 에서는 낯선 말투의 positive 를 거절했고(4.2절 유사도 분석), 공개 모델은 우리 negative 를 39% 만 거절했다.
  → 두 해석이 남는다 (둘 다 추정)
  - **일반화 가설**: 모델은 "20개 함수가 아닌 것" 을 배웠고, 학습 말투가 좁아서 처음 보는 말투에서만 흔들린다. 말투를 넓혀 학습하면 **처음 보는 말투에도** 나아진다
  - **말투 암기 가설** (사용자 예측): 모델은 의미보다 말투 규칙성을 힌트로 쓴다. 말투를 넓혀도 **학습에 넣은 말투에서만** 나아지고, 처음 보는 말투에서는 그대로 실패한다
- **방법**: 같은 문장을 내용(함수·인자)은 그대로 두고 말투만 바꿔 다시 쓴다 (Gemini). positive 와 negative 를 **같은 말투들로** 바꾸므로 말투만으로는 positive/negative 를 가를 수 없다
- **말투 축 5개** (기존 생성 조건 `prompts.STYLES` 6개 — 짧은 명령·공손한 문장·구어·맥락 포함·Can you 질문·소문자 타이핑 — 에 없는 것으로 고름)

| 이름 | 말투 | 예 ("Call Mom at 6 PM") |
|---|---|---|
| howto | 방법·정보를 묻는 형태 | How do I get my phone to ring Mom at 6? |
| fragment | 동사 없는 명사구·메모 | Mom, call, 6 PM |
| need | 필요·상황만 말하고 시키지 않음 | I really need to talk to my mom around six. |
| form | 키-값·양식, 기계식 값 표기 | action=call; who=Mom; time=18:00 |
| nonnative | 비원어민 영어 (문법·어순 어색) | Please you make call to mother at 6 PM time. |

  - howto·fragment·form 은 공식 test 오답(4.2절, README 오답 표)을 보고 떠올린 말투다 → **공식 test 는 이 실험에서 참고로만** 쓰고, 최종 판정은 말투를 정할 때 보지 않은 MASSIVE·BFCL 로 한다 (모든 모델이 확정된 뒤 한 번, 8절 규칙)
- **재작성 데이터**: train 4,000개 × 5 말투, 우리 test 에서 positive 200(함수당 10)·negative 200(범주당 25)를 seed 0 으로 뽑아 × 5 말투. 원래 말투를 orig 라 부른다
- **검증**: positive 는 바꿔 쓴 문장 + 원래 인자로 "이 호출이 요청을 정확히 수행하나" 를 Gemini 로 확인 (기존 ③ 검증에서 "자연스러운가" 조건만 뺌 — fragment·form 은 일부러 부자연스럽다). negative 는 기존 negative 검증 그대로 (20개 함수 중 처리할 수 있는 게 없어야 통과). 떨어진 문장은 그 말투에서 빠진다
- **학습 조건** (모두 4,000개, 같은 원문 4,000개를 쓰고 문장마다 말투 하나를 seed 0 으로 배정. positive·negative 가 같은 비율로 말투를 나눠 가짐. 그 말투 버전이 검증에서 떨어졌으면 orig)

| 모델 | 학습 말투 |
|---|---|
| ours (기존) | orig 만 |
| S_all | orig + 5개 전부 (6개 균등) |
| S_minus_howto | orig + howto 뺀 4개 (5개 균등) |
| S_minus_fragment | orig + fragment 뺀 4개 |

  - 뺄 말투는 돌리기 전에 정함: ours 가 가장 크게 실패할 것으로 예상하는 둘 (howto 는 우리 negative 에 질문이 많아서, fragment 는 공식 test 의 동사 없는 요청 오답에서)
  - 나머지 설정은 ours 와 같음 (`<nexa_20>` 방식, seed 0)
- **채점**: 우리 test 400개 × 6 말투(orig + 5). 말투마다 positive greedy 거절률, positive 정확도, negative greedy 거절률, AUROC (irr 점수)
- **판정 규칙** (뺀 말투 k 에서, positive greedy 거절률 기준):
  메운 비율 = (ours_k − S_minus_k) / (ours_k − S_all_k). **0.5 이상이면 일반화 가설, 0.5 미만이면 말투 암기 가설.** negative 거절률도 같은 식으로 계산해 같이 보고
  (ours_k − S_all_k 가 5%p 미만이면 그 말투는 애초에 어렵지 않았던 것 → 판정 안 함)

**예측** (돌리기 전에 적어 둠)
- ours: orig 에서는 positive 거절 거의 0. howto 에서 positive greedy 거절 15% 이상, fragment 5% 이상. negative 거절은 대부분 말투에서 90% 이상이지만 fragment·form 중 하나 이상에서 90% 아래로
- S_all: 모든 말투에서 positive 거절 3% 이하, negative 거절 95% 이상. orig 정확도는 ours 와 2%p 이내
- S_minus_k (k 에서): Claude 예측은 일반화 (메운 비율 ≥ 0.5). 사용자 예측은 말투 암기 (< 0.5). **어느 쪽이든 그대로 보고**
- 한계: 바꿔 쓴 말투도 전부 Gemini 가 쓴 것이라 생성기는 하나다. 그래서 MASSIVE(사람이 쓴 문장)로 확인하는 것이 2차 결과

**데이터 생성 기록** (2026-11-23, 모델 결과 보기 전)
- train 재작성 검증 통과: positive howto 98.8%·fragment 97.8%·need 99.1%·form 96.3%·nonnative 98.7%, negative 99.8% 이상. 떨어진 문장은 그 말투 대신 원문(orig)으로 들어가 orig 가 조금 많다 (S_all positive orig 367, 나머지 316~332)
- dev: 400개 중 5개 말투 모두 통과한 **390개(positive 191, negative 199)** × 6 = 2,340개로 채점 (말투끼리 같은 원문 비교)
- dev 문장 2,340개 중 41개가 train 문장과 같다 (대부분 orig, 원래 test 의 seen_in_train 과 같은 성격). 빼지 않음
- 소규모 실행에서 고친 것: form 말투가 `action: take_photo` 처럼 함수 이름을 쓰는 지름길 → 함수 이름·snake_case 금지. howto 의 질문형 negative 는 원문이 이미 그 말투라 그대로 둠

**결과** (2026-11-23 Colab A100 80GB, 2026-11-25 정리. dev 390개 × 6 말투, `data/raw/eval/style/`, `src/style_report.py`)

| 모델 | positive 거절 (최대인 말투) | negative 거절 (최저인 말투) | positive 엄격 정확도 orig / howto / fragment / need / form / nonnative |
|---|---|---|---|
| ours | 3.1% (howto) | **82.4% (form)**, fragment 97.0% | 92.1 / 85.9 / 74.3 / 84.3 / **69.6** / 74.3 |
| S_all | 0.5% (fragment) | 99.0% (nonnative) | 91.6 / 89.5 / 77.5 / 84.8 / 84.8 / 80.1 |
| S_minus_howto | 0.5% (*howto) | 99.5% (form) | 88.5 / *89.0 / 81.2 / 87.4 / 85.9 / 77.5 |
| S_minus_fragment | 0.5% (*fragment) | 98.5% (form) | 87.4 / 85.3 / *75.9 / 83.8 / 83.8 / 77.5 |

AUROC(irr) 는 ours form 0.994 를 빼면 모든 모델·말투에서 1.000. `*` = 학습에서 뺀 말투

- **예측과 비교**
  - ours howto positive 거절 15% 이상 → **빗나감** (3.1%, 191개 중 6개). fragment 5% 이상 → **빗나감** (0%)
  - ours negative 거절이 fragment·form 중 하나 이상에서 90% 아래 → **맞음** (form 82.4%)
  - S_all 모든 말투 positive 거절 ≤3%, negative 거절 ≥95% → **맞음**. orig 정확도 ours 와 2%p 이내 → 맞음 (−0.5%p)
- **판정 규칙**: 뺀 두 말투(howto·fragment) 모두 ours − S_all 차이가 5%p 미만 (positive 거절 +3.1%p·−0.5%p, negative 거절 0·+3.0%p) → 미리 정한 규칙대로 **판정 안 함**. ours 가 이 두 말투에서 처음부터 거의 틀리지 않아서 일반화 가설과 말투 암기 가설을 가를 차이가 없었다
- **결과를 본 뒤 찾은 것** (사전 계획 아님)
  - 크게 깨진 말투는 form 하나. ours 가 거절하지 못한 form negative 35개 중 13개가 `get_trending_news`(`topic: ...` 꼴), 8개가 `send_text_message`(`message type: ...` 꼴), 4개가 `connect_to_bluetooth_device`. 즉 내용이 아니라 `topic`·`message` 같은 **칸 이름 단어**에 끌려간 것으로 보인다 (추정)
  - howto 에서 거절된 positive 6개 중 4개가 "How do I text ~ / Is it possible to text ~" 꼴의 send_text_message
  - form 말투를 학습한 모델(S_all·S_minus 둘 다)은 form negative 를 98.5~99.5% 거절. 다만 form 을 뺀 모델이 없어서 일반화 시험은 아님
  - 정확도도 ours 는 form 69.6% (오답 58개 중 56개가 함수는 맞고 인자가 틀림). 참고로 정확도 기준 메운 비율은 howto 0.86, fragment 0.50 이지만 차이가 3~4%p 라 판정 규칙 밖
- **해석** (추정)
  - Gemini 가 쓴 howto·fragment 처럼 **말투(어조·문장 모양)만 바뀐 건 ours 를 거의 흔들지 못했다.** 사용자 예측("의미보다 말투 규칙성에 기댄다") 중 어조 부분은 이 데이터로는 지지되지 않음
  - 대신 **문장 구조가 key: value 꼴로 바뀌고 함수와 겹치는 단어가 칸 이름으로 드러나면** negative 를 함수로 보낸다. "표면 단서에 기댄다" 는 쪽은 형태를 바꿔 지지됨
  - 공식 210 에서 ours 가 69% 였던 것은 howto 질문형 때문이라고 보기 어렵다 (Gemini 가 쓴 howto 에선 3.1% 만 거절). 다른 원인(값 형식·라벨 규칙·생성기 차이) 쪽이 남는다
  - 한계: 말투를 바꾼 것도 Gemini 라 생성기가 하나. 사람이 쓴 문장(MASSIVE)에서는 다를 수 있음

**심화 분석** (2026-11-29, 결과를 본 뒤 추가한 분석 = 사전 계획 아님. 같은 `data/raw/eval/style/` probs 4개 모델, 스크립트는 커밋하지 않은 일회용)
- **차이의 95% 구간** (같은 원문끼리 짝지은 bootstrap 4,000번, S_all − ours, %p)

| 비교 | 차이 | 95% 구간 |
|---|---|---|
| form negative 거절 | +17.1 | [+12.1, +22.6] |
| form 엄격 정확도 | +15.2 | [+9.9, +20.9] |
| nonnative 엄격 정확도 | +5.8 | [+1.0, +10.5] |
| howto 엄격 정확도 | +3.7 | [−1.0, +8.4] |
| fragment negative 거절 | +3.0 | [+1.0, +5.5] |
| howto positive 거절 (ours − S_all) | +3.1 | [+1.0, +5.8] |
| orig 엄격 정확도 (S_minus_howto / S_minus_fragment − ours) | −3.7 / −4.7 | [−8.4, +1.0] / [−9.4, +0.0] |

  - form 차이는 잡음이 아니다. howto·fragment 차이는 작지만 0 을 벗어난다 → "어조만 바꾼 말투도 ours 를 조금은 흔든다". 판정 규칙(5%p)은 그대로 두고 판정 안 함 유지
  - S_minus 모델들의 orig 정확도 하락은 0 에 걸침. orig 문장이 더 적은 S_all 은 −0.5%p 라 orig 비율 탓으로 보기 어렵다 (잡음 쪽, 추정)
- **거절 확신도** (p_irrelevant, greedy 결과가 같아도 흔들렸는지)
  - howto positive: ours 는 greedy 거절 6개(3.1%)지만 p_irr > 0.1 이 12개(6.3%). S_all 은 0개. 질문형 말투가 greedy 숫자보다 더 흔든다
  - form negative: p_irr < 0.9 가 ours 68개, 다른 세 모델 2~7개. fragment negative 는 ours 12개 (다른 모델 1~3개)
- **form 실패는 형태 때문** (같은 원문 짝 비교): ours 가 거절 못 한 form negative 35개를 다른 말투로 쓴 것은 orig·howto·need·nonnative 에서 35/35, fragment 에서 29/35 거절. 내용이 아니라 form 형태에서만 실패
- **칸 이름 가설 수정**: 위 "결과를 본 뒤 찾은 것" 의 "함수와 겹치는 칸 이름 단어" 를 확인해 봤다
  - key 가 함수 이름·인자 이름 단어와 겹치는 form negative 101개: ours 거절 85.1%. 안 겹치는 98개: 79.6% → **겹침 여부로는 설명 안 됨**
  - 단어 하나로 보면 차이가 크다: key 에 `topic` 이 있는 24개는 ours 거절 **11개(46%)**, `topic`·`message`·`text` 가 없는 167개는 149개(89%). S_all 은 둘 다 전부 거절. 놓친 35개 중 13개가 `<nexa_1>`(get_trending_news)
  - `topic` 은 train 질의에 5번만 나온다 (positive news 2, send_email 1, negative 2). 대신 get_trending_news 설명 원문에 "Topic for news articles" 가 있고, 이 설명은 정답 뒤에서 학습된다.
    → 정답 뒤 설명을 외운 영향이거나 사전학습의 "topic ≈ 뉴스" 연상 (둘 다 추정, 확인 안 함). 4.5절 ND vs G(설명을 외우나 vs 보고 고르나)에서 가를 수 있는 질문
- **정확도 숫자에 섞인 데이터 문제**: fragment·nonnative 에서 4개 모델이 **모두** 틀린 positive 가 26·27개 (orig 5개)
  - 원인 예: 정답 라벨이 소문자(`'edinburgh'`)인데 문장에는 `Edinburgh`, 재작성하면서 이메일 본문이 요약돼 원래 인자 문자열을 문장에서 뽑을 수 없음
  - 대소문자만 무시해도 말투마다 +5~8%p (ours fragment 74.3% → 81.7%, form 69.6% → 75.4%). 그래서 **말투끼리 정확도 절대값은 비교하지 않고, 같은 말투 안에서 모델끼리만 비교한다** (문항이 짝지어져 있어 이 비교는 덜 흔들림)
  - ours 오답은 거의 모두 "함수는 맞고 인자가 틀림" (form 58개 중 56개). 다른 함수로 간 오답은 모델·말투마다 0~3개

**추가 실험 S_minus_form** (2026-11-25 추가, **사후 선택**: 위 결과에서 ours 와 S_all 차이가 큰 말투가 form 하나라서 고름. `notebooks/13_exp_S_form.ipynb`)
- **학습**: orig + form 뺀 4개 말투 (`data/style/train_S_minus_form.jsonl`, 4,000개). 같은 seed·방식으로 다시 빌드했고 기존 학습 파일 3개는 바이트까지 그대로
- form 을 빼면 학습에 key: value 꼴 문장이 거의 없다 (콜론·등호가 두 번 이상인 문장: S_all 364개 → S_minus_form 20개, 전부 fragment)
- **채점·판정**: 위와 같은 dev 390 × 6, 같은 규칙. form 에서 ours−S_all 차이가 negative 거절 17.1%p, 정확도 15.2%p 로 둘 다 5%p 이상이라 판정 가능. positive 거절은 둘 다 0% 라 판정 안 함
  - 주 지표: negative 거절 메운 비율. 보조: positive 엄격 정확도 메운 비율 (`style_report` 판정 줄에 같이 출력하도록 이번에 추가)
- **예측** (돌리기 전에 적어 둠)
  - Claude: negative 거절은 **일반화 (메운 비율 ≥ 0.5, form negative 거절 91% 이상)**, 확신은 낮음. 근거: 어조를 바꾼 howto·fragment 에서 ours 가 이미 버텼고, 4개 말투로 넓히면 "칸 이름 단어 하나" 에 끌리는 경향이 약해질 것. 정확도는 **말투 암기 (< 0.5)**: key: value 에서 값을 잘라 내는 형식은 직접 봐야 익힐 것
  - 사용자: 노트북 13 의 예측 칸은 비어 있음 (적지 않음). 실험 S 전체에 대한 예측은 위 "말투 암기"
- **보조로 볼 것** (2026-11-29 추가, S_minus_form 결과 보기 전, 위 심화 분석에서 나옴): form negative 중 key 에 `topic` 이 있는 24개의 거절 수 (ours 11, S_all 24).
  판정은 위 주 지표 그대로이고, 이건 "칸 이름 단어 하나에 끌림" 이 form 을 안 본 모델에도 남는지 보는 참고 숫자
- **(참고) 우리 test 800 · 공식 210 채점** (2026-11-30 추가, 돌리기 전. 노트북 13 4절): S_all·S_minus_howto·S_minus_fragment·S_minus_form 을 ours·A00·OE 와 같은 절차로 채점
  (greedy 생성 → 채점 → `<nexa_20>` 확률 → 우리 test 에서 정한 문턱값(positive recall 90%)을 공식 210 에 적용 → ours 와 짝지은 bootstrap)
  - 공식 210 은 말투를 고를 때 오답을 본 셋이라 **참고용**. 실험 S 가설 판정에는 쓰지 않는다 (위 "말투 축" 설명, 8절)
  - ours 기준: 우리 test positive 정확도 88.8%. 공식 210 엄격 정확도 69.0% (positive 67.5%), positive greedy 거절 17/200, 문턱값 적용 거절 65/200, AUROC 0.994
  - Claude 예측 (확신 낮음): 우리 test positive 정확도는 ours 와 ±3%p 안. 공식 210 positive greedy 거절은 howto 를 배운 모델(S_all·S_minus_fragment·S_minus_form)에서 17 → 12 이하, S_minus_howto 는 그 사이.
    엄격 정확도는 ours 와 ±5%p 안 (ours 공식 오답 다수가 인자 값 차이 33개라 말투로는 안 고쳐짐)
  - 사용자 예측: 노트북 13 4절 예측 칸은 비어 있음 (적지 않음)

**S_minus_form 결과** (2026-11-30 Colab A100 80GB, 노트북 13 커밋 `94c1bd0` 의 출력, seed 0 한 번. 학습 437초, 최대 메모리 67.9 GiB. 2026-12-07 정리)

| 모델 (form 말투, dev 390) | negative 거절 (199) | positive 엄격 정확도 (191) | positive 거절 | AUROC |
|---|---|---|---|---|
| ours | 82.4% | 69.6% | 0.0% | 0.994 |
| **S_minus_form** | **97.0%** | **76.4%** | 1.0% | 0.996 |
| S_all | 99.5% | 84.8% | 0.0% | 1.000 |

- **판정 (미리 정한 규칙)**
  - 주 지표 negative 거절: 메운 비율 (82.4 − 97.0) / (82.4 − 99.5) = **0.85 → 일반화**
  - 보조 positive 엄격 정확도: (69.6 − 76.4) / (69.6 − 84.8) = **0.45 → 말투 암기** (0.5 경계에 가까움)
  - 쉽게: form 을 안 보고 다른 말투 4개만 배워도 form 문장을 **거절할지** 는 거의 다 고쳐졌다. form 문장에서 **인자 값을 뽑는 것** 은 절반만 고쳐졌다
- **예측과 비교**
  - Claude: negative 거절 일반화·91% 이상 → **맞음** (0.85, 97.0%). 정확도 말투 암기 → **맞음** (0.45)
  - 사용자: S_minus_form 에 대한 예측은 적지 않음. 실험 S 전체 예측("말투 암기")은 거절에서는 **빗나감**, 정확도에서는 맞음
- 다른 말투에서 S_minus_form: negative 거절 99.5~100%, positive 거절 0%, 정확도 orig 89.0 / howto 87.4 / fragment 78.0 / need 86.9 / nonnative 75.9 (다른 S 모델과 비슷)
- **조심할 점**
  - seed 0 한 번. 팀원 실험 ND-py (브랜치 `exp/general-py` 의 `EXPERIMENT_ND_PY.md`, main 에 안 합쳐짐) 에서 ours 를 다른 장비로 다시 학습한 ours_a6000 의 form negative 거절이 seed 0/1/2 에서 91.5 / 89.9 / 88.4% 로, 같은 모델도 seed 만 바꿔 크게 움직였다
    → 거절 판정은 기준을 ours_a6000 seed 평균(89.9%)으로 바꿔도 메운 비율 (89.9 − 97.0) / (89.9 − 99.5) ≈ 0.74 로 일반화 그대로 (결과를 본 뒤 계산, 장비가 달라 참고용)
    → 정확도 0.45 는 경계에 가까워 seed 하나로는 "암기" 라고 단정하지 않는다
  - form 은 결과를 보고 고른 말투 (사후 선택)
  - 정확도는 위 "정확도 숫자에 섞인 데이터 문제" (대소문자 라벨·요약된 본문) 의 영향을 받는다. 거절은 `<nexa_20>` 을 골랐는지만 보므로 이 영향이 거의 없다 → 주 지표를 거절로 둔 이유
- **결과를 본 뒤 계산한 것** (사전 계획 아님): form 390문항 전체 정확도 (positive + negative) ours 297 (76.2%) / S_minus_form 339 (86.9%) / S_all 360 (92.3%) → 메운 비율 42/63 = 0.67. 두 지표를 섞은 숫자라 판정에는 쓰지 않음
- **보조 `topic` key 24개**: S_minus_form 의 probs 가 Drive (`runs/eval/style/S_minus_form/probs.jsonl`) 에만 있어 **아직 세지 않음**

**(참고) 우리 test 800 · 공식 210** (노트북 13 4절, greedy, 문턱값은 우리 test positive recall 90% 에서 정해 공식 210 에 적용)

| 모델 | 우리 test 엄격 정확도 (positive) | 공식 210 엄격 정확도 (positive) | 공식 positive greedy 거절 | 공식 문턱값 거절 | 공식 AUROC |
|---|---|---|---|---|---|
| ours | 94.2% (88.8%) | 69.0% (67.5%) | 17/200 | 65/200 | 0.994 |
| S_all | 94.8% (90.0%) | 72.4% (71.0%) | 12/200 | 61/200 | 0.994 |
| S_minus_howto | 94.0% (88.2%) | 72.4% (71.0%) | 15/200 | 64/200 | 0.992 |
| S_minus_fragment | 92.9% (85.8%) | 72.9% (71.5%) | 11/200 | 76/200 | 0.998 |
| S_minus_form | 93.2% (87.2%) | 70.5% (69.5%) | 17/200 | 69/200 | 0.988 |

- 예측과 비교 (Claude)
  - 우리 test positive 정확도 ours ±3%p 안 → **맞음** (−3.0 ~ +1.2%p, S_minus_fragment 는 경계)
  - 공식 positive greedy 거절: S_all 12·S_minus_fragment 11 → 맞음, S_minus_howto 15 (그 사이) → 맞음, **S_minus_form 17 → 빗나감** (howto 를 배웠는데 ours 와 같음)
  - 공식 엄격 정확도 ours ±5%p 안 → **맞음** (+1.5 ~ +3.9%p)
- ours 와 짝지은 bootstrap (공식 210, 1,000회): AUROC·문턱값 적용 positive recall 차이 모두 95% 구간이 0 을 포함 → 공식 210 에서는 말투 학습의 효과를 확인할 수 없음
- S_minus_form 은 공식 negative 10개 중 1개를 호출 ("Find the best meditation apps available on Google Play." → `search_youtube_videos`). 다른 모델은 10/10 거절
- 공식 210 은 말투를 고를 때 오답을 본 셋이라 판정에는 쓰지 않는다

### 4.6 실험 P: 학습하지 않은 모델 + 프롬프트만 — 거절 문제가 학습 때문인가 (2026-12-07 추가, 논문에 없는 추가)

> 4.5절은 팀원의 실험 G·ND (브랜치 `exp/general-json`, 아직 main 에 합치지 않음). 이 절은 그 결과를 본 뒤의 추가다.

- **배경**: 실험 G·ND 로 "새 토큰 때문" 은 아니라는 결과가 나왔다 (H-tok 지지 안 됨). 그런데 ours·ND·G 는 모두 **같은 합성 데이터 4,000개로 미세조정** 했다.
  그래서 "거절 문제가 우리 데이터로 학습해서 생겼나, 학습하지 않은 모델에도 원래 있나" 는 아직 모른다. 발표 피드백 "일반 에이전트와 비교" 에 대한 답이기도 하다
- **모델**: `google/gemma-2b-it` (ours 의 베이스 `gemma-2b` 를 Google 이 대화용으로 학습한 공개 모델). 우리 데이터로 학습하지 않는다.
  베이스 `gemma-2b` 는 지시를 따르지 못해 프롬프트만으로는 형식을 맞추지 못할 것 (추정) → 대화형을 쓴다. 따라서 P 와 ours 는 "우리 데이터로 미세조정했나" 외에 "Google 의 대화 학습을 거쳤나" 도 다르다 (한계)
- **프롬프트** (`src/prompt_only.py`): Gemma 대화 형식 (`tokenizer.apply_chat_template` 과 글자까지 같음을 확인)
  - ours·G 와 같은 지시문 한 문장 + 추가 한 문장 ("어느 함수도 못 하면 irrelevant_function, 답은 JSON 한 줄")
  - 함수 목록: 실험 G 와 글자까지 같은 21개 JSON 스키마 (`src/general.py` 의 `TOOLS_TEXT`, 팀원 코드를 그대로 가져옴)
  - 예시 8개: `data/train.jsonl` 에서 positive 4개(서로 다른 함수) + negative 4개를 무작위로 뽑아 섞음. 원래 말투만 = ours 가 본 데이터의 일부
  - **예시 묶음 3개** (`--shot-set 0/1/2` = 뽑는 seed): 학습 모델의 seed 처럼 예시를 바꾸면 얼마나 흔들리나를 같이 잰다
  - 답 앞부분 `{"name": "` 를 미리 채운다: 코드 블록·설명 문장 같은 형식 실패를 빼고 "어떤 함수를 고르나" 를 보려고. 거절 점수도 바로 이 자리
  - 프롬프트 길이: 예시 없이 2,373 토큰, 예시 포함 2,692~2,750 토큰 (질의 빼고)
- **생성·채점**: greedy, `max_new_tokens` 96, 줄바꿈·`<end_of_turn>`·`<eos>` 에서 멈춤. 16개씩 묶어 생성 (왼쪽 pad. 랩탑 작은 모델로 묶음과 1개씩의 마지막 logit 차이 5e-7 확인, GPU bf16 에서는 미세하게 다를 수 있음).
  JSON → `<nexa_i>(…)<nexa_end>` 변환은 실험 G 의 `to_call` 그대로 → 기존 `src.evaluate score`
- **거절 점수**: 실험 G 와 같은 방법 (함수 이름 21개를 답 자리에 넣은 log 확률 → 21개 softmax). ours 와 문턱값 숫자는 비교하지 않고 AUROC·greedy 거절 수로만 비교
- **시험지**: 우리 test 800, 공식 210, 말투 test 2,340 (orig + 5개 말투, 말투마다 positive 191 / negative 199), MASSIVE 463·BFCL 231 (사람 검수 확정 정답지)
- **판정 규칙** (돌리기 전에 정함)
  1. 유효성: 예시 묶음마다 말투 test orig 에서 negative 거절 ≥ 50%, positive 거절 ≤ 50%, 우리 test 형식 실패 ≤ 10%. 못 넘은 묶음은 판정에서 뺀다 (보고는 함). 모두 못 넘으면 **"비교 불가"** (프롬프트만으로는 과제를 못 함 — 그 자체로 피드백 답이 된다)
  2. 주 지표 D = 말투 test 에서 orig negative 거절률 − form negative 거절률 (각 199개). ours 는 orig 97% 이상 → form 82.4%
     - 유효한 묶음 **모두 D ≥ 10%p** → **"학습 안 해도 form 에서 놓친다"**: form 약점은 미세조정이 만든 것이 아님 → 가설 H 의 주어에서 "합성 데이터로 학습한" 을 뺀다
     - 유효한 묶음 **모두 D ≤ 5%p** → **"학습이 만든 약점"**: 가설 H 지지
     - 그 밖 → **"가르지 못함"**
  3. 절대 수준이 아니라 orig 대비 차이를 본다. P 는 전체 거절률 자체가 ours 와 크게 다를 수 있어서
- **판정 밖 (참고, 탐색적)**: 정답률·과잉 거절 (우리 test·공식 210·MASSIVE·BFCL), AUROC, 틀릴 때 확신도 (피드백 질문 3 과 같은 표), ours 가 form 에서 놓친 negative 35개를 P 는 거절하나
- **비용**: 학습 없음. GPU 메모리 약 6GB (bf16). 예시 묶음 하나에 시험지 5개 약 15분 (추정)
- **랩탑 확인** (2026-12-07): 토큰화 점검 (`python -m src.prompt_only check`: 대화 형식, `<bos>` 1개, 후보 21개, train 4,000개 정답 변환이 `call` 과 글자까지 같음, 예시와 test 5개 셋이 겹치지 않음),
  작은 무작위 모델로 생성 → 채점 → 거절 점수, 가짜 결과 파일로 노트북 14 분석 셀 전체가 끝까지 도는지 확인
- **예측**
  - 사용자: 노트북 14 의 예측 칸에 돌리기 전에 적는다
  - Claude (확신 낮음): 우리 test 정답률은 ours 보다 크게 낮다 (positive 는 인자 형식 때문에 60% 안팎). 판정은 **"학습이 만든 약점" 쪽** (form 에서 D ≤ 5%p) — form 의 `topic:` 끌림은 우리 train 의 뉴스 질의에서 배운 것으로 보여서. 다만 P 는 전체 거절이 들쭉날쭉해 "가르지 못함" 도 꽤 가능

#### 4.6.1 목적 변경: 외부 test 하락은 시험지 난이도 때문인가 (2026-12-10 초안, P 를 돌리기 전, 논문에 없는 추가)

> **초안**: 사용자 확인 전. 확정하면 이 줄을 지운다. P 결과는 아직 아무도 보지 않았다 (노트북 14 실행 전).

- **왜 바꾸나**: 위 판정 2 (D = orig − form) 가 묻던 "form 약점은 학습이 만들었나" 는 질문 자체가 약해졌다.
  팀원 실험 ND-py (브랜치 `exp/general-py`) 에서 ours 를 같은 설정으로 다시 학습하면 form negative 거절이 91.5 / 89.9 / 88.4% (seed 0/1/2) 로,
  원래 ours 의 82.4% 는 한 번 학습한 결과였다. 없을 수도 있는 약점의 원인을 묻는 셈이라 **판정 2 는 참고로 내리고** (지우지 않고 그대로 계산해 보고), 아래를 주 판정으로 쓴다
- **새 질문**: 학습 모델이 우리 test → 외부 test (MASSIVE·BFCL) 에서 크게 떨어지는 것이 (a) 우리 생성기 분포에 맞춰져 우리 test 점수가 **부풀려진** 것인가, (b) 외부 test 가 원래 **더 어려운** 시험지라서인가
  - 논문 주장 "같은 생성기 test 는 부풀려져 있다" 는 (a) 일 때만 그대로 쓸 수 있다. (b) 를 막는 대조군이 지금은 없다
- **논리**: P 는 우리 생성기 데이터로 학습하지 않았다 (예시 8개만 봄). 시험지 난이도가 같다면 P 는 우리 test 와 외부 test 에서 비슷하게 해야 한다.
  그래서 **P 의 하락폭이 학습 모델보다 작으면** 학습 모델의 하락은 난이도가 아니라 부풀림이다
- **이미 본 숫자 (이 변경의 동기, 판정에는 안 씀)**: 공개 모델도 우리 생성기로 학습하지 않은 모델이다. AUROC 하락폭(우리 test 0.944 기준, 외부는 검수 전 정답지)이 셋마다 다르다

  | AUROC 하락폭 (우리 test − 외부) | BFCL | MASSIVE |
  |---|---|---|
  | ours (원래, 확정 정답지) | 1.000 − 0.876 = **0.124** | 1.000 − 0.904 = **0.096** |
  | 공개 모델 (검수 전 정답지) | 0.944 − 0.925 = 0.019 | 0.944 − 0.842 = **0.102** |

  BFCL 에서는 ours 만 크게 떨어져 부풀림과 맞고, MASSIVE 에서는 공개 모델도 비슷하게 떨어져 난이도로도 설명된다. 공개 모델은 자기 생성기 데이터로 학습한 모델이라 깨끗한 대조군이 아니다 → 학습하지 않은 P 로 다시 묻는다
- **비교 대상**
  - 주: **ours (원래, Colab A100 seed 0)**. 우리 test·MASSIVE·BFCL 세 셋 모두 문항별 `probs.jsonl` 이 랩탑에 있는 유일한 학습 모델이라 짝지은 구간을 낼 수 있다
    (MASSIVE·BFCL 은 검수 전 순서로 만든 예측이라 질의로 다시 짝짓는다. 확정본 463·231 의 질의가 모두 있고 셋 안에서 겹치지 않음을 확인함, 2026-12-10)
  - 참고 (판정 밖): 공개 모델 (같은 방법으로 다시 짝지어 계산), ND·G·ND-py·ours_a6000 (문항별 결과가 GPU PC 에만 있어 팀원 보고 숫자만 나란히 적음)
- **지표**
  - 주 지표: **AUROC 하락폭** ΔA = AUROC(우리 test 800) − AUROC(외부). 외부는 MASSIVE 463, BFCL 231 을 따로
    - AUROC 는 모델 안의 순위만 보므로 ours(전체 사전 확률)와 P(함수 이름 21개 softmax)의 점수 척도가 달라도 하락폭끼리 비교할 수 있다
  - 비교 값: **DiD = ΔA(ours) − ΔA(P)** (하락폭의 차이). 0 보다 크면 ours 가 더 떨어진 것
  - 95% 구간: 우리 test 와 외부 test 를 **각각 따로** 복원 추출 (두 셋은 문항이 다르므로), 같은 뽑힌 문항을 ours·P 에 같이 쓴다 (짝지음). 1,000회, seed 0
  - 보조 지표: greedy positive **과잉 거절률 증가** = 과잉 거절률(외부) − 과잉 거절률(우리 test), 같은 DiD 와 구간.
    보조인 이유: greedy 거절은 모델이 거절 쪽으로 얼마나 기울었나에 좌우된다. P 가 거의 거절하지 않으면 과잉 거절이 저절로 낮게 나온다
- **유효성** (위 판정 규칙 1 에 하나를 더함): 예시 묶음마다 **우리 test AUROC ≥ 0.80**.
  이보다 낮으면 우리 test 에서도 거의 못 가려 하락할 여지가 없다 (바닥 효과). 못 넘은 묶음은 판정에서 빼고 보고만 한다. 모두 못 넘으면 **"비교 불가"** (P 는 대조군이 될 수 없음, 논문에서 뺌)
- **판정** (MASSIVE·BFCL 각각, 유효한 예시 묶음마다)
  - DiD 구간이 0 보다 큼 → **"부풀림"**: 학습 모델이 학습 안 한 모델보다 더 떨어진다
  - DiD 구간이 0 을 포함 → **"난이도로도 설명됨"**: 하락이 부풀림인지 난이도인지 가르지 못함
  - DiD 구간이 0 보다 작음 → **"P 가 더 떨어짐"**: 그대로 보고
  - 유효한 묶음이 모두 같은 판정이면 그 판정, 아니면 **"가르지 못함"**
- **논문에 쓰는 방식** (결과에 따라 미리 정함)
  - 두 셋 모두 "부풀림" → "같은 생성기 test 는 부풀려져 있다" 를 그대로 쓴다
  - 한 셋만 "부풀림" → 그 셋에 한정해 쓰고, 다른 셋은 난이도와 섞여 있다고 적는다
  - 둘 다 아님 → "외부 test 에서 크게 떨어진다" 로만 쓰고 원인(부풀림 vs 난이도)은 주장하지 않는다
- **주의·한계**
  - P 의 예시 8개는 우리 train (Gemini 생성) 에서 뽑았다 → P 도 우리 생성기 말투를 조금 봤다. 이건 P 의 우리 test 점수를 올려 ΔA(P) 를 키우는 쪽이라 **"부풀림" 판정을 어렵게 하는 방향 (보수적)**.
    참고로 `--zero-shot` (예시 없음) 을 한 번 돌려 같이 보고한다 (판정 밖)
  - P 는 Google 의 대화 학습을 거친 `gemma-2b-it` 이다. ours 와 "우리 데이터로 학습했나" 외에도 다르다 (위 한계와 같음)
  - ours 는 한 번 학습한 원래 모델이다. 재학습 모델의 외부 AUROC 범위 (팀원 보고: 세 형식 × seed 3개, MASSIVE 0.846~0.926, BFCL 0.806~0.925) 는 참고로만 적는다
  - 공식 210 은 판정에 쓰지 않는다 (말투를 고를 때 오답을 본 셋)
  - 하락폭 비교 코드는 아직 없다. **P 결과를 보기 전에** 만들고 가짜 결과 파일로 끝까지 도는지 확인한다 (노트북 14 분석 셀은 원래 판정 2 기준이라 새 셀이 필요)
- **예측** (돌리기 전에 적음)
  - 사용자: (노트북 14 실행 전에 적는다)
  - Claude (확신 낮음): P 는 유효성을 넘는다 (우리 test AUROC 0.85~0.95). **BFCL 은 "부풀림", MASSIVE 는 "난이도로도 설명됨"**.
    근거는 위 공개 모델 숫자: MASSIVE 는 우리 생성기로 학습하지 않은 모델에게도 어려웠다. MASSIVE 는 소문자·숫자를 글자로 쓴 받아쓰기 말투라 학습과 상관없이 어려울 수 있다

## 5. 실험 B: 내용 (Q2)

negative 개수 2,000, 비율 50%, positive 고정. **바뀌는 건 negative 의 절반(1,000개)의 내용뿐**이다.

| 모델 | negative 앞 1,000 | negative 뒤 1,000 | 배제하는 설명 |
|---|---|---|---|
| B0 = 현재 ours | 기존 negative | 기존 negative | 기준 |
| B1 다양화 | 기존 negative (B0 와 같은 1,000) | 새로 만든 near-miss, **짝 없이** 자유 생성 | "near-miss 를 많이 넣어서 좋아진 것" |
| B2 minimal pair (제안) | 기존 negative (B0 와 같은 1,000) | positive 에서 한 칸 바꾼 짝 | — |

- "새로 만든 데이터라서 좋아진 것"을 B1 이 막고, "near-miss 가 많아서 좋아진 것"도 B1 이 막는다. B2 만 오르면 **짝으로 만든 구성**이 원인이라고 말할 수 있다
- "개수가 많아서" 설명은 개수를 같게 맞춰서 막는다. "비율 때문" 은 비율을 같게 맞춰서 막는다
- B1 과 B2 의 near-miss 가 다루는 영역(어떤 기기·앱)을 비슷하게 맞춘다: B2 에서 바뀐 대상 목록을 B1 프롬프트의 세부 주제로 그대로 준다

### B2 생성 절차 (원리 한 문장: "positive 질의에서 한 칸만 바꿔 지원되지 않는 요청을 만든다")
1. positive 2,000개에서 함수별로 같은 수(50개씩)를 seed 0 으로 뽑는다
2. Gemini 에게 문장과 20개 함수 목록을 주고, **동작 / 대상 / 기기·앱 중 하나만** 바꿔 어떤 함수로도 할 수 없는 요청을 만들게 한다. 바꾼 칸 종류를 같이 출력 (칸 종류별 비율 기록)
3. 걸러내기
   - 원문과 너무 다르면 제외 (단어 편집 거리 기준, 값은 소규모 실행 후 정함)
   - 별도 호출로 Gemini 에게 "20개 함수 중 이걸 처리할 수 있는 게 있나" 를 묻고, 있다고 하면 제외
   - 기존 train / test / BFCL 문장과 정규화 후 같으면 제외
4. 사람 검토: 100개 무작위로 보고 "진짜 지원 안 되는 요청인가" 비율을 적는다. 90% 미만이면 프롬프트를 고치고 다시 (이 반복은 dev 기준으로만)
- 필요한 코드: `negatives.py` 에 `--mode minimal-pair`, `--mode near-miss-free` (B1용)
- CLAUDE.md 규칙대로 `--dry-run` → 함수 2~5개 × 10개 소규모 → 전체, `--workers` 4 이하

### 예측
- B2 가 B0·B1 보다 near-miss 거절이 오르고, 같은 recall 에서의 거절 정확도와 AUROC 가 오른다
- positive 정확도(우리 test)는 떨어지지 않는다 (떨어지면 짝 때문에 positive 경계까지 흔들린 것 → 그대로 보고)
- B1 ≈ B2 로 나오면 → 제안 방법의 이점은 "near-miss 를 넣은 것" 이지 "짝" 이 아니다. 이것도 결과로 보고한다

## 6. 지표와 판정

**주 지표** (BFCL, 그리고 dev 에서도 같이 보고)
1. 같은 recall 에서의 거절 정확도
   - positive 를 함수 쪽으로 보내는 비율(recall)을 dev 에서 **90%** 로 맞추는 문턱값 t 를 정하고, 그 t 를 BFCL 에 그대로 적용
   - 문턱값은 첫 토큰의 `<nexa_20>` 확률(`probs.jsonl` 의 p_irrelevant)에 건다
2. AUROC (p_irrelevant 로 positive / negative 를 가르는 능력, 문턱값과 무관)
3. near-miss 유형의 거절 정확도

**보조 지표**: 기본 생성의 전체 정확도, positive 함수 선택 정확도, 인자 정확도(우리 test), neg_type 별 정확도, 틀린 near-miss 의 선택 확률 중앙값

**통계**
- 같은 문항에 대한 **짝지은 bootstrap** (1,000회) 으로 두 모델의 차이와 95% 신뢰구간
- "좋아졌다" = 차이의 95% 구간이 0 을 넘는 것
- BFCL negative 117개, near-miss 는 약 23개라 구간이 넓다 → 주요 비교(B0 vs B1 vs B2)는 **학습 seed 0/1/2 세 번** 돌려 평균과 범위를 같이 보고

## 7. 실행 순서와 비용

| 단계 | 내용 | API | 학습 (A100) |
|---|---|---|---|
| 0 | 코드: `--neg-fraction`, minimal-pair / near-miss-free 생성, 짝지은 bootstrap·matched-recall 스크립트 | 없음 | — |
| 0' | MASSIVE test 만들기 (내려받기 → 후보 → 라벨 → 선정 → 사람 검토 → 확정, 3.1). 어떤 모델 결과도 보기 전에 끝낸다 | 없음 | — |
| 1 | 실험 A 데이터 만들기 → A05, A20 학습 → dev 채점 | 없음 | 2회 |
| 2 | B1, B2 소규모 생성 → 검토 → 전체 생성 → 사람 검토 100개 | 있음 (dry-run 후 추정치 기록) | — |
| 3 | B1, B2 학습 (seed 0) → dev 채점 | — | 2회 |
| 4 | B0, B1, B2 seed 1·2 추가 | — | 6회 |
| 5 | **모든 모델 확정 후** BFCL·MASSIVE 각 1회 채점 (생성 + probs), 공식 210 채점 | — | — |
| 6 | 결과 정리 (이 문서 8절, README) | — | — |

- 학습 1회 시간은 아직 안 잼 (기록할 것). 총 학습 10회
- 1단계(비율)만으로도 통신학회 원고의 분석 파트가 된다. 2단계 이후는 ICLR 워크숍 쪽

## 8. 결과 (돌린 뒤 채움)

| 모델 | dev pos / neg | dev AUROC | BFCL 거절@recall90 | BFCL AUROC | BFCL near-miss | MASSIVE 거절@recall90 | MASSIVE AUROC | MASSIVE near-miss |
|---|---|---|---|---|---|---|---|---|
| 공개 모델 | 56.8% / 39.2% | 0.944 | | | | | | |
| A00 (MSP) | 89.8% / 0% (greedy) | 0.991 | | | | | | |
| A05 | | | | | | | | |
| A20 | | | | | | | | |
| OE (MSP) | 89.0% / 0% (greedy) | 1.000 | | | | | | |
| A50 = B0 | 88.8% / 99.8% | 1.000 | | | | | | |
| B1 | | | | | | | | |
| B2 | | | | | | | | |

## 9. 아직 정하지 않은 것

- MASSIVE test 사람 검토 (Claude 검토만 끝남). 검토로 바뀌면 모델 결과를 보기 전에 반영
- recall 기준 90% 외에 다른 값(예: 공개 모델의 기본 recall)도 같이 보고할지
- B2 에서 편집 거리 기준값, 사람 검토 합격선 90% 가 적절한지 (소규모 실행 후 정함)
- 음악 함수 과잉 거절 관련: 현재 negative 범주 7번에 "music on the phone itself" 가 있고, train positive 음악 질의 98/100 이 서비스·플레이리스트를 명시한다.
  이건 negative 문제가 아니라 **positive 쪽 표현 다양성** 문제일 수 있다 (추정). 이번 실험에서는 positive 를 고정하므로 다루지 않고, 필요하면 별도 실험 C 로 둔다
- 실험 C 파일럿 (2026-11-22, 논문에 없는 추가): positive 를 시작 단어("Uhm," "Hmm," "You know," 등 8개)로 시작하게 생성한 뒤 잘라내기 (`generate.py --openers`).
  함수 3개 × 90개, 말투·후보·seed 같게 두고 비교. 문장 첫 단어 종류만 늘었고 (24 → 37), 단어 다양성·기존 train 과의 유사도는 거의 그대로 (0.336 → 0.325).
  말투 조건(STYLES)이 결과를 좌우하고 시작 단어는 앞부분만 바꾼다. 단독으로는 효과가 작음 → 실험 C 를 한다면 상황·페르소나처럼 내용을 바꾸는 쪽을 함께 검토.
  결과: `data/raw/opener_pilot_{base,fill}/`, 비교 `data/raw/opener_pilot_fill/compare.txt`

## 10. 변경 기록

| 날짜 | 바꾼 것 | 이유 |
|---|---|---|
| 2026-11-18 | 최초 작성 | |
| 2026-11-18 | 두 번째 독립 test 출처를 MASSIVE 로 정함 (3절·3.1·7절·8절, 9절 항목 정리) | BFCL 이 설계 전에 본 셋이라 완전히 깨끗하지 않고 near-miss 가 약 23개뿐. ToolBench(OpenBMB·SambaNova)도 검토했으나 질의가 RapidAPI 전용·호출 여러 번이라 positive 와 near-miss 가 거의 없어 제외 |
| 2026-11-18 | MASSIVE 후보를 "관련 의도만" → "test 파티션 전체" 로 바꿈 (3.1) | 의도 라벨에 잡음이 있어 다른 의도 속 positive 를 놓치고, 잡담·계산 negative 가 빠지기 때문. 모델 결과를 보기 전 결정 |
| 2026-11-18 | MASSIVE test 확정 (465개), 지표 스크립트 `src/refusal_metrics.py`, Colab 노트북 08 추가 | 3.1 실행. 라벨 규칙은 MASSIVE_TEST.md 2절, 모델 결과를 보기 전에 정함 |
| 2026-11-18 | **기준 모델(ours = A50·B0, 공개 모델)의 MASSIVE 결과를 봤다** (MASSIVE_TEST.md 결과 절) | 7절 5단계보다 먼저 채점함. 이후 실험 A·B 의 데이터·설정을 이 결과로 바꾸지 않는다. dev 문턱값이 MASSIVE 로 옮겨지지 않는 문제가 보였지만 6절 주 지표는 아직 바꾸지 않음 |
| 2026-11-22 | 실험 A00 추가 (4.1절): negative 0% + MSP 거절. 예측을 돌리기 전에 기록 | 연구 방향 논의 중 나온 아이디어. MASSIVE 결과를 본 뒤의 추가라서, MASSIVE·BFCL 채점은 7절 5단계까지 미룬다 |
| 2026-11-22 | **A00 결과를 본 뒤** MSP 점수 규칙 수정: 함수 토큰을 안 고른 출력은 0 대신 그 단계 상위 5개의 함수 토큰 확률로 계산 (`src/refusal_metrics.py`) | A00 이 negative 24개에서 함수 이름을 지어냈는데 0 이면 "가장 확신한 호출" 로 세져 점수의 뜻과 반대. irr 점수 규칙은 그대로. 수정 전 dev AUROC 0.931, 수정 후 0.991. 노트북 09 출력은 수정 전 숫자 |
| 2026-11-22 | 실험 OE 추가 (4.2절): negative 를 Outlier Exposure loss 로 학습 + MSP 거절. 예측을 돌리기 전에 기록 | 매핑 가설(거절을 학습 negative 종류의 매핑으로 외운다)에서 나온 처방. A00 결과를 본 뒤의 추가 |
| 2026-11-22 | 실험 X 추가 (4.3절): negative 범주 하나(writing / smart_home) 빼고 token·OE 학습. 범주 라벨 `data/neg_categories.json`, 채점 `src/negcat_report.py`. 예측을 돌리기 전에 기록 | 매핑 가설 직접 검증. 뺄 범주는 기존 ours·A00 의 범주별 결과를 보고 고름 (먼 범주 대조군 + near-miss 시험대) |
| 2026-11-22 | `OETrainer` 수정: `--grad-accum` 을 쓸 때 loss 를 누적 횟수로 나누게 (`model_accepts_loss_kwargs = False`). 노트북 10·11 은 A100 80GB 가 아니면 멈춤 | 고치기 전엔 누적 시 OE 모델의 실제 lr 이 누적 횟수배. 노트북 10 첫 실행은 40GB 런타임에서 OOM 으로 학습 전에 멈춰 결과에 영향 없음. 학습은 계속 batch 16 한 번에 (ours 와 같은 조건) |
| 2026-11-22 | OE 결과를 본 뒤 분석 추가: 공식 positive 의 거절 그룹별 train negative 유사도 (`src/neg_similarity.py`, 4.2절) | A50 만 거절한 positive 가 매핑으로 설명되는지 보려고. 사전에 계획한 분석이 아님 |
| 2026-11-22 | 실험 X 결과 기록 (4.3절). smart_home 을 뺀 token 모델이 그 범주를 45/50 거절해 예측(25 이하)이 빗나감. 놓친 5개 문항 분석은 결과를 본 뒤 추가 | 미리 정한 기준대로 "여집합 쪽" 으로 보고 |
| 2026-11-22 | 실험 S 추가 (4.4절): 같은 문장을 말투 5가지로 다시 써서 학습·채점. 예측과 판정 규칙을 돌리기 전에 기록 | 실험 X 결과를 본 뒤. 거절이 의미보다 말투에 기대는지 (사용자 예측) vs 말투를 넓히면 처음 보는 말투에도 일반화되는지 가르려고 |
| 2026-11-25 | 실험 S 결과 기록 (4.4절). 뺀 말투 howto·fragment 에서 ours 가 이미 거의 틀리지 않아(차이 5%p 미만) 판정 안 함. form 말투에서만 ours negative 거절 82.4% | 미리 정한 규칙대로. form 분석은 결과를 본 뒤 추가 |
| 2026-11-25 | 실험 S 에 S_minus_form 추가 (사후 선택). `style_report` 판정에 positive 정확도 메운 비율 추가. 예측을 돌리기 전에 기록 | 4.4절 결과에서 차이가 5%p 넘은 말투가 form 하나뿐이라 원래 질문(일반화 vs 말투 암기)을 거기서 묻는다 |
| 2026-11-29 | 실험 S 심화 분석 추가 (4.4절, 결과를 본 뒤): 짝지은 bootstrap 구간, p_irr 확신도, form 실패의 원문 짝 비교, 칸 이름 가설을 "`topic` 단어 하나" 로 좁힘, 말투별 정확도의 데이터 문제(대소문자·요약된 본문). S_minus_form 보조 지표로 `topic` key 24개 추가 (돌리기 전) | form 실패 원인을 더 좁히고, S_minus_form 결과를 읽을 기준을 미리 적어 두려고 |
| 2026-11-30 | 노트북 13 에 4절 추가: 실험 S 모델 4개(S_all·S_minus_howto·S_minus_fragment·S_minus_form)를 우리 test 800·공식 210 으로 채점 (참고용). 예측을 돌리기 전에 기록 | 말투 test 만으로는 평소 문장 정확도와 공식 평가셋 결과를 몰라서 (사용자 요청). 공식 210 은 말투 선택에 쓴 셋이라 판정에는 안 씀 |
| 2026-12-07 | S_minus_form 결과 기록 (4.4절): form negative 거절 메운 비율 0.85 → **일반화**, positive 정확도 0.45 → 말투 암기 (경계). 우리 test 800·공식 210 참고 결과와 예측 비교 | 미리 정한 규칙대로. seed 흔들림(팀원 실험 ND-py, 브랜치 `exp/general-py`)을 고려한 재계산과 전체 정확도 메운 비율은 결과를 본 뒤 계산이라 참고로만 |
| 2026-12-10 | 실험 P 목적 변경 초안 (4.6.1절, P 를 돌리기 전): 주 판정을 "form 약점은 학습이 만들었나" (D) 에서 "외부 test 하락은 부풀림인가 난이도인가" (ours 와 P 의 AUROC 하락폭 차이) 로. 유효성에 우리 test AUROC ≥ 0.80 추가. D 는 참고로 계속 계산 | ND-py 재학습(seed 3개)에서 form 약점이 원래 ours 한 번의 결과로 드러나 원래 질문이 약해졌다. 논문 주장 "같은 생성기 test 는 부풀려져 있다" 에 난이도라는 다른 설명을 막는 대조군이 없다. P 결과는 아무도 보지 않음 |
| 2026-12-07 | 실험 P 추가 (4.6절): 학습 안 한 `google/gemma-2b-it` + 프롬프트(함수 21개 목록 + 예시 8개, 예시 묶음 3개). 코드 `src/prompt_only.py`, 노트북 14. 팀원의 `src/general.py` 를 브랜치 `exp/general-json` 에서 그대로 가져옴. 판정 규칙·예측을 돌리기 전에 기록 | 실험 G·ND 가 모두 같은 합성 데이터로 학습해서 "학습 때문인가" 를 답하지 못함. 발표 피드백(일반 에이전트와 비교) 대응 |
