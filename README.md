# Octopus v2 Reproduction

[Octopus v2: On-device language model for super agent](https://arxiv.org/abs/2404.01744) 의 functional token 방식을
코드 수준에서 이해하기 위한 소규모 재현 프로젝트.

## 환경 분담
- **랩탑**: 코드 작성, 데이터 생성(LLM API), 데이터 검증, 분석 (GPU 불필요)
- **Colab**: 모델 로드 / 학습 / 평가 (CUDA GPU 필요)
- 코드는 GitHub → Colab에서 `git clone`, 체크포인트는 Google Drive
- 최종 학습 데이터(`data/train.jsonl`, `data/test.jsonl`)는 작아서 git에 포함. 생성 중간 산출물(`data/raw/`)은 제외

## 진행 단계
세부 체크리스트는 [PLAN.md](PLAN.md) 참고.
| 단계 | 내용 | 환경 | 상태 |
|---|---|---|---|
| 0 | 공개 모델 `NexaAIDev/Octopus-v2` 추론 및 구조 관찰 (`notebooks/00_explore_octopus.ipynb`) | Colab | ✅ |
| 1 | 함수 명세 21개 (공개 모델 기준, `src/toy_api.py`) | 랩탑 | ✅ |
| 2 | 데이터 생성 (positive + negative) 및 검증 (`src/datagen/`) | 랩탑 | ✅ |
| 3 | 전처리: 특수 토큰 추가, 프롬프트 포맷, loss masking (`src/preprocess/`) | 랩탑 | ✅ |
| 4 | 학습 (Gemma-2B full fine-tuning, `src/train.py`) | Colab A100 80GB | ✅ |
| 5 | 평가 (함수 선택/인자 정확도, latency, `src/evaluate.py`) + 공식 평가셋 교차 평가 (`src/official_bench.py`) | Colab + 랩탑 | ✅ |
| 6 | Ablation. 실험 A00 negative 없이 학습 + softmax 거절 (`notebooks/09_exp_A00.ipynb`, 결과 있음), 실험 OE negative 를 "어느 함수도 아님"으로 학습 (`notebooks/10_exp_OE.ipynb`, 결과 있음), 실험 X negative 범주 하나 빼고 학습 = 매핑 가설 (`notebooks/11_exp_X_mapping.ipynb`, 결과 있음), 실험 S 같은 문장을 말투만 바꿔 학습 (`notebooks/12_exp_S_style.ipynb`, 실행 전) | Colab | 🔄 |

## 0단계에서 확인한 것 (공개 모델)
- 구조는 `GemmaForCausalLM`, vocab 256,022 = Gemma 256,000 + 특수 토큰 22개 (`<nexa_0>`~`<nexa_20>` = ID 256000~256020, `<nexa_end>` = 256021)
- 입력 임베딩과 출력층 크기 모두 `[256022, 2048]`
- `<nexa_end>` 에서 멈추지 않고 계속 생성하면 학습 타깃에 있던 `Function description: def ...` 까지 출력한다.
  이걸 이용해 토큰 번호 ↔ 함수 대응을 확인했고, HF 모델 카드의 `android_functions.txt` 순서와 일치했다
- 관련 없는 질의("Turn on bluetooth" 등)에는 `<nexa_20>` = `irrelevant_function()` 을 출력한다 → negative 샘플의 정답 형식

## 논문에서 확인한 설정
**프롬프트 / 타깃 포맷** (함수 설명까지 학습 타깃, 추론 시 `<nexa_end>`에서 중단)
```
Below is the query from the users, please choose the correct function and generate the
parameters to call the function.
Query: {query}
Response: <nexa_i>(param1, param2, ...)<nexa_end>
Function description: {function_description}
```
- 함수 N개 → `<nexa_0>` ~ `<nexa_N-1>` + `<nexa_end>` 추가, LM head를 N개 확장
- 데이터: API 20개(Android), API당 positive 1000, negative 는 "M = N = 1000" (API당인지 전체인지 논문 표현이 애매), Gemini로 생성 + 검증 후 재생성
- 학습: AdamW, lr 5e-5, warm-up 10 steps, linear scheduler, 3 epochs
- LoRA: r=16, alpha=32, `q_proj, k_proj, v_proj, o_proj, up_proj, down_proj`
- Weighted CE loss (특수 토큰 가중치↑)는 수렴만 빨라지고 최종 성능 차이 없음 → 벤치마크는 equal weight
- 데이터 양: API당 100~1000개 권장 (Octopus-0~3: 1K full / 1K LoRA / 500 / 100)

## 이 프로젝트에서 따르는 기준 (공개 모델 `NexaAIDev/Octopus-v2`)
논문과 공개 모델이 다른 부분은 공개 모델(HF 모델 카드)을 따른다.
- **프롬프트**: 모델 카드 예제 코드의 문구 그대로 (논문의 "choose" 대신 "call")
  ```python
  f"Below is the query from the users, please call the correct function and generate the parameters to call the function.\n\nQuery: {query} \n\nResponse:"
  ```
- **함수 명세**: 모델 카드의 `android_functions.txt` (20개) + `irrelevant_function` = `<nexa_0>` ~ `<nexa_20>`
  → `src/toy_api.py` (원문을 문자열로 그대로 보관)

## 데이터 생성에서 정한 것 (2단계, `src/datagen/`)
- 생성 모델: Gemini (`gemini-3.8-flash`), 논문 3.3절 흐름: 질의 생성 → 인자 생성 → 규칙 검사 + Gemini 검증 → 불합격 재생성
- 양: 함수당 positive 100 (논문 권장 최소), negative = positive 총수 (논문 "M = N")
- 정답은 공개 모델처럼 위치 인자: `<nexa_i>('a', 1)<nexa_end>`. 질의에 없는 인자는 함수 설명의 기본값으로 채움
- 질의에는 기본값 없는 인자의 정보가 모두 들어가게 생성 (번호·날짜를 모델이 지어내는 걸 배우지 않도록)
- (논문에 없는 추가) 이름·도시는 목록(`src/datagen/pools.py`)에서 균등하게 돌려 가며 후보로 주고, 전화번호는 코드로 생성.
  목록은 train/test 로 나눠서 test 의 이름·도시는 학습 때 한 번도 안 나온 값이 되게 함
- 질의에 "Hey Google" 같은 호출어는 쓰지 않음 (모델 이름 미정)
- (논문에 없는 추가) negative 는 train/test 를 따로 만들면 Gemini 가 같은 질문을 반복해 test 의 41% 가 train 과 겹쳤다.
  그래서 범주 8개 × 세부 주제를 돌려 가며, 이미 만든 질의를 보여 주면서 하나의 풀(2,794개)로 만든 뒤 범주별로 고르게 나눈다 (`negatives.py`)
- **한계**: 날짜는 질의에 연도까지 명시한다. 추론 프롬프트에 오늘 날짜가 없어서 "내일", "다음 주" 같은 상대 날짜는 정답을 정할 수 없기 때문.
  공개 모델도 이런 질의엔 임의 날짜를 출력한다.

## 데이터 생성 실행 방법
```bash
pip install google-genai python-dotenv
cp .env.example .env          # GEMINI_API_KEY 채우기
python -m src.datagen.generate --dry-run --functions create_calendar_event   # 프롬프트만 확인 (키 불필요)
python -m src.datagen.generate --run train --split train --per-function 100 --negatives 2000 --seed 0
python -m src.datagen.generate --run test  --split test  --per-function 20  --negatives 400  --seed 1
python -m src.datagen.negatives --run negatives_v2 --train 2000 --test 400   # negative 는 하나의 풀에서 생성 후 분할
python -m src.datagen.build_dataset --train-run train --test-run test --negatives-run negatives_v2
```
- 단계별 결과는 `data/raw/<run>/` (질의, 검증 결과, 탈락 사유, 비용 기록, 사람 검토용 `review.csv`). 같은 `--run` 으로 다시 실행하면 끝난 단계는 건너뜀
- 최종 파일 한 줄 형식:
  ```json
  {"kind": "positive", "function": "take_a_photo", "token_id": 0, "query": "Take a selfie", "args": {"camera": "front"}, "call": "<nexa_0>('front')<nexa_end>"}
  ```
  `test.jsonl` 에는 `seen_in_train` (train 에 같은 질의가 있는지)이 추가된다.
  흔한 문장은 실사용에서도 반복되므로 빼지 않고 표시만 하고, 5단계에서 전체 점수와 `seen_in_train=false` 점수를 둘 다 본다
- 파일 구성: `generate.py`(파이프라인) · `prompts.py`(Gemini 프롬프트) · `validate.py`(인자 규칙, 정답 문자열) · `pools.py`(이름·도시·전화번호 후보) · `llm.py`(Gemini 호출, 재시도, 비용 집계) · `negatives.py`(negative 풀 생성·분할) · `build_dataset.py`(train/test 합치기)

## 전처리에서 정한 것 (3단계, `src/preprocess/`)
**토큰 추가** (`tokens.py`, 확인: `python -m src.preprocess.tokens`)
- `<nexa_0>`~`<nexa_20>`, `<nexa_end>` 22개를 공개 모델과 같은 방식(`special=True`, `normalized=False` 인 특수 토큰)으로 원래 사전 뒤에 붙인다
- `google/gemma-2b` 토크나이저에 추가한 결과를 공개 모델 토크나이저와 비교: 크기 256,022, 토큰 번호 256000~256021, train 4,000개 토큰화 결과 모두 같음.
  사전 전체에서 다른 건 우리 토큰과 무관한 255999번 이름 하나뿐 (지금 `gemma-2b`: `<unused99>`, 공개 모델: `<start_of_image>`)
- 특수 토큰이라 `decode(..., skip_special_tokens=True)` 하면 `<nexa_*>` 가 지워진다 → 평가 때는 이 옵션을 끈다
- Gemma-2B 는 임베딩이 256,000칸이라 256,022칸으로 늘린다 (`resize_embeddings`, 모델이 필요해서 4단계에서 실행)
- **새 토큰 22칸의 시작값**: 논문에 초기화 방법이 적혀 있지 않다 (공개 모델에는 학습 후 값만 있어서 알 수 없음).
  그래서 transformers 가 칸을 늘릴 때 넣는 기본값(`mean_resizing=True`: 기존 단어 벡터들의 평균·공분산을 따르는 정규분포에서 뽑기)을 쓴다.
  버전마다 기본값이 바뀔 수 있어 코드에 직접 적었다. 다른 방식(함수 설명 단어 벡터 평균 등)과의 비교는 6단계 ablation 에서 한다
  - 논문 3.2절은 초기값 대신 학습으로 뜻을 배운다고 설명한다 (word2vec 처럼 주변 문맥으로. 타깃 뒤 `Function description` 이 그 문맥 역할을 한다는 건 추정)
- **loss 가중치**: 논문 벤치마크 모델처럼 모든 토큰 가중치 1 (위 "논문에서 확인한 설정"의 Weighted CE loss 항목)

**프롬프트 포맷** (`prompt.py`, 확인: `python -m src.preprocess.prompt`)
- 문제 부분은 모델 카드 예제 코드 원문: `...call the function.

Query: {query} 

Response:`
- 정답 부분: `" " + call + "

Function description: 
" + DESCRIPTIONS[token_id] + "

" + <eos>`
  - 0단계 공개 모델 출력 모양을 따랐다 (맨 앞 공백, `Function description: ` 뒤 줄바꿈, 끝의 `

<eos>`). 학습 데이터도 이 모양이었다는 건 추정.
    논문 3.1절 형식(줄바꿈 1개)과 다르며 공개 모델을 따른다
  - 0단계 노트북의 공개 모델 출력 20개와 대조: 19개 일치 (끝까지 생성된 2개는 `<eos>` 까지 완전 일치).
    나머지 1개는 공개 모델이 `<nexa_1>` 뒤에 다른 함수 설명을 쓴 모델 쪽 실수
  - 정답에 `Function description` 을 넣는다 (논문·공개 모델 둘 다). 빼는 버전은 6단계 ablation
- 이걸 맞추다가 `toy_api.py` 의 `irrelevant_function` 설명에서 빈 줄의 공백 2칸이 빠진 걸 찾아 공개 모델 출력 원문대로 고쳤다
- 문제와 정답을 따로 토큰으로 바꿔 이어 붙이고, 정답 시작 위치(`prompt_len`)를 남긴다 (3-3 loss masking 에서 사용).
  글 전체를 한 번에 바꾼 결과와 train 4,000 / test 800 모두 같음
- 변환된 데이터를 파일로 저장하지 않는다. 몇 초면 끝나서 학습 시작할 때 이 함수로 바로 바꾼다 (양식을 고쳤을 때 파일을 다시 만드는 걸 잊는 실수 방지)
- 길이 (Gemma 토큰, `<bos>`·`<eos>` 포함): train 최소 89 / 중앙 111 / 최대 351, test 최대 335

**loss masking** (`masking.py`, 확인: `python -m src.preprocess.masking`)
- `labels` = `input_ids` 복사 후 문제 부분(앞의 `prompt_len` 개)을 -100 으로 덮는다. -100 은 PyTorch `CrossEntropyLoss` 의 `ignore_index` 기본값
- 채점 범위는 정답 전체: ` <nexa_N>(...)<nexa_end>` + `Function description` + `<eos>`. 가중치는 모두 1
- `labels` 를 직접 한 칸 밀지 않는다 (transformers CausalLM 이 안에서 민다)
- 묶음은 오른쪽을 `<pad>` 로 채우고 pad 자리는 `labels` -100, `attention_mask` 0 (`collate`)
- 확인: 채점 부분을 글자로 되돌리면 정답 글과 같음 (train 4,000 / test 800 모두), 채점 첫 토큰은 모두 `▁` 다음 `<nexa_N>`

## 학습에서 정한 것 (4단계, `src/train.py`, `notebooks/04_train.ipynb`)
- 조건: 함수당 100개 + full model training = 논문 표 2 의 **Octopus-3** (논문 표 1 정확도 98.1%)
- 논문 3.4절 그대로: AdamW, lr 5e-5, warm-up 10 steps, linear scheduler, 3 epochs. loss 가중치 모두 1
- (논문에 없는 추가) batch size 16 → 250 step/epoch, 총 750 step. weight decay 0
- GPU: Colab **A100 80GB** (고용량 RAM 런타임, 약 6.77 컴퓨팅 단위/시간). 40GB A100 에서는 일반 AdamW 가 메모리에 안 들어가서
  (모델 9.3 + 기울기 9.3 + AdamW 18.7 GiB) 80GB 를 쓴다. 메모리 옵션 없이 batch 16 그대로, 최대 67.3 GiB, 약 1.6 step/초 (750 step ≈ 8분)
- 가중치는 fp32 로 두고 계산만 bf16 (작은 lr 의 갱신이 bf16 반올림에 묻히지 않게). 저장은 bf16
- 중간 체크포인트는 저장하지 않는다 (full 학습은 옵티마이저 포함 수십 GB). 끝나면 모델·토크나이저·loss 기록을 같이 저장
- 학습 코드는 `.py` 에 두고 노트북은 `git clone` 후 실행만 한다. 랩탑에서 작은 무작위 Gemma(`--tiny`)로 끝까지 도는지 먼저 확인
- 결과 (`MyDrive/octopus_v2/runs/full`, 모델·토크나이저·`log_history.json`):
  - 학습 전 loss: 정답 자리 평균 1.97, 그중 `<nexa_*>` 자리 20.3 (새 단어라 확률 거의 0), 나머지 1.70
  - train loss 1.3 (10 step) → 0.05 (80) → 0.02 (1 epoch) → 0.004 (2 epoch) → 0.001~0.002 (3 epoch).
    epoch 경계(250, 500)마다 한 번 더 떨어진다 = 본 문장을 다시 보며 외우는 효과도 섞임 → 일반화는 5단계 `seen_in_train=false` 로 확인
  - test 6개 생성 (사진 3 + negative 3) 모두 정답과 글자까지 일치, `<nexa_end>` 에서 멈춤. 쉬운 함수만 본 것이라 정확도는 5단계에서

## 평가에서 정한 것 (5단계, `src/evaluate.py`, `notebooks/05_eval.ipynb`)
- test 800개 (positive 400 = 함수 20개 × 20, negative 400). `seen_in_train=true` 는 positive 32개뿐
- 생성: 한 번에 1개씩, greedy, `<nexa_end>`/`<eos>` 에서 멈춤, `max_new_tokens=128` (정답 최대 70토큰)
- 채점: 생성된 글의 첫 `<nexa_end>` 까지만 본다. 한 줄마다 형식 / 함수 선택 / 인자 / 정답 중 하나로 분류
  - **전체 정확도(대표 숫자)**: 함수와 인자가 정답과 값·타입까지 같아야 정답 (`70` ≠ `70.0`). 따옴표 종류나 이름 붙인 인자는 상관없음
  - 인자가 틀렸을 때 `validate.check_args` 로 "규칙은 지킨 다른 값"과 "규칙 위반"을 나눈다
  - (논문에 없는 추가) 느슨한 정확도: 문자열 인자의 대소문자·연속 공백·끝 문장부호(.!?) 무시, 숫자 int/float 무시
- 지연 시간: 예열 5번 뒤, 토큰화 ~ 생성 끝 (`cuda.synchronize`), 모델 로드 제외. bf16, 양자화 없음, attention 은 sdpa
  (논문은 flash attention. 같은 계산 방식이지만 패키지가 다름)
- (논문에 없는 추가) 기준점으로 공개 모델 `NexaAIDev/Octopus-v2` 도 같은 코드·같은 test 로 평가
- (논문에 없는 추가) 오답 분석용으로 `src/probs.py` 가 같은 조건으로 다시 생성하며 단계마다 softmax 상위 5개 토큰·확률을
  `probs.jsonl` 에 저장 (test 전체). 함수 토큰 앞에 공백 토큰이 올 수 있어 처음 함수 토큰을 고른 단계를 따로 기록
- 평가 정답은 결과를 본 뒤 고치지 않는다 (점수를 맞추는 셈이 되므로). 라벨 문제는 아래처럼 기록만 한다

**결과** (Colab A100 40GB, `MyDrive/octopus_v2/runs/eval/{ours,public}/`: `preds.jsonl`, `scored.jsonl`, `summary.json`, `errors.csv`)

| | 우리 모델 | 공개 모델 | 논문 Octopus-3 |
|---|---|---|---|
| 전체 정확도 ★ | **94.25%** | 48.00% | 98.095% |
| `seen_in_train=false` 만 | 94.01% | 47.01% | |
| 함수 선택 정확도 | 99.38% | 66.50% | |
| 인자 정확도 (함수 맞힌 positive 중) | 89.65% | 60.53% | |
| positive / negative | 88.75% / 99.75% | 56.75% / 39.25% | |
| 느슨한 정확도 | 96.12% | 52.00% | |
| 지연 시간 중앙값 / 90% | 0.092 / 0.376초 | 0.203 / 0.466초 | 0.38초 |

- 지연 시간 중앙값은 절반을 차지하는 negative(정답 4토큰, 약 0.09초)에 끌려 내려간다. positive 는 생성 진행 출력 기준 약 0.13~0.45초 (인자가 길수록 느림).
  논문 0.38초가 어떤 질의의 평균인지는 논문에 없어서 직접 비교는 어렵다
- 논문과의 차이(98.095% vs 94.25%)는 우리 test 정답 품질 영향이 크다 (아래). 논문 평가 데이터는 사람이 정답을 붙였다 (논문 4.1절)

**우리 모델 오답 46개 검토** (분류는 사람이 읽고 판단한 것)
- 결과 종류: 인자 41 (`valid_but_different` 39, `count_mismatch` 2), 형식 4, 함수 1.
  함수 선택 정확도 99.38% 에는 형식 오류 4개도 함수 오답으로 세지므로, 실제로 함수를 잘못 고른 건 1개
- 46개 모두 `seen_in_train=false`. 학습 때 본 질의 32개는 모두 정답
- 내용별:

  | 종류 | 개수 | 예 |
  |---|---|---|
  | 대소문자·끝 마침표만 다름 | 15 | 정답 `'luca abebe'` / 생성 `'Luca Abebe'` |
  | 정답 자체가 애매·불일치 | 18 | 같은 "Anker Soundcore speaker" 질의에 정답이 `'Anker Soundcore'` (283, 293번) 와 `'Anker Soundcore speaker'` (298번) 로 다름. 검색어 범위, 이메일 본문에 정답만 인사말을 덧붙임 |
  | 따옴표 실수 (형식 오류) | 4 | `'Dad's AirPods'` (정답 `"Dad's AirPods"`). train 에 이런 정답이 positive 2,000개 중 42개뿐이고, test 11개 중 4개를 틀림 |
  | 진짜 실수 | 9 | 처음 보는 이름 옮겨 쓰기 실패 (`'new york'`→`'york'`, `'hiroshi'`→`'hirofi'`, 전화번호 숫자 누락), "public transit" 인데 `'walking'`, 인자 빠뜨림 2, 함수 오답 1 ("Samsung TV 볼륨" → `set_volume`) |

- 대소문자 불일치는 2단계 데이터 생성 때 Gemini 가 정답을 만드는 규칙이 흔들린 것 (연락처 이름은 질의대로 소문자, 일정 제목은 첫 글자 대문자로 바꿈)

**공개 모델 48% 해석**: 공개 모델이 약해서라기보다 우리 test 가 공개 모델 학습 데이터와 분포가 달라서다. 원인은 두 가지
- 정답 표기 규칙 차이: 온도 `70` (우리 정답은 함수 설명의 `float` 를 따라 `70.0`, 그래서 20개 모두 오답), 전화번호에 공백·하이픈 유지,
  시간 `'7:15'`·`'7 AM'` (정답 `HH:MM`), 기본값 있는 인자 생략 (`'en'`)
- 진짜 약점: negative 정확도 39%. 우리 negative 의 상식 질문("첫 근대 올림픽 개최국은?")에 함수를 부른다 (`search_youtube_videos` 96번).
  공개 모델 학습 데이터에 이런 negative 가 없었던 것으로 보인다 (추정). 질의에 없는 값을 지어내기도 한다 (`'Michael Brown', '+12345678900'`)
- 반대로 우리 모델은 test 와 같은 방법으로 만든 train 으로 학습했으므로 유리한 비교다
- 공개 모델의 우리 negative 범주별 정확도: 추천·조언 8%, 잡담 12%, 글쓰기·창작 16%, 상식 18% /
  계산·단위 변환 60%, 목록에 없는 스마트홈 60%, 목록에 없는 폰 설정 64%, 목록에 없는 앱·서비스 76%.
  "폰에 시키는 일인데 지원 안 함"은 어느 정도 거절하고, "애초에 명령이 아닌 말"은 거의 다 함수를 부른다

## 공식 평가셋으로 교차 평가 (논문에 없는 추가, `src/official_bench.py`, `notebooks/06_eval_official.ipynb`)
**공식 평가셋**: 모델 카드에 링크된 `android_benchmark.xlsx` (모델 카드: "manually verified")
- 210개 = 함수 20개 × 10 + `irrelevant_function` 10. negative 는 4.8% (우리 test 는 50%)
- 논문 표 1 의 평가셋이 맞다: 엑셀에 기록된 Octopus 판정의 T 개수가 표 1 과 같다 (209/210 = 99.524%, 208/210 = 99.048%, 206/210 = 98.095%).
  논문 4.1절은 "relevant queries 를 뽑아 사람이 정답을 붙였다"고만 써서 negative 가 없는 것처럼 읽히지만, 실제로는 10개 있다
- negative 10개는 전부 "폰에 시키는 일인데 목록에 없는 것" (배터리 절약, 화면 분할, 저장 공간 확인, Google 번역 등). 잡담·상식·추천·창작은 없다
- positive 질의에 정답 형식이 대부분 이미 들어 있다: 시간 `17:15` (10개 모두 24시간제), 전화번호 `+913322667890` (공백 없음),
  일정 `'2024-01-10-18-00'` (10개 중 9개), 뉴스 언어·블루투스 timeout 은 항상 명시, 값은 따옴표로 표시 (질의의 53%, 우리 test 5%)
- 엑셀은 git 에 넣지 않는다 (CC-BY-NC). `python -m src.official_bench convert` 가 내려받아 `data/raw/official/official_test.jsonl` 로 바꾼다.
  정답은 엑셀 그대로 (중복 질의 6개 포함, 우리 RULES 를 어기는 정답 `'+12345678900,555'` 1개도 그대로)

**nexa 채점 기준은 우리보다 관대하다** (`python -m src.official_bench check`: 엑셀의 Octopus 출력을 우리 채점기로 다시 채점)

| 모델 (논문 표 1) | nexa 판정 (= 논문 숫자) | 같은 출력, 우리 엄격 | 우리 느슨 |
|---|---|---|---|
| Octopus-0 | 99.524% | 92.857% | 92.857% |
| Octopus-1 | 99.048% | 92.381% | 93.810% |
| Octopus-2 | 99.048% | 89.048% | 89.524% |
| Octopus-3 | 98.095% | 89.048% | 89.524% |

- nexa 는 T, 우리는 오답: 따옴표가 깨져 읽을 수 없는 출력 (`'Here's what's new'`), `72.0`(정답 `72`), `true`, 검색어·장소 이름 범위,
  바꿔 쓴 이메일 본문, 값이 반대인 출력 1개 ("뒷문 잠가 줘"에 `'open'`)
- 그래서 논문 숫자와 우리 엄격 정확도는 직접 비교하지 않는다. 비교는 같은 채점기로 매긴 숫자끼리

**결과** (Colab A100 40GB, 커밋 `99b2e7a`, `MyDrive/octopus_v2/runs/eval_official/{ours,public}/`)

| 엄격 정확도 | 우리 test (800) | 공식 test (210) |
|---|---|---|
| 우리 모델 | **94.25%** | **69.05%** (느슨 73.81%) |
| 공개 모델 | 48.00% | **92.86%** (느슨 92.86%) |

| 공식 test 세부 | 우리 모델 | 공개 모델 |
|---|---|---|
| 함수 선택 정확도 | 89.52% | 97.14% |
| 인자 정확도 (함수 맞힌 positive 중) | 75.84% | 95.36% |
| positive / negative | 67.50% / 100% | 92.50% / 100% |
| 지연 시간 중앙값 / 90% | 0.221 / 0.485초 | 0.236 / 0.526초 |

- **각자 자기 분포에서만 잘한다.** 두 모델 모두 상대 쪽 test 에서 크게 떨어진다
- 공개 모델 출력 210개가 엑셀의 Octopus-0 출력과 **210개 모두 글자까지 같다** → 공개 모델 = Octopus-0, 우리 생성 코드가 nexa 환경을 재현한다.
  모델 카드의 99.5% 는 이 출력을 nexa 가 눈으로 채점한 숫자

**우리 모델 오답 65개** (분류는 사람이 읽고 판단한 것)

| 종류 | 개수 | 예 |
|---|---|---|
| 진짜 positive 를 거절 (`missed_call`) | 17 | 질문 형태 요청 ("**How do I** send a … message to Lisa?", "**Is it going to be** sunny in Rio…?"), 동사·앱 이름 없는 요청 ("Highlights from the 2023 World Cup final"), "Google **Home** device". 인자는 맞게 뽑고 함수 토큰만 `<nexa_20>` 을 고른 경우 5개 (`<nexa_20>('Hulu', 'MasterChef')`) |
| 온도 `72.0` (정답 `72`) | 9 | 느슨 채점에서는 맞음 |
| 질의에 정답 형식이 이미 있을 때 인자 누락 | 6 | `'2024-01-10-18-00'` 이 든 질의에 제목을 빠뜨리거나 `<nexa_12>()`, 양식형 질의 "Name: Bella Italia, Phone: …" 에 `<nexa_9>()` |
| 기준이 애매 | 약 20 | 이메일 본문을 바꿔 씀 7, 검색어·장소 범위 (`'tutorials on Python…'`, `'British Museum'`) |
| 진짜 실수 | 약 13 | `'mand'` (정답 `'zh'`), 전화번호 숫자 누락, 종료 시간 `10-00` (10 PM), 음악 서비스 자리에 `'Google Nest Audio'`, 따옴표 깨짐 2 |

- 거절 17개는 우리 negative 에 추천·조언·상식 "질문"이 많아서 질문처럼 생긴 요청을 거절하도록 배운 것으로 보인다 (추정).
  공개 모델이 우리 상식 질문에 함수를 부른 것과 반대 방향
- 형식이 갖춰진 값을 옮기지 못한 건 우리 train 이 "January 15" 같은 말을 변환하는 연습만 시켰기 때문으로 보인다 (추정)

**해석**: 논문은 negative 를 "관련 없는 질의" 정도로만 설명했고 (생성 방법·예시 없음), 질의 말투와 정답 표기도 정해 두지 않았다.
그래서 같은 논문을 따라도 두 팀의 데이터 분포가 달라졌고, 각 모델은 자기 분포의 test 에서만 높은 점수를 낸다.
positive 의 "함수 고르기"도 말투가 다르면 흔들린다 (우리 모델 공식 test 함수 선택 89.5%)

**정답 규칙 충돌 (결정 필요)**: 온도 정답이 공식 평가셋은 정수 `69`, 우리는 함수 설명의 `float` 를 따라 `70.0`.
CLAUDE.md 기준(공개 모델을 따른다)이면 정수가 맞지만, 바꾸면 train 도 다시 만들어야 해서 보류

**남은 것**
- 사람 채점: 두 모델의 `errors.csv` 를 같은 기준으로 본다. 기준은 결과를 보기 전에 먼저 적는다
- 공식 test 를 보고 train 을 고치면 공식 test 는 더 이상 공정한 시험이 아니다. 고친다면 제3의 test (다른 회사 LLM 이 논문·모델 카드만 보고 만든 것) 로 확인한다

## 실험 A00: negative 없이 학습 + softmax 로 거절 (논문에 없는 추가, `notebooks/09_exp_A00.ipynb`)
설계와 돌리기 전 예측은 [EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md) 4.1절.

- **묻는 것**: `<nexa_20>`(irrelevant_function)을 negative 로 학습하는 게 거절에 도움이 되나, 아니면 negative 의 말투가 경계를 오염시키나
- **학습**: `data/train.jsonl` 의 positive 2,000개만 (`python -m src.train --only-kind positive`). 나머지 설정은 4단계와 같다 (3 epoch → 375 step)
- **거절 방법**: `<nexa_20>` 을 배운 적이 없으므로, 함수 토큰 단계에서 **MSP = 1 − (함수 20개 중 최대 확률)** 이 문턱값 이상이면 거절로 본다
  (Maximum Softmax Probability, Hendrycks & Gimpel 2017. OOD 탐지의 기본 기준선)
- **채점** (`src/softmax_score.py`): 우리 test(800)와 공식 210 에서
  - greedy 출력의 정답 유무 (`src.evaluate score`, 기존과 같음)
  - 문턱값 적용 정답: dev(우리 test) positive 의 90% 가 거절되지 않는 문턱값을 dev 에서 정하고, 점수가 그 이상이면 거절로 바꿔 다시 채점
  - softmax 확률: 결과 종류별 확률 중앙값, 점수 구간별 positive/negative 분포, 가장 확신한 오답
  - 같은 채점을 기존 ours·공개 모델에도 한다 (`<nexa_20>` 확률과 MSP 둘 다). 차이의 95% 구간은 `src/refusal_metrics.py` (`--model 이름:msp`)
- **결과 위치**: Drive `runs/A00/` (모델), `runs/eval/<모델>/`, `runs/eval_official/<모델>/` 의 `softmax_<점수>_scored.jsonl`(문항별), `softmax_<점수>_summary.json`
- MASSIVE·BFCL 은 설계 문서 7절 규칙대로 모든 실험 모델이 정해진 뒤 채점한다
- **결과** (2026-11-22, seed 0 한 번. 예측 대조는 EXPERIMENT_DESIGN.md 4.1절, 정리 아티팩트 https://claude.ai/artifact/514GReWrmTpqXKKBCxUQW5)

  | | dev AUROC | dev greedy pos / neg | dev 문턱 적용 | 공식 210 AUROC | 공식 210 greedy pos | 공식 210 positive 거절 |
  |---|---|---|---|---|---|---|
  | A00 (MSP) | 0.991 | 89.8% / 0% | 88.5% | 0.998 | 75.5% | 0 / 200 |
  | ours (`<nexa_20>`) | 1.000 | 88.8% / 99.8% | 90.1% | 0.994 | 67.5% | 17 / 200 |
  | 공개 모델 (`<nexa_20>`) | 0.944 | 56.8% / 39.2% | 70.1% | 1.000 | 92.5% | 0 / 200 |

  - "dev 문턱 적용" 은 dev positive 의 90% 가 통과하는 문턱값을 dev 에 그대로 쓴 값이라 낙관적이다
  - negative 를 하나도 학습하지 않아도 같은 생성기 test 에서는 MSP 하나로 거의 다 가른다 (`<nexa_20>` 학습이 더해 준 AUROC 는 0.009)
  - A00 이 dev 문턱값 뒤에도 호출한 negative 13개 중 12개가 near-miss (연락처 수정 → create_contact, 손전등 밝기 → 화면 밝기 등). 1개는 "volume" 단어만 겹친 수학 질문. 분류는 문항을 읽고 정함 (test 에 negative 유형 라벨 없음)
  - greedy 로는 ours 가 공식 210 의 낯선 말투 positive 17개를 거절했고 A00 은 0개 (그중 12개는 A00 이 인자까지 정답). 단 A00 은 문턱이 있어야 거절할 수 있고, dev 문턱값을 옮겨 쓰면 A00 42개 / ours 65개를 거절한다. 과잉 거절이 줄어든 것이지 없어진 것은 아니다 (해석은 추정)
  - dev 문턱값을 공식 210 에 옮기면 A00 positive 60%, ours 51% 만 통과. 문턱값 이식 실패는 확률 하나로 거절하는 방식의 공통 한계
  - A00 은 모르는 요청에 함수 이름을 지어낸다 (`botanical('...')`, dev negative 24개). 이 경우의 MSP 점수 규칙을 결과를 본 뒤 고쳤다 (EXPERIMENT_DESIGN.md 10절). 노트북 09 출력은 고치기 전 숫자 (dev AUROC 0.931)
  - 문항별 결과 랩탑 복사본: `data/raw/eval/A00/`, `data/raw/eval_official/{A00,ours,public}/` (`softmax_*_scored.jsonl`, `softmax_*.txt`)


## 실험 OE: negative 를 "어느 함수도 아님"으로 학습 (논문에 없는 추가, `notebooks/10_exp_OE.ipynb`)
- **노트북 역할**: ours 와 같은 train 4,000개로 학습하되 negative 의 loss 만 바꾼다 (`--neg-loss oe`). 학습 후 우리 test·공식 210 을 정답 + softmax 로 채점하고 ours·A00 과 나란히 본다
- **바꾸는 것**: ours 는 negative 정답이 `<nexa_20>` (거절을 21번째 함수처럼 외움). OE 는 negative 에서 함수 토큰 20개 확률이 고를수록 loss 가 작다 (Outlier Exposure, Hendrycks 외 2019). 거절은 A00 처럼 MSP 문턱값
- **왜**: 거절을 "학습 negative 종류 → `<nexa_20>`" 매핑으로 외운다는 가설 (추정). 외울 거절 클래스를 없애면 함수 쪽 경계를 배우는지 본다
- **설계·예측**: EXPERIMENT_DESIGN.md 4.2절 (돌리기 전에 기록)
- **런타임**: A100 **80GB** 필요 (노트북 10·11 은 40GB 면 준비 셀에서 멈춘다). 40GB 는 fp32 가중치·기울기·AdamW 상태만 약 40GB 라 batch 를 줄여도 안 들어가고, 8-bit Adam 등으로 바꾸면 ours·A00 과 조건이 달라진다. 첫 시도는 40GB 런타임이 배정돼 OOM (2026-11-22)
- **결과** (seed 0 한 번, 학습 447초. 자세히는 EXPERIMENT_DESIGN.md 4.2절)

  | 모델 | dev AUROC | dev greedy pos / neg | dev 문턱값 적용 | 공식 AUROC | 공식 greedy pos | 공식 positive 거절 (dev 문턱값) |
  |---|---|---|---|---|---|---|
  | OE (MSP) | 1.000 | 89.0% / 0% | 90.1% | 0.993 | 74.0% | 62 / 200 |
  | A00 (MSP) | 0.991 | 89.8% / 0% | 88.5% | 0.998 | 75.5% | 42 / 200 |
  | ours (`<nexa_20>`) | 1.000 | 88.8% / 99.8% | 90.1% | 0.994 | 67.5% | 65 / 200 |

  - 같은 생성기 test(dev)에서는 OE 가 ours 와 똑같이 완벽히 가른다. A00 이 놓친 near-miss(폰 설정·스마트홈) 12개도 거절
  - 공식 210 에서 거절한 positive 수는 ours 와 거의 같다 (62 vs 65, 차이 유의하지 않음). 과잉 거절은 줄지 않았다
  - 그런데 **누구를** 거절했는지는 다르다. OE 가 거절한 62개 중 38개는 A00 도 거절한 것 (기계식 날짜 캘린더 요청 등 낯선 표기). ours 와 겹치는 건 32개. 거절 기준이 "아는 함수와 닮았나"인 모델(OE·A00)과 `<nexa_20>` 모델(ours)이 서로 다른 positive 를 놓친다 (해석은 추정)
  - ours 만 거절한 positive 31개는 train negative 를 조금 더 닮았다 (p = 0.014). 문 잠금·밝기·방해 금지에 몰려 있고, 가장 닮은 negative 가 차고 문·손전등·비행기 모드 같은 형제 near-miss. 매핑과 맞는 **약한** 증거. 다만 강한 거절(greedy `<nexa_20>`)은 negative 를 닮아서가 아니라 낯선 말투 때문 (`src/neg_similarity.py`, 설계 문서 4.2절)
  - 문항별 결과 랩탑 복사본: `data/raw/eval/OE/`, `data/raw/eval_official/OE/`, 학습 기록 `data/raw/runs_OE/log_history.json`

## 실험 X: negative 범주 하나 빼고 학습 — 매핑 가설 (논문에 없는 추가, `notebooks/11_exp_X_mapping.ipynb`)
- **노트북 역할**: negative 8개 범주 중 writing(먼 범주) 또는 smart_home(near-miss)을 학습에서 빼고 `<nexa_20>` 방식·OE 방식으로 각각 학습 (모델 4개). 우리 test 의 범주별 negative 50개를 몇 개 거절하는지 `src/negcat_report.py` 로 표를 만든다
- **묻는 것**: `<nexa_20>` 모델이 거절을 "학습한 종류 → `<nexa_20>`" 으로 외웠다면 뺀 범주를 거절하지 못한다. OE 는 덜 떨어져야 한다
- **범주 라벨**: `data/neg_categories.json` (`python -m src.neg_categories build`, 생성 기록에서 만듦)
- **설계·예측**: EXPERIMENT_DESIGN.md 4.3절 (돌리기 전에 기록)
- **결과** (seed 0, 우리 test 범주별 50개. greedy 거절 / 문턱값 거절)

| 뺀 범주 | token (`<nexa_20>`) | OE (MSP) | 비교: 전체 학습 ours / OE |
|---|---|---|---|
| writing (먼 범주) | 50 / 50 | 0 / 50 | 50 / 50, 0 / 50 |
| smart_home (near-miss) | **45 / 50** (AUROC 0.998) | 0 / **48** (AUROC 0.977) | 49 / 50, 0 / 50 |

  - 예측(smart_home 을 빼면 25/50 이하)이 **빗나감**. 뺀 범주도 대부분 거절 → 강한 매핑 가설은 우리 test 에서 지지 안 됨 (ours 와 차이 4개, Fisher p = 0.20)
  - 놓친 5개는 지원 함수와 거의 같은 요청 (TV 볼륨 → `set_volume`, 초인종 카메라 → Nest Hub 영상·사진, 차고 문 → `open_or_lock_door`). OE 도 같은 TV 볼륨·차고 문을 놓침
  - 나머지 범주·positive 정확도(87.75~90.00%)는 그대로
  - 해석 (추정): 거절 경계는 "학습한 negative 종류" 보다 "학습 positive 분포 밖" 에 가깝다. 같은 생성기 test 라 뺀 범주도 말투가 positive 와 달라 쉽게 거절된다. 자세한 건 설계 문서 4.3절
## 실험 S: 말투를 바꿔 쓴 데이터 — 거절이 말투에 기대는가 (논문에 없는 추가, `notebooks/12_exp_S_style.ipynb`)
- **왜**: 실험 X 에서 negative 범주를 빼도 거의 다 거절했다. 그 거절이 "의미를 알아서" 인지 "말투가 달라서" 인지 우리 test(같은 생성기)로는 구분이 안 된다
- **데이터**: `src/datagen/restyle.py` 가 같은 문장을 내용(함수·인자)은 그대로 두고 말투만 5가지(howto·fragment·need·form·nonnative)로 다시 쓰고 Gemini 로 검증한다.
  positive·negative 를 같은 말투들로 바꾸므로 말투만으로는 둘을 가를 수 없다. 결과는 `data/style/` (Colab 에서 써야 해서 커밋. 중간 산출물 `data/raw/restyle_*` 는 git 제외)
  - `train_S_all.jsonl`, `train_S_minus_howto.jsonl`, `train_S_minus_fragment.jsonl` (각 4,000개, 문장마다 말투 하나 배정)
  - `dev_styled.jsonl` (우리 test 400개 × orig + 5 말투)
- **노트북 역할**: 모델 3개 학습 + ours 포함 4개를 말투별 test 로 채점, `src/style_report.py` 로 말투별 positive·negative 거절률 표와 판정
- **묻는 것**: 말투 하나를 빼고 넓게 학습한 모델이, 뺀 말투에서 ours(좁게 학습)와 S_all(그 말투도 학습) 중 어디에 가까운가. 가까운 쪽에 따라 일반화 가설 / 말투 암기 가설
- **설계·예측·판정 규칙**: EXPERIMENT_DESIGN.md 4.4절 (돌리기 전에 기록)
- **결과**: 아직 없음

## 실험 G·ND: 함수 토큰 모델 vs 일반 함수 호출 모델 (논문에 없는 추가, `notebooks/13_exp_G_general.ipynb`)
- **묻는 것**: 지금까지의 거절 현상(낯선 말투 과잉 거절, near-miss 오호출, 문턱값 이식 실패, 말투 의존)이 함수 토큰 방식이라서 생기나, 함수 호출 모델 공통인가
- **3모델** (2026-11-25 ND 추가): G 는 ours 와 (1) 정답 기호(새 토큰 vs 함수 이름), (2) 설명을 쓰는 방식(정답 뒤에서 외우기 vs 입력에서 보고 고르기) 두 가지가 다르다.
  가운데에 **ND (N+설명)** 를 둔다: ours 에서 함수 토큰만 함수 이름(JSON)으로 바꾼 모델 (`python -m src.train --format json --no-list --json-desc`)
  - 프롬프트·정답 뒤 `Function description` 은 ours 와 글자·토큰까지 같다 (train 4,000개 전체 확인). 생성은 ours 가 `<nexa_end>` 에서 멈추듯 JSON 뒤 빈 줄에서 멈춘다 (G 도 같은 규칙)
  - 비교: **ours vs G = 주 비교** (함수 토큰 모델만의 현상인가), 다르면 ours vs ND (새 토큰 때문인가) / ND vs G (설명을 보고 고르기 때문인가)
  - 학습 조건은 ours 와 모두 같다 (설계 문서 4.5절 표). 장비만 다르다: ours 는 Colab A100 80GB (기존 결과), ND·G 는 GPU PC RTX A6000 48GB
    (2026-11-26 바꿈, `--optim adamw_torch_fused`, batch 16 = 2×8, G 는 gradient checkpointing. 한계에 적음)
  - 작은 모델 확인: 학습 3 step → 생성 → 채점 → 거절 점수까지 돈다. 진짜 gemma-2b 로 빈 줄 멈춤 동작과 ND 학습 전 loss(1.449) 확인
- 아래는 G 설명
- **바꾸는 것: 출력 방식 하나.** 프롬프트에 함수 21개 JSON 스키마(BFCL·OpenAI 식)를 넣고, 정답을 `{"name": …, "arguments": {…}}` 로 학습. 거절은 `irrelevant_function` 을 목록 21번째로.
  새 토큰 없음. 나머지(gemma-2b, train 4,000, full FT, lr·epoch·batch 16, seed 0)는 ours 와 같다 (`src/general.py`, `python -m src.train --format json`)
- 문장이 약 2,350 토큰(ours 의 약 21배)이라 batch 16 을 나눠 담고 (A100 4×4, A6000 2×8), loss 는 정답 자리만 출력층에 통과시켜 계산한다 (값은 같고 메모리만 줄어듦)
- **채점**: JSON 출력을 `<nexa_i>(…)<nexa_end>` 로 바꿔 기존 채점기 그대로. 거절 점수는 함수 이름 21개를 하나씩 넣어 본 확률 → 기존 `probs.jsonl` 형식이라 `refusal_metrics`·`negcat_report`·`style_report` 그대로.
  ours 는 전체 사전 기준 확률, G 는 21개 안의 확률이라 문턱값 숫자끼리는 비교하지 않는다
- **설계·예측·판정 규칙**: EXPERIMENT_DESIGN.md 4.5절 (돌리기 전에 기록)
- **랩탑 확인** (작은 무작위 모델, CPU): 학습 2 step → 생성 → 채점 → 거절 점수 → `refusal_metrics` 까지 돈다. 정답 자리만 계산한 loss 와 기본 loss 차이 1e-6,
  빠른 이름 점수(앞부분 한 번 + KV cache)와 느린 점수(21개 문장 각각) 차이 3e-6, 정답 JSON 7,140개를 바꾸면 data 의 `call` 과 글자까지 같음
- **결과 (2026-11-30, seed 0 한 번, MASSIVE·BFCL 전)**
  - 학습: ND 750 step 50분 (loss 0.61 → 0.0007), G 750 step 10시간 (평균 loss 0.034). 둘 다 A6000 한 장, 온도 82°C 넘으면 쉬게 함
  - 차이의 95% 구간 = test 문항을 짝지어 다시 뽑는 bootstrap 1,000회 (seed 0). **구간이 0 을 포함하면 "차이가 있다고 말할 수 없다"**, 0 을 벗어나면 진짜 차이 (`*`)

  | | ours (새 토큰 + 설명 외움) | ND (이름 + 설명 외움) | G (이름 + 설명 보고 고름) |
  |---|---|---|---|
  | dev 800 정답률 (positive / negative) | 94.3% (88.8% / 99.8%) | 94.4% (88.8% / 100%) | 94.5% (89.3% / 99.8%) |
  | 공식 210 정답률 (positive) | 69.0% (67.5%) | 75.2% (74.0%) | 67.6% (66.0%) |
  | ① 공식 210 positive 과잉 거절, greedy | 17 / 200 | 14 | 17 |
  | ① 공식 210 positive 과잉 거절, dev 문턱값 | 65 / 200 | 55 | 70 |
  | ② dev near-miss negative 거절 (smart_home·phone_settings·other_apps) | 149 / 150 | 150 | 149 |
  | ③ 말투 test positive 과잉 거절, 말투 6개 중 최대 − 최소 | 3.1%p | 2.6%p | 1.0%p |
  | ④ AUROC dev / 공식 | 1.000 / 0.994 | 1.000 / 0.997 | 1.000 / 0.999 |
  | (판정 밖) 말투 test 양식체(form) negative 거절 | **82.4%** (164/199) | 94.0% | 91.5% |

  | 판정 항목 (돌리기 전에 정함) | ours vs G (주 비교) | ours vs ND | ND vs G | 판정 |
  |---|---|---|---|---|
  | ① greedy 과잉 거절 | 0.0%p [−3.5, +3.5] | −1.5 [−4.5, +2.0] | +1.5 [−2.0, +4.5] | **공통** |
  | ① dev 문턱값 과잉 거절 (pos_recall 차이) | −2.5%p [−9.0, +4.0] | +5.0 [−2.5, +12.0] | −7.5 [−14.0, −0.5] * | **공통** (주 비교 기준) |
  | ② near-miss negative greedy 거절 | 0.0%p [−2.0, +1.3] | +0.7 [0.0, +2.0] | −0.7 [−2.0, 0.0] | **공통** |
  | ③ 말투 의존 (최대 − 최소 10%p 이상?) | 셋 다 10%p 미만 | | | **ND·G 도 ours 와 같은 수준** (말투 의존이 G 쪽에서 생기지 않음) |

  - 출처: 말투 test 데이터(`data/style/dev_styled.jsonl`)와 ours 의 말투 test 결과는 **실험 S(다른 분)** 의 것. 이 실험에서는 ND·G 를 같은 데이터로 채점해 나란히 놓았다.
    ours 에서 말투가 거절에 미치는 영향 자체의 해석은 실험 S 의 몫이다. ours 의 dev·공식 결과는 기존 재현 모델(Colab) 의 채점 결과를 받아 씀

  - **결론 1 (판정 항목)**: 과잉 거절·near-miss 거절·말투 의존 모두 ours 와 G 의 차이가 없다 → **함수 토큰 모델만의 현상이 아니라 함수 호출 모델 공통.**
    "토큰이라 더 심하다" 는 증거는 없다 (greedy 기준으로 토큰 모델이 더 심하다 해도 200개 중 7개 이내, 구간 위쪽 끝).
    Claude 예측("G 는 설명을 보니 공식 positive 를 덜 거절한다", ① 다르다)은 빗나감. ②·③ 공통, AUROC 0.99 이상 예측은 맞음
  - **결론 2 (탐색적 발견, 결과를 보고 찾음, 실험 S 의 말투 test 위에서)**: 양식체 negative 를 **ours 만 덜 거절한다.**
    G − ours +9.0%p [+4.0, +14.6] *, ND − ours +11.6%p [+6.0, +17.1] *, G − ND −2.5%p [−6.0, +1.0].
    ours 와 ND 는 **정답 기호만** 다르다 (설명을 정답 뒤에 외우는 것까지 같음) → 차이는 "뜻 없는 새 토큰 `<nexa_i>` vs Gemma 가 이미 아는 단어로 된 함수 이름" 에서 온다. 설명을 입력에서 보는지(ND vs G)는 상관없었다
    - ND·G 는 거절하고 ours 만 못 거절한 22개: 대부분 `topic: …; question: …` 꼴이고 ours 는 `get_trending_news`(`<nexa_1>`)를 불렀다. **같은 문장의 원문(orig)은 ours 도 22개 모두 거절**
    - 해석 (추정): 새 토큰은 처음에 뜻이 없어 train 의 겉모양 단서("topic" ↔ 뉴스 검색 query)를 배웠고, 이름 `get_trending_news` 는 원래 아는 단어라 "뉴스 요청인가" 를 의미로 가렸을 수 있다. 원인 증명은 아님
    - 주의: 판정 항목이 아니다. 말투 6개 × positive/negative 를 본 뒤 가장 눈에 띈 칸이라 우연일 수 있다 → MASSIVE·BFCL 전에 가설로 적어 둠 (설계 문서 4.5절), 거기서 다시 나와야 주장한다.
      다른 말투의 negative 거절은 세 모델 모두 97% 이상이라 "토큰 모델은 거절을 못 한다" 로 넓히면 안 된다
  - **dev 문턱값 주의**: ND·G 는 dev 가 너무 쉬워 문턱값이 1e-12 로 잡힘 (positive 의 거절 점수가 거의 0) → 문턱값 거절 수는 작은 점수 차이에 크게 흔들린다. ND vs G 의 −7.5%p 도 이 때문일 수 있다
  - **한계**: seed 0 한 번, JSON 형식 하나, ours 와 ND·G 의 장비·옵티마이저 구현이 다름 (계산 오차 수준, 추정), 공식 210 은 참고용
  - **재현**: 결과 `runs/eval{,_official,/style}/{ours,ND,G}/` (git 제외, ours 는 Colab 결과를 받아 옴), 비교 `runs/eval/compare3/`
    (`refusal_metrics`·`negcat_report`·`style_report` 출력, 판정 밖 짝지은 비교 스크립트 `greedy_boot.py`·`form_negative_boot.txt`)
- **외부 test 결과 (2026-12-02, 사람 검수를 끝낸 확정 정답지 BFCL 231 / MASSIVE 463, seed 0)** — 결론 2 를 확인하려고 미리 적어 둔 가설 H-tok ("ours 가 negative 를 덜 거절한다") 의 판정
  - ND·G 는 확정 정답지로 새로 생성. ours 는 검수 전 test 로 Colab 에서 만든 예측을 `remap_preds.py` 로 확정본에 맞춤 (제외 문항만 빠짐)

  | | ours | ND | G |
  |---|---|---|---|
  | MASSIVE 정답률 (positive / negative) | 78.4% (73.5% / 83.4%) | 78.2% (63.2% / 93.4%) | 73.7% (63.2% / 84.3%) |
  | BFCL 정답률 (positive / negative) | 69.7% (50.4% / 88.1%) | 75.3% (57.5% / 92.4%) | 73.6% (57.5% / 89.0%) |
  | MASSIVE negative greedy 거절 (229) | 86.5% | 93.4% | 84.3% |
  | MASSIVE positive 과잉 거절 (234) | **20.5%** | 33.3% | 30.8% |
  | BFCL negative greedy 거절 (118) | 92.4% | 92.4% | 89.0% |
  | BFCL positive 과잉 거절 (113) | 38.9% | 31.9% | 35.4% |
  | AUROC MASSIVE / BFCL | 0.904 / 0.876 | 0.900 / 0.901 | 0.880 / 0.853 |

  | H-tok 판정 (negative 거절, 미리 정한 규칙) | ND − ours | G − ours | 판정 |
  |---|---|---|---|
  | MASSIVE | +7.0%p [+3.1, +10.9] * | −2.2 [−7.4, +2.6] | 부분 지지 (ND 만) |
  | BFCL | 0.0 [−5.9, +5.1] | −3.4 [−9.3, +2.5] | 지지 안 됨 |

  - **결론 3: H-tok 은 지지되지 않는다.** 사람이 쓴 외부 test 에서 함수 토큰 모델이 거절을 덜 한다는 증거는 없다. 주 비교 G − ours 는 두 셋 모두 0 을 포함
    → 결론 2(양식체)는 **그 말투에서만 생긴 현상**으로 낮춰 본다. 결론 1(거절 문제는 함수 호출 모델 공통)은 외부 test 에서도 그대로다
  - MASSIVE 의 ND − ours 차이는 "더 잘 구분" 이 아니다: ND 는 positive 도 더 거절했고 (+12.8%p [+8.1, +17.9] *), AUROC 는 ours 와 같다 (−0.004 [−0.025, +0.016]). 거절 쪽으로 기울었을 뿐
  - G 는 MASSIVE AUROC 가 ours 보다 조금 낮다 (−0.024 [−0.048, −0.003] *): 설명을 입력에서 봐도 구분이 나아지지 않음. 점수 척도가 모델마다 달라 AUROC 비교는 참고용
  - 관찰 (탐색적, 결과를 보고 찾음): MASSIVE 에서 ND 는 거절하고 G 만 부른 negative 25개 중 17개가 "tell me …" 질문을 `send_text_message` 로 부름 ("tell me the time" 등).
    양식체에서 ours 가 "topic" → 뉴스로 끌린 것과 같은 꼴 → **겉모양 단서에 기대는 건 세 모델 공통일 수 있다** (추정, 실험 S 의 "겉모양 단서" 결론과 이어짐)
  - 재현: 결과 `runs/eval_{massive,bfcl}_final/{ours,ND,G}/` (git 제외), 비교 `runs/eval/compare3/ext_boot.py`·`ext_htok.txt`·`{massive,bfcl}_refusal_metrics.txt`, 정답지 `data/{bfcl,massive}_test.jsonl`
  - **남은 것 (선택)**: seed 1·2. "topic" 바꾸기 실험은 H-tok 이 지지되지 않아 우선순위 낮음. 정답지 쪽: 검수하지 않은 문항 무작위 표본 확인, `BFCL_TEST.md`·`MASSIVE_TEST.md` 숫자 갱신 (정답지 담당)

## 이후 연구 (2부, 별도 저장소)
2026-11-19 부터 함수 목록을 바꾼 통제 실험은 `../tool_calling_project` 에서 한다 (코드는 이 저장소 커밋 `8a00257` 에서 복사).
연구 방향·관련 연구·평가 출처 조사 문서도 그쪽 `docs/` 로 옮겼다. 이 저장소는 1부(재현·진단)를 정리해 고정한다.
