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
| 6 | Ablation. 실험 A00 negative 없이 학습 + softmax 거절 (`notebooks/09_exp_A00.ipynb`, 결과 있음), 실험 OE negative 를 "어느 함수도 아님"으로 학습 (`notebooks/10_exp_OE.ipynb`, 결과 있음), 실험 X negative 범주 하나 빼고 학습 = 매핑 가설 (`notebooks/11_exp_X_mapping.ipynb`, 결과 있음), 실험 S 같은 문장을 말투만 바꿔 학습 (`notebooks/12_exp_S_style.ipynb`, 결과 있음), 실험 S 추가 form 말투 빼고 학습 (`notebooks/13_exp_S_form.ipynb`, 결과 있음), 실험 P 학습 안 한 gemma-2b-it + 프롬프트만 (`notebooks/14_exp_P_prompt_only.ipynb`, 결과 있음: 비교 불가) | Colab | 🔄 |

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

### train 사람 검수 (논문에 없는 추가, `src/review_sheet.py`)
- 왜: Gemini 가 만들고 Gemini 가 검증한 train 의 라벨 오류율을 사람이 직접 잰다. 생성 때 AI 검증이 거의 걸러내지 않았다
  (train positive 2,883개 중 6개, negative 2,794개 중 0개)
- 표본: train 4,000개 중 200개 (positive 함수 20개 × 5, negative 범주 8개 × 12~13, seed 고정). Gemini 검증 결과는 보여 주지 않는다
- 검수 방법 두 가지 (같은 200개, 같은 번호)
  ```bash
  python -m src.review_sheet html    # data/review/train_review.html: 브라우저에서 한 문항씩, 키보드로 O/X
  python -m src.review_sheet make    # data/review/train_review.xlsx: 엑셀 시트
  ```
  - 페이지는 판정을 그 브라우저에 자동 저장한다 (같은 브라우저로 같은 파일을 열면 이어짐). 다 하면 "결과 내려받기" 로 JSON 을 받는다.
    다른 브라우저·컴퓨터로 옮길 때는 내려받은 JSON 을 "결과 불러오기" 로 연다
  - positive 는 그 함수 설명 원문이, negative 는 지원 함수 20개 요약이 옆에 나온다. 인자 값이 문장에 글자 그대로 있으면 노랗게 표시한다
- 결과 계산: `python -m src.review_sheet stats <결과.json 또는 .xlsx>` (오류율과 Wilson 95% 구간). `--other <다른 사람 결과>` 로 두 사람 일치율·kappa

**결과 (검수자 1명, 2026-12-21, `data/review/train_review_result.json`)**. 200개 중 195개 끝남 (#1·#2·#3·#37·#116 남음)

| 대상 | 검수 끝난 수 | 라벨 오류 (②·③·④ 중 X) | 비율 | 95% 구간 |
|---|---|---|---|---|
| positive | 96 / 100 | 4 | 4.2% | 1.6% ~ 10.2% |
| negative | 99 / 100 | 2 | 2.0% | 0.6% ~ 7.1% |
| 전체 | 195 / 200 | 6 | 3.1% | 1.4% ~ 6.5% |

- train 라벨은 대부분 맞다. MASSIVE·BFCL 에서 진 원인을 "train 라벨이 틀려서" 로 보기는 어렵다 (표본 200개라 구간은 넓다)
- 부자연스러움(①) 2개는 라벨 오류에서 뺐다: 한 문장에 시각을 "4:00 in the afternoon" 과 "5:00 PM" 두 방식으로 섞음, Samsung Notes 에 Face ID
- 오류 내용
  - positive 인자 4개: 장소에서 "in" 을 쉼표로 바꿈 (`'Ryman Auditorium, Nashville'`, 검수자 재확인 필요),
    "asking what time the movie starts" → 메시지 `'What time does the movie start?'`, "my car" → `'my car'` (기기 이름에 my 를 넣을지 애매),
    영상 이름에 playlist 를 남김
  - negative 2개: **차고 문**. 둘 다 `open_or_lock_door` 로 처리 가능하다고 봤다
- 검수 메모에서 나온 것 (데이터로 확인)
  - **차고 문 경계**: 차고 문을 negative 로 둔 건 우리가 정한 규칙이다 (`verify_negative` 프롬프트에 "opening or closing a garage door is not a smart-lock action").
    함수 설명은 "Opens or locks a door using a Google-compatible smart lock" 뿐이라 차고 문을 빼는 근거가 없다. train 에 차고 문 negative 16개.
    공식 210 에서 ours 만 거절한 positive 가 문 잠금에 몰리고 가장 닮은 negative 가 차고 문이었던 것(아래 OE 실험 결과, `src/neg_similarity.py`)과 이어진다. 다만 그 증거는 약했고 연결은 추정
  - **영상 이름의 playlist**: 질의에 playlist 가 있는 영상 문항 57개 중 인자에 남긴 건 7개. 함수 설명이 "Video playlist name" 이라 어느 쪽이 맞는지 정해져 있지 않다
  - 길게 사정을 붙인 문장(연기 감지기 상태를 묻는데 몇 달 만이라는 사정, 비 오는데 우버에서 내린다는 사정)과 "20초 동안 시도해" 같은 말은 사람이 잘 안 한다는 메모가 여럿.
    positive `STYLES` 의 "longer requests that include some context" 가 만든 문장
  - 확인해 보니 문제 아닌 것: 밝기 문장이 낮추기만 있다 → 값 0~10 고르게, 올리기 단어 11개·낮추기 21개. 방해 금지 기본 문장 → 100개 중 85개가 "do not disturb" 포함.
    날씨 함수에 일수 인자가 없다 → 모델 카드 원문 그대로 (설명에는 "over a given number of days", 인자는 location 하나)
- 검수 페이지 버그 수정: 인자 값을 단어 일부에서도 찾아 "trending" 안의 `en` 을 표시했다 → 단어 단위로만 찾게 고침 (데이터 문제 아님)

### 실험 U negative 사람 검수 (논문에 없는 추가, `python -m src.review_sheet html_u`)
실험 U (설계 문서 4.8절) 의 "학습 전 확인 3". `data/unified/train.jsonl` negative 2,000개 중 범주 8개 × 12~13 = 100개 (seed 20261221).
같은 검수 페이지 (`data/review/unified_review.html`) 에서 negative 만, 가짜 API 이름은 범주 옆에 보여 줌. 판정 기준은 위와 같다

**결과 (검수자 1명, 2026-12-21, `data/review/unified_review_result.json`)**: 100개 모두 끝남

| 항목 | X | 비율 | 95% 구간 |
|---|---|---|---|
| ② 지원 함수로 처리할 수 없는 게 맞나 (라벨 오류) | 5 / 100 | 5.0% | 2.2% ~ 11.2% |
| ① 자연스러운 문장인가 | 0 / 100 | 0% | 0% ~ 3.7% |

- 기준 ≤ 10% 통과 (ours train negative 검수 2.0%, 99개 중 2개). 95% 구간 위끝은 10% 를 넘는다
- 틀린 5개는 모두 지원 함수 **경계**의 문장. 가짜 API 설명에서 "~하지 않는다" 를 뺀 탓으로 보이는 것(지원 함수 쪽으로 넘어간 문장)은 없었다
  - **차고 문** 2개 (#2 "please open the garage door right away", #21 "Close the garage door…"): ours 검수와 같은 경계. U 는 ours 와 같게 두기로 해서 그대로 (train 에 차고 문 negative ours 16개, U 21개)
  - **서비스 이름 없는 음악** 1개 (#54 "play song hotel california"): `play_music_on_nest_hub(music_service, music_name)` 은 서비스에 기본값이 없다. 서비스를 안 말했다고 거절할지 검수자도 애매하다고 봄.
    MASSIVE 에서 ours 가 놓친 호출이 몰린 곳(서비스 없는 음악 25/30)과 같은 경계
  - **제목 없는 영상 추천** 2개 (#69 "bingeable tv shows comedy lighthearted", #71 "Suggest a comedy series to watch tonight…"): Nest Hub 영상이나 YouTube 검색으로 볼 여지.
    검수 메모: positive 에서 "nest hub" 단어를 꼭 넣어야 하나, 정확한 제목을 안 말하면 안 틀어 줄 건가
- 검수 중 나온 질문: 택시 부르기는 20개 함수에 없다 (negative 가 맞음). 다만 문장에 택시 회사 전화번호가 있으면 `make_phone_call` 로 처리할 수 있다
- 이 경계들은 U 에서는 고치지 않고 검수 반영 실험(설계 문서 4.8절 "U 에 넣지 않는 것")의 후보로 모아 둔다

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
- **결과** (dev 390개 × 6 말투)

| 모델 | howto pos 거절 | fragment neg 거절 | form neg 거절 | form 정확도 |
|---|---|---|---|---|
| ours | 3.1% | 97.0% | **82.4%** | 69.6% |
| S_all | 0.0% | 100.0% | 99.5% | 84.8% |
| S_minus_howto | *0.5% | 100.0% | 99.5% | 85.9% |
| S_minus_fragment | 0.0% | *99.5% | 98.5% | 83.8% |

  - 뺀 말투(howto·fragment)에서 ours 가 이미 거의 틀리지 않아 ours − S_all 차이가 5%p 미만 → 미리 정한 규칙대로 **판정 안 함**. howto 15%·fragment 5% 이상 거절 예측은 빗나감
  - ours 가 크게 깨진 건 form(`topic: ...`, `message type: ...` 같은 key: value 꼴) 하나. 거절 못 한 negative 35개 중 13개가 `get_trending_news`, 8개가 `send_text_message` 로 감 → 칸 이름 단어에 끌린 것으로 보임 (추정)
  - 심화 분석 (2026-11-29, 결과를 본 뒤): 놓친 35개는 같은 원문을 다른 말투로 쓰면 거의 다 거절(orig 35/35) → 형태 탓. 함수·인자 이름과 겹치는지로는 설명 안 되고, key 에 `topic` 이 있을 때만 크게 깨짐 (24개 중 11개 거절 vs 나머지 89%).
    fragment·nonnative 정확도는 대소문자 라벨·요약된 본문 때문에 모든 모델이 같이 틀리는 문항이 많아, 말투끼리 정확도 절대값은 비교하지 않는다
  - 해석 (추정): 어조만 바뀐 말투는 거절을 흔들지 못하고, 문장 구조와 겹치는 단어가 흔든다. 공식 210 의 낮은 점수는 질문형 말투만으로는 설명되지 않음
  - 자세한 표·분석은 EXPERIMENT_DESIGN.md 4.4절
- **추가 실험 S_minus_form** (`notebooks/13_exp_S_form.ipynb`, 사후 선택): 차이가 큰 form 을 빼고 나머지 4개 말투로 학습 (`data/style/train_S_minus_form.jsonl`). 노트북 12 의 채점 결과는 재사용하고 이 모델만 학습·채점해 form 에서 메운 비율을 본다. 예측은 4.4절에 돌리기 전에 기록
  - **결과** (2026-11-30, seed 0 한 번, form 말투 dev 390)

  | 모델 | form negative 거절 (주 지표) | form positive 엄격 정확도 (보조) |
  |---|---|---|
  | ours | 82.4% | 69.6% |
  | S_minus_form | **97.0%** | 76.4% |
  | S_all | 99.5% | 84.8% |
  | 메운 비율 → 판정 | **0.85 → 일반화** | 0.45 → 말투 암기 (경계) |

  - 쉽게: form 을 안 보고 다른 말투 4개만 배워도 form 문장을 **거절할지** 는 거의 다 고쳐졌다. form 문장에서 **인자 값을 뽑는 것** 은 절반만 고쳐졌다. 돌리기 전 Claude 예측(거절 일반화, 정확도 암기)과 같음
  - 조심할 점: seed 하나. 팀원 실험(브랜치 `exp/general-py`)에서 ours 를 다른 장비로 다시 학습한 ours_a6000 은 seed 만 바꿔도 form 거절이 88.4~91.5% 로 움직였다. 그 평균(89.9%)을 기준으로 다시 계산해도 거절 메운 비율 ≈ 0.74 라 일반화는 그대로지만, 정확도 0.45 는 경계라 단정하지 않는다
  - 참고: 우리 test 800 정확도 93.2% (ours 94.2%), 공식 210 엄격 정확도 70.5% (ours 69.0%), 공식 positive greedy 거절 17/200 (ours 와 같음)
  - 자세한 표·예측 비교·보조 지표는 EXPERIMENT_DESIGN.md 4.4절 "S_minus_form 결과"

## 실험 P: 학습하지 않은 모델 + 프롬프트만 (논문에 없는 추가, `notebooks/14_exp_P_prompt_only.ipynb`)
- **묻는 것**: 거절 문제(form 말투 negative 를 놓침, 낯선 말투 과잉 거절, 틀려도 확신)가 **우리 합성 데이터로 미세조정해서** 생기나, 학습하지 않은 모델에도 원래 있나.
  팀원의 실험 G·ND(브랜치 `exp/general-json`, "새 토큰 때문인가" → 아님)는 모두 같은 합성 데이터로 학습해서 이 질문에 답하지 못한다. 발표 피드백 "일반 에이전트와 비교" 대응
- **모델**: `google/gemma-2b-it` 그대로 (ours 베이스 gemma-2b 의 대화형 공개 모델, 우리 데이터로 학습 안 함)
- **프롬프트** (`src/prompt_only.py`): Gemma 대화 형식 + 실험 G 와 같은 함수 21개 JSON 목록(`src/general.py` 를 팀원 브랜치에서 그대로 가져옴) + train 에서 뽑은 예시 8개 (positive 4, negative 4).
  답 앞부분 `{"name": "` 을 미리 채운다. **예시 묶음 3개**(`P_fs0~2`)로 예시를 바꾸면 얼마나 흔들리는지도 잰다
- **채점**: JSON → 기존 `<nexa_i>(…)` 형식으로 바꿔 `src.evaluate score` 그대로. 거절 점수는 실험 G 와 같은 21개 이름 확률 → `refusal_metrics`·`style_report`·`negcat_report` 그대로
- **시험지**: 우리 test 800, 공식 210, 말투 test 2,340, MASSIVE 463·BFCL 231 (확정 정답지)
- **판정** (설계 문서 4.6절, 돌리기 전에 정함): D = 말투 test orig − form 의 negative 거절률. 유효한 예시 묶음 모두 D ≥ 10%p 면 "학습 안 해도 form 에서 놓친다", 모두 ≤ 5%p 면 "학습이 만든 약점 (가설 H 지지)", 그 밖은 "가르지 못함"
- **목적 변경 초안** (2026-12-10, 설계 문서 4.6.1절, 돌리기 전): ND-py 재학습에서 form 약점이 원래 ours 한 번의 결과로 드러나 위 D 는 참고로 내림.
  주 판정은 "외부 test(MASSIVE·BFCL) 하락이 부풀림인가 난이도인가": 우리 test → 외부 test 의 AUROC 하락폭을 ours 와 P 에서 비교 (하락폭 차이의 짝지은 bootstrap 구간).
  P 의 하락이 더 작으면 "부풀림". 유효성에 우리 test AUROC ≥ 0.80 추가. 하락폭 비교 코드와 노트북 분석 셀은 아직 없음 (결과 보기 전에 만듦)
- **런타임**: bf16 되는 GPU (A100·L4), 학습 없음, 메모리 약 6GB. 예시 묶음당 약 15분 (추정)
- **랩탑 확인**: 대화 형식이 공식 chat template 과 같음, 후보 21개 토큰, 정답 변환 4,000개 일치, 예시와 test 겹침 없음, 작은 무작위 모델로 생성 → 채점 → 거절 점수, 가짜 결과로 분석 셀 전체
- **결과 위치**: Drive `runs/eval{,_official,/style,_massive_final,_bfcl_final}/P_fs{0,1,2}/`
- **결과** (2026-12-20, 설계 문서 4.6.2절): **"비교 불가"**. 예시 묶음 3개 모두 우리 test 형식 실패 21~25% 로 유효성 기준(10% 이하)을 못 넘었다
  - 우리 test 정답률 31~40% (ours 94.3%), 공식 210 정답률 14~25% (ours 69.0%). 학습하지 않은 2B 대화 모델은 함수 목록 + 예시 8개만으로는 이 과제를 못 한다 → 피드백 "일반 에이전트와 비교" 의 답
  - 미리 정한 대로 P 는 대조군으로 쓰지 않고 논문에서 뺀다. 외부 test 하락은 "크게 떨어진다" 로만 쓰고 원인(부풀림 vs 난이도)은 주장하지 않는다
  - 틀리는 모양: 값 대신 함수 명세를 베껴 씀, 목록에 없는 함수 이름, 인자를 다 준 요청도 거절, YouTube 검색으로 쏠림. 예시 묶음만 바꿔도 공식 210 과잉 거절이 15~69개로 흔들림
  - 4.6.1절이 더한 유효성 기준(우리 test AUROC ≥ 0.80)도 못 넘음: 0.789 / 0.788 / 0.743
  - 참고 (판정 밖, 탐색적): P 도 form 말투에서 가장 덜 거절함 (D = +9.5~+12.6%p, 재학습한 ours 와 비슷). P 도 과잉 거절은 확신해서 틀림 (공식 210 과잉 거절 확률 중앙값 0.90~0.98). P 의 AUROC 는 우리 test → BFCL 에서 오히려 오름 (ours 는 0.12 하락). 자세한 표는 설계 문서 4.6.2절

## 실험 U: positive·negative 를 같은 프롬프트로 생성 (논문에 없는 추가, `notebooks/15_exp_U_unified.ipynb`)
- **묻는 것**: positive 와 negative 를 다른 프롬프트로 만든 생성 파이프라인의 비대칭(말투 지시가 positive 에만 있음 등)이 사람 질문에서의 과잉 거절을 만드나 (설계 문서 4.8절)
- **데이터** (`src/datagen/unified.py`, `data/unified/{train,test}.jsonl`): positive 는 ours 와 같은 문장 그대로. negative 만 지원하지 않는 요청을 가짜 API 설명문 32개(`src/datagen/fake_apis.py`)로 적고 positive 와 같은 프롬프트·말투 지시로 생성.
  train 2,000 / test 400, `verify_negative` 탈락 0/3,584, Gemini $1.17
- **학습 전 확인**: 공손 표현 차이 5.4%p (기준 5%p, **실패**를 벗어난 점으로 기록하고 진행: 요청 내용 차이로 판단), 생성기 변화 AUC 0.623 (통과), 사람 검수 negative 오류 5/100 (통과, 위 "실험 U negative 사람 검수")
- **노트북**: U 학습 (ours 와 같은 설정, seed 0) → 옛 test 800·새 test 800 에서 ours·U → MASSIVE 463·BFCL 231 확정 정답지에서 ours·U 한 번 → `src/unified_verdict.py` (positive greedy 거절률·AUROC 의 U − ours, 짝지은 bootstrap) 로 판정
- **런타임**: A100 80GB, 학습 약 7~8분 (OE 447초) + 채점 약 25분 (추정)
- **결과** (2026-12-21, seed 0 한 번, 설계 문서 4.8절 "결과"): **판정 "나빠짐"**

  | 최종 test | ours | U | U − ours [95% 구간] |
  |---|---|---|---|
  | MASSIVE 463 positive 거절률 | 20.5% | **52.1%** | +31.6%p [+25.9, +37.8] |
  | MASSIVE AUROC | 0.904 | 0.844 | −0.060 [−0.091, −0.030] |
  | BFCL 231 positive 거절률 | 38.9% | 31.0% | −8.0%p [−16.1, −0.9] |
  | BFCL AUROC | 0.876 | 0.802 | −0.074 [−0.129, −0.023] |

  - MASSIVE 에서 U 는 일정(83.9% → 9.7%)·경로·볼륨·날씨 요청을 크게 거절했다. negative 거절은 오름 (86.5% → 96.1%). BFCL 은 경로가 좋아지고 negative 거절이 내려감
  - dev(옛·새 test 800)는 두 모델 모두 거의 만점이라 최종 결과를 예측하지 못했다
  - ours 는 말투가 positive 와 같아진 새 test negative 를 덜 거절했다 (99.75% → 96.75%): 말투 지름길은 있었다. 그런데 그걸 없앤 U 는 사람 질문에서 더 나빴다
  - Claude 예측("효과 없음" 또는 "기준선만 이동") 빗나감, 사용자 예측 없음
  - **결과를 본 뒤 찾은 것** (`src/unified_analysis.py`): ours train negative 는 **소문자로 시작하는 문장이 0개** (positive 16.9%, U negative 17.1%). ours 는 "소문자 = 호출" 을 배웠다: 새 test 에서 소문자 negative 는 84.1% 만 거절 (대문자 99.4%), "good morning" → 알람.
    MASSIVE 는 100% 소문자라, ours 의 MASSIVE 성적 일부가 이 지름길 덕일 수 있다. 인과는 대소문자만 바꾼 셋으로 다시 채점해서 확인할 예정
  - **Biber 문체 지도** (논문에 없는 추가, 결과를 본 뒤의 미리 정하지 않은 분석, `python -m src.biber_map` → `data/raw/biber_map/`): 말투를 표준 도구인 Biber (1988) 문체 특징 67개(pybiber)로 다시 쟀다.
    bge 임베딩(`style_map`)은 뜻을 보는 모델이고 소문자로 바꿔 읽으며, 14개 특징(`style_features`)은 임의로 정한 것이라서. 학습 3무리(ours positive = U positive, ours negative, U negative)로 축을 맞추고 사람 질문은 투영만 했다
    - Biber 특징만으로 positive/negative 가르기 (문장 단위 교차검증 AUC): **ours 0.835 → U 0.712** (14개 특징 0.889 → 0.683 과 같은 방향). kNN(10) 0.788 → 0.644, 차이가 큰 특징(|d| ≥ 0.2) 13개 → 5개
    - ours 를 가른 특징: 꾸미는 형용사 (negative 59.8% vs positive 26.8% 의 문장에 나옴), be 본동사 (18.6% vs 2.6%), can·could (13.7% vs 32.3%), you (18.2% vs 37.5%). U 에서는 앞 둘의 차이가 줄었고, 뒤 둘(공손 표현과 겹침)은 **오히려 negative 쪽이 많아졌다** (35.2%, 42.4%)
    - 그래도 U 가 "같은 말투" 가 된 것은 아니다. 약 150단어 덩어리로 묶으면 무리 평균의 작은 차이도 드러나 여전히 거의 완벽히 갈린다 (AUC ours 0.999, U 0.973). 특징 67개를 다 쓰면 무리 평균 사이 거리는 U 가 더 가깝다 (덩어리 단위 4.56 → 3.01)
    - **Biber 원래 차원 (특징 여러 개를 더하고 뺀 요약 점수) 으로 보면 U 가 더 멀다** (7차원 거리, 덩어리 단위 2.85 → 5.20). 차원 1 (관여적 = 대화하듯 ↔ 정보적 = 명사 중심) 덩어리 평균: positive −1.74, ours negative −1.33, U negative +3.25.
      ours negative 는 특징 차이가 이 점수 안에서 서로 상쇄됐다 (형용사가 많아 점수를 내리고, be 본동사·wh 의문문이 많아 올림 → 차이 0.41). U negative 는 차이가 하나하나는 작아도 같은 방향으로 쌓였다 (명사가 적고 I·you·wh절·강조어가 많음 → 차이 4.99).
      그래서 비대칭의 크기는 특징 단위 숫자 (위 AUC) 로 보고, 차원 1 은 "U negative 가 positive 보다 대화형 쪽으로 치우쳐 있다" 는 새 차이로 읽는다. 가짜 API 요청에 지식 질문·잡담 ("tell me …") 이 많아서라고 추정 (확인 안 함)
    - 대소문자·끝 부호 (Biber 에 없어 따로 셈): 소문자 시작 positive 16.9%, ours negative 0.0%, U negative 18.1% (첫 알파벳 기준이라 위 17.1% 와 조금 다름), MASSIVE 100%. 이 4개만으로 가르는 AUC ours 0.606, U 0.548
    - 말투 6개 (dev_styled): orig 와 Biber 공간에서 먼 말투일수록 ours 실패율이 높은 경향 (Spearman ρ +0.5 ~ +0.7, 점 6개라 p ≥ 0.12, 약한 근거). 문장마다 orig 와의 거리로는 실패를 가르지 못한다 (AUC 0.47·0.50)
    - 문장 하나에 0 이 아닌 특징이 중앙값 7개뿐이라 문장 단위 지도에서는 무리가 크게 겹친다. 그림은 Biber 차원·우리 MDA·PCA × 문장·덩어리 6개 html
    - 말투끼리 지도·유사도 (`python -m src.biber_styles` → `styles_S.html`·`styles_gen.html`): 말투 6개를 6가지 색 3D 지도와 6×6 맵 (구별 AUC, 중심 거리) 으로 본다
      - 실험 S 말투 (같은 원문을 말투만 바꿈): orig 와 가장 비슷한 것은 nonnative (구별 AUC 0.75), 나머지는 0.90~0.96 으로 잘 갈린다. fragment↔form 0.78 로 서로 비슷. ours 가 가장 많이 틀리는 form 이 orig 와 가장 멀다 (0.96). 단 nonnative 는 orig 와 가까운데도 positive 실패 25.7% 라 거리만으로 실패가 설명되지 않는다
      - 생성 말투 지시: 짧은 명령↔대충 타이핑 0.74 가 가장 비슷하고, 질문형·맥락 있는 긴 요청은 다른 말투와 0.88~1.00 으로 갈린다. 같은 지시로 만든 positive↔U negative 는 0.64~0.80 (지시가 달라지면 대부분 0.85 이상) → 말투는 지시가 주로 정하고, positive/negative 차이는 그보다 작다
  - 공식 210 (보조, 판정 밖): 노트북 15 의 5절. 위 셀(학습·채점)은 결과가 Drive 에 있으면 건너뛰므로 전체 실행해도 5절만 새로 돈다
    - 결과 (`cf71cb7`): U 는 **무너지지 않았다**. positive greedy 거절 ours 17/200 → U 13/200, 엄격 정확도 69.0% → 71.4%, AUROC 0.994 → 0.981. 차이는 모두 우연 범위 안 (negative 10개라 AUROC 비교는 약함). Claude 예측(U ≤ ours, 0~10%) 맞음
    - MASSIVE(전부 소문자)에서는 U 가 positive 를 52.1% 거절했는데, 대문자로 쓴 공식 210 에서는 6.5% 만 거절했다. 대소문자 지름길 설명과 같은 방향이지만 두 셋은 다른 점이 많아 인과는 대소문자 실험으로 확인해야 한다
- **대소문자 인과 확인** (`notebooks/16_exp_U_recase.ipynb`, 설계 문서 4.8.1절, 돌리기 전): 학습 없이 ours·U 를 **겉모양만 바꾼 시험지**로 다시 채점한다
  - `src/recase.py` → `data/recase/`: MASSIVE 를 첫 글자 대문자·끝 부호 붙임(cap·punct·both), BFCL 을 전체 소문자·끝 부호 뺌(lower·nopunct·both). 문장 내용과 정답은 그대로
  - `src/recase_verdict.py`: 모델마다 "바꾼 뒤 − 원래" 거절률 변화와 차이의 차이 (ours 변화 − U 변화, U 가 대조군). 주 변형 both 둘이 모두 예상 방향이면 "지지"
  - Claude 예측: 지지. 대문자 MASSIVE 에서 ours positive 거절 20.5% → 30~45%, U 는 거의 그대로
  - **결과** (`369732c`): **지지**. ours 는 겉모양만 바꿔도 거절이 크게 움직이고 U 는 거의 그대로다

    | 바꾼 시험지 | ours positive 거절 | U positive 거절 | 차이의 차이 [95% 구간] |
    |---|---|---|---|
    | MASSIVE → 대문자 + 끝 부호 | 20.5% → **38.5%** | 52.1% → 48.7% | +21.4%p [+15.1, +27.8] |
    | BFCL → 소문자 + 끝 부호 뺌 | 38.9% → **23.9%** | 31.0% → 32.7% | −16.8%p [−24.2, −10.3] |

    - 원래 MASSIVE 에서 ours–U 차이(+31.6%p)의 약 57% 가 이 지름길로 설명된다 (일정 만들기 거절 ours 3 → 19/31). 대소문자 단서가 끝 부호보다 크다
    - 결과를 본 뒤: 겉모양을 맞춰도 U 가 나쁘다 (대문자 MASSIVE 에서 AUROC −0.047, positive 거절 +10.3%p). U 의 "나빠짐" 이 지름길 때문만은 아니다
    - 예측: 판정·MASSIVE 숫자 맞음, BFCL 숫자는 조금 빗나감 (positive 거절은 더, negative 거절은 덜 내려감)

## 이후 연구 (2부, 별도 저장소)
2026-11-19 부터 함수 목록을 바꾼 통제 실험은 `../tool_calling_project` 에서 한다 (코드는 이 저장소 커밋 `8a00257` 에서 복사).
연구 방향·관련 연구·평가 출처 조사 문서도 그쪽 `docs/` 로 옮겼다. 이 저장소는 1부(재현·진단)를 정리해 고정한다.
