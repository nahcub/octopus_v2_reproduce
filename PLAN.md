# 진행 계획

## 0단계: 완성품부터 구경하기 · Colab · 반나절
- [x] 시작 전에 Gemma 라이선스를 HF에서 미리 승인받아 두기
- [x] HF에 공개된 `NexaAIDev/Octopus-v2`를 받아서 추론을 몇 번 돌려 보기
- [x] 토큰 번호 ↔ 함수 대응 확인 (HF 모델 카드 `android_functions.txt` 와 일치)
- [x] 토크나이저에 `<nexa_*>` 토큰이 어떻게 들어가 있는지, 출력이 어떤 형태인지 눈으로 확인
  - 목표 지점이 어디인지 먼저 보는 단계

## 1단계: 장난감 API 정의 · 랩탑 · 반나절
- [x] 공개 모델과 같은 함수 20개 + irrelevant_function 명세 (`src/toy_api.py`)

## 2단계: 데이터 생성 · 랩탑 · 1~2일
- [x] Gemini 생성 파이프라인 (`src/datagen/`): 질의 → 인자 → 규칙 검사 + Gemini 검증 → 재생성
- [x] 파일럿(2개 함수) → 2차(20개 함수 × 10)로 프롬프트 다듬기
  - 기계식 날짜 표기 금지, 호출어 금지, negative 범주 섞기, 이름·도시·전화번호 후보 목록(train/test 분리)
- [x] 전체 생성: train 4,000 (positive 2,000 + negative 2,000), test 800 (400 + 400). 비용 약 $4.4
  - negative 는 중복·겹침 문제로 `negatives.py` 로 다시 생성 (test 의 train 겹침: negative 0%, positive 8%)
- [x] `data/train.jsonl`, `data/test.jsonl` 저장, 사람이 `review.csv` 로 표본 검토

## 3단계: 전처리 파이프라인 · 랩탑 (CPU로 충분) · 1일
- [x] 토큰 추가 (`src/preprocess/tokens.py`): 공개 모델 토크나이저와 비교해 같음을 확인
  - 임베딩 크기 늘리기(`resize_embeddings`)는 모델이 필요해서 4단계에서 확인
  - 새 토큰 시작값은 논문에 없어서 transformers 기본값 사용 (README "전처리에서 정한 것")
- [x] 프롬프트 포맷 (`src/preprocess/prompt.py`): 공개 모델 출력 모양에 맞춤, 산출물은 파일이 아니라 변환 함수
- [x] loss masking (`src/preprocess/masking.py`): 문제 부분 labels 를 -100 으로, 묶음 만들 때 pad 도 -100
- 모델 가중치 없이 토크나이저만 있으면 되므로 랩탑에서 디버깅 가능. 코드 수준의 이해는 대부분 이 단계에서 생긴다.

## 4단계: 학습 · Colab A100 · 1~2일
- [x] 학습 코드 (`src/train.py`) + Colab 노트북 (`notebooks/04_train.ipynb`). 랩탑에서 `--tiny` 로 끝까지 도는 것 확인
- [x] 학습 전 점검 (`--check-only`): 칸 256000 → 256022, 처음 loss, GPU 메모리
- [x] 30 step 시험 학습 → A100 80GB 에서 옵션 없이 됨 (최대 67.3 GiB)
- [x] Gemma-2B(`google/gemma-2b`) full fine-tuning 3 epoch: 논문 Octopus-3 조건 (함수당 100개 + full)
  - 목표는 가능한 한 논문과 비슷하게 재현하는 것이라 작은 모델로 먼저 해 보는 단계는 두지 않는다
  - A100이라 4bit 양자화 없이 bf16으로 올린다
- ⚠️ LoRA로 학습할 때 `modules_to_save=["embed_tokens", "lm_head"]` 꼭 넣기 (새로 추가한 토큰의 단어 뜻 칸도 학습해야 함)

## 5단계: 평가 · Colab(생성) + 랩탑(채점) · 1일
- 코드는 `src/evaluate.py`: `generate`(GPU, test 800개 → `preds.jsonl`) / `score`(CPU, 채점). 노트북 `notebooks/05_eval.ipynb` 은 실행만
- 비교 기준: 논문 표 1 Octopus-3 정확도 98.095%, 지연 0.38초 (A100, flash attention, 양자화 없음)
- [x] `score` 작성 + 자체 점검 (`selftest`): 정답을 넣으면 100%, 일부러 망가뜨린 예측이 각 오류 종류로 분류되는지
  - 형식 / 함수 선택 (다른 함수 · 호출 누락 · 불필요한 호출) / 인자 (규칙은 지킨 다른 값 · 규칙 위반, `validate.check_args` 재사용) / 전체 정확도
  - 전체와 `seen_in_train=false` 를 나란히, 함수별 표, 오답 목록(`errors.csv`, 사람이 검토)
  - (논문에 없는 추가) 느슨한 정확도: 문자열 인자의 대소문자·앞뒤 공백·끝 문장부호 무시. 대표 숫자는 엄격한 쪽
- [x] `generate` 작성: batch 1, greedy, `<nexa_end>`/`<eos>` 에서 멈춤, `max_new_tokens=128` (정답 최대 70토큰. 4-6 칸의 64는 부족)
  - 랩탑에서 `--tiny` 로 몇 개만 끝까지 도는지 확인 (랩탑은 설치된 TensorFlow 와 충돌해서 `USE_TF=0` 필요)
- [x] Colab: 우리 모델 800개 생성 + 지연 시간 (예열 후, `cuda.synchronize`, 토큰화~`<nexa_end>`, 중앙값·90%)
- [x] (논문에 없는 추가) Colab: 공개 모델 `NexaAIDev/Octopus-v2` 도 같은 test 로 생성 (기준점)
- [x] 랩탑: 채점, 오답 검토, README "평가에서 정한 것"·결과 기록
- [x] (논문에 없는 추가) 공식 평가셋(`android_benchmark.xlsx`, 210개) 교차 평가: `src/official_bench.py`, `notebooks/06_eval_official.ipynb`
  - 우리 모델 69.05% / 공개 모델 92.86% (우리 test 에선 94.25% / 48.00%). 공개 모델 = Octopus-0 (출력 210/210 일치)
- [ ] 사람 채점: 두 모델 `errors.csv` 를 같은 기준으로 (기준을 먼저 적고)

## 6단계: Ablation · Colab, 분석은 랩탑 · 2~3일
- [ ] functional token 방식 vs 함수 이름을 텍스트로 생성하는 방식
- [ ] 임베딩 초기화 방식 비교
- [ ] LoRA vs full fine-tuning (가능하면)
- [ ] (논문에 없는 추가) 실험 A00: negative 없이 학습 + softmax 최대값(MSP)으로 거절 (`notebooks/09_exp_A00.ipynb`, 설계·예측은 `EXPERIMENT_DESIGN.md` 4.1절)
  - [x] 코드: `src/train.py --only-kind positive`, `src/softmax_score.py`, `src/refusal_metrics.py` 의 `:msp`
  - [x] Colab 학습 + 우리 test·공식 210 채점 (학습 235초, A100 최대 67.8 GiB)
  - [x] 결과를 4.1절 예측과 비교해 README 에 정리
  - [ ] seed 1·2 추가 (지금은 n=1)
- [ ] (논문에 없는 추가) 실험 OE: negative 를 "어느 함수도 아님"(Outlier Exposure loss)으로 학습 + MSP 거절 (`notebooks/10_exp_OE.ipynb`, 설계·예측은 `EXPERIMENT_DESIGN.md` 4.2절)
  - [x] 코드: `src/train.py --neg-loss oe`, `masking.build_example(oe=True)`. 랩탑 `--tiny` 로 확인
  - [x] Colab 학습 + 우리 test·공식 210 채점 (학습 447초, A100 80GB)
  - [x] 결과를 4.2절 예측과 비교해 README 에 정리
- [x] (논문에 없는 추가) 실험 X: negative 범주 하나 빼고 학습 = 매핑 가설 확인 (`notebooks/11_exp_X_mapping.ipynb`, 설계·예측은 `EXPERIMENT_DESIGN.md` 4.3절)
  - [x] 코드: `src/neg_categories.py` (범주 라벨), `src/train.py --exclude-neg-category`, `src/negcat_report.py` (범주별 표)
  - [x] Colab: writing·smart_home × token·oe 학습 4번 + 우리 test 채점
  - [x] 결과를 4.3절 예측과 비교해 README 에 정리 (예측 빗나감: smart_home 을 빼도 45/50 거절)
- [x] (논문에 없는 추가) 실험 S: 같은 문장을 말투만 바꿔 학습 = 거절이 말투에 기대는지 (`notebooks/12_exp_S_style.ipynb`, 설계·예측은 `EXPERIMENT_DESIGN.md` 4.4절)
  - [x] 코드: `src/datagen/restyle.py` (재작성·검증·학습 파일), `src/style_report.py` (말투별 표·판정)
  - [x] 소규모 실행 (함수 4개 × 5 + negative 20, 말투 5개). form 말투에 함수 이름이 새는 문제를 프롬프트로 막음
  - [x] 전체 재작성 (train 4,000 + dev 400, × 5 말투) → `data/style/`. 말투별 positive 통과 96.3~99.1%. 비용 약 $10 (중간에 Gemini 월 지출 한도 429 로 nonnative 를 다시 돌림)
  - [x] Colab: S_all·S_minus_howto·S_minus_fragment 학습 + ours 포함 말투별 채점
  - [x] 결과를 4.4절 예측과 비교해 README 에 정리 (뺀 말투에서 차이 5%p 미만 → 판정 안 함. form 에서만 ours negative 거절 82.4%)
  - [ ] (사후 선택) form 을 뺀 S_minus_form 학습으로 form 에서 일반화 확인 (`notebooks/13_exp_S_form.ipynb`)
    - [x] 학습 파일 빌드, `style_report` 에 form·정확도 판정 추가, 예측 기록 (4.4절)
    - [ ] Colab 학습 + 채점
    - [ ] (참고) S 모델 4개를 우리 test 800 · 공식 210 으로 채점 (노트북 13 4절, 예측 4.4절)
    - [ ] 결과를 4.4절 예측과 비교해 README 에 정리
- [ ] (논문에 없는 추가) 실험 P: 학습 안 한 `google/gemma-2b-it` + 프롬프트만 = 거절 문제가 학습 때문인지 (`notebooks/14_exp_P_prompt_only.ipynb`, 설계·예측은 `EXPERIMENT_DESIGN.md` 4.6절)
  - [x] 코드: `src/prompt_only.py` (팀원의 `src/general.py` 를 브랜치 `exp/general-json` 에서 가져와 함수 목록·JSON 변환·거절 점수 재사용)
  - [x] 랩탑 확인: 토큰화 점검(`check`), 작은 무작위 모델로 생성 → 채점 → 거절 점수, 가짜 결과로 노트북 분석 셀
  - [ ] 노트북 14 예측 칸 채우기 (돌리기 전) — 비운 채로 돌림
  - [x] Colab: 예시 묶음 3개 × 시험지 5개 생성·채점·거절 점수 (2026-12-20)
  - [x] 판정: 형식 실패 21~25% → "비교 불가", 논문에서 뺌 (설계 문서 4.6.2절)
  - [x] (참고) 말투별 거절 D·AUROC·확신도를 노트북 14 출력에서 옮겨 적기
  - [ ] 결과를 4.6절 판정 규칙·예측과 비교해 README 에 정리
- [ ] (논문에 없는 추가) 실험 U: positive·negative 를 같은 프롬프트로 생성 = 생성 파이프라인 비대칭이 거절 문제를 만드는지 (설계·예측은 `EXPERIMENT_DESIGN.md` 4.8절)
  - [x] 설계·판정 규칙·Claude 예측 기록 (2026-12-21)
  - [x] 사용자 예측 적기 → 적지 않고 돌림 (2026-12-21)
  - [x] 가짜 API 목록 확정 (`src/datagen/fake_apis.py`, 범주당 같은 수. "~하지 않는다" 문장 없음)
  - [x] 코드: `src/datagen/unified.py` (생성·검증·선택·보충·`data/unified/` 빌드), 확인 1·2 `src/unified_checks.py`
  - [x] `--dry-run` → 소규모 (가짜 API 5개 × 20) → 전체 생성 (2026-12-21, $1.17, verify 탈락 0/3,584)
  - [x] 학습 전 확인 3개: 1 공손 차이 5.4%p 실패 → 벗어난 점으로 기록하고 진행 (사용자 결정), 2 생성기 변화 AUC 0.623 통과, 3 사람 검수 오류 5/100 통과
  - [x] 노트북 `notebooks/15_exp_U_unified.ipynb` + 판정 스크립트 `src/unified_verdict.py` (2026-12-21, 랩탑에서 작은 모델로 학습·채점 경로 확인)
  - [x] Colab: U 학습 (seed 0) + 옛·새 test 채점 (ours·U) (2026-12-21, `dc5ac6c`)
  - [x] MASSIVE 463·BFCL 231 (확정 정답지) 한 번 채점 (ours 도 다시) → 판정 **나빠짐**, README·4.8절에 정리
  - [x] 문항별 분석 (`src/unified_analysis.py`): 짧은 명령·가까운 near-miss 후보는 약함. **ours 의 대소문자 지름길** 발견 (ours negative 소문자 0%, MASSIVE 소문자 100%)
  - [x] (탐색, 결과를 본 뒤) Biber 문체 지도 (`src/biber_map.py`, Biber 특징 67개): 문체만으로 pos/neg 가르는 AUC ours 0.835 → U 0.712. Biber 차원 1 에서는 U negative 가 반대쪽으로 멀어짐 (설계 문서 4.8절)
  - [x] 대소문자 인과 확인: 대문자로 바꾼 MASSIVE, 소문자로 바꾼 BFCL 로 ours·U 다시 채점 (Colab, probs 만) → **지지** (4.8.1절)
    - [x] 설계·판정 규칙·예측 (설계 문서 4.8.1절), `src/recase.py`·`src/recase_verdict.py`, 노트북 `notebooks/16_exp_U_recase.ipynb` (2026-12-21, 랩탑에서 노트북 15 결과로 판정 경로 확인)
    - [x] Colab 에서 노트북 16 실행 (2026-12-21, `369732c`, A100 40GB 20분). ours positive 거절 MASSIVE 20.5% → 38.5%, BFCL 38.9% → 23.9%, U 는 거의 그대로. 겉모양을 맞춰도 U 의 AUROC 는 낮음
  - [x] (보조) 공식 210 에서 U 채점: 노트북 15 의 5절 (2026-12-21, `cf71cb7`). U positive 거절 13/200 (ours 17), 정확도 71.4% (ours 69.0%), 차이 유의하지 않음 → 무너지지 않음
- [ ] (논문에 없는 추가) 실험 2: 말투 목록을 실제 사람 대화 데이터에서 가져오기 (U 다음, 설계 전)
- [ ] (논문에 없는 추가) 실험 3: 사람 검수 반영 (U·실험 2 다음, 설계 전). 후보는 `EXPERIMENT_DESIGN.md` 4.8절 "U 에 넣지 않는 것" 의 검수 후보 목록
  (차고 문, 서비스 없는 음악·영상, 제목 없는 영상 추천, 번호 있는 택시 전화, 인자 표기)
- [ ] 학습 타깃에 `Function description` 을 붙이는 것 vs 안 붙이는 것 (논문은 붙이지만 효과를 따로 실험하지 않음)
- [ ] negative 비율 (논문 1:1 vs 더 적게)
- 5단계 오답에서 나온 후보 (논문에 없는 추가)
  - [ ] 어포스트로피가 들어간 인자 학습 예시 늘리기 (train 42개 → test 11개 중 4개 형식 오류)
  - [ ] 라벨 규칙 통일 (대소문자, 기기 이름·검색어 범위, 이메일 본문에 인사말 덧붙이지 않기) 후 다시 학습·평가
- 공식 평가셋 교차 평가에서 나온 후보 (논문에 없는 추가)
  - [ ] 온도 정답 `int`(공식 평가셋) vs `float`(함수 설명) 결정
  - [ ] 질문 형태 positive ("How do I…", "Is it possible to…"), 형식이 이미 갖춰진 값이 든 질의 추가.
    단 공식 test 를 보고 고치는 것이므로 제3의 test (다른 LLM 이 논문·모델 카드만 보고 만든 것) 로 확인
