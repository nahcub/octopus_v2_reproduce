"""(논문에 없는 추가) 실험 P: 학습하지 않은 대화형 모델 + 프롬프트만으로 함수 호출. 설계·예측·판정은 EXPERIMENT_DESIGN.md 4.6절.

묻는 것: 지금까지 본 거절 현상(form 말투에서 negative 를 놓침, 낯선 말투 positive 과잉 거절, 틀려도 확신)이
"합성 데이터로 미세조정해서" 생기나, 학습하지 않은 모델에도 원래 있나.
ours·G·ND(팀원, 브랜치 exp/general-json) 는 모두 같은 합성 데이터 4,000개로 학습했으므로 이 질문에 답하지 못한다.

모델: google/gemma-2b-it (ours 의 베이스 google/gemma-2b 를 대화용으로 학습한 공개 모델. 우리 데이터는 본 적 없음).
베이스 gemma-2b 는 지시를 따르지 못해 프롬프트만으로는 형식을 맞추지 못한다 (추정) → 대화형을 쓴다.

글 모양 (Gemma 대화 형식. · = 공백, ↵ = 줄바꿈, <bos> 는 토크나이저가 붙인다)
    <start_of_turn>user↵
    Below is the query from the users, please call the correct function and generate the parameters to call the function.  ← ours·G 와 같은 문장
    If none of the functions can handle the query, call irrelevant_function with empty arguments. Answer with one line of JSON ...  ← 추가
    ↵
    Functions:↵
    {"name": "take_a_photo", ...}↵        ← 21개, 실험 G 와 글자까지 같은 목록 (src/general.py 의 TOOLS_TEXT)
    ↵
    Examples:↵
    Query: Take a front camera photo.↵
    Response: {"name": "take_a_photo", "arguments": {"camera": "front"}}↵    ← train.jsonl 에서 뽑은 예시 8개 (positive 4 + negative 4)
    ...↵
    Query:·{query}<end_of_turn>↵
    <start_of_turn>model↵
    {"name": "                             ← 여기까지 프롬프트 (답의 앞부분을 미리 채워 둔다)
    take_a_photo", "arguments": {...}}     ← 모델이 쓰는 부분. 줄바꿈 / <end_of_turn> / <eos> 에서 멈춤

정한 것 (모두 결과를 보기 전)
- 함수 목록·답 형식(JSON)·거절 표기(irrelevant_function)는 실험 G 와 같다 → 출력을 G 와 같은 to_call 로 기존 채점기에 넘긴다
- 답의 앞부분 `{"name": "` 을 미리 채운다: 형식(코드 블록, 설명 문장)을 못 맞춰 틀리는 것을 빼고 "어떤 함수를 고르나" 를 보려고.
  거절 점수(probs)도 바로 이 자리의 함수 이름 확률이라 생성과 점수가 같은 자리를 본다
- 예시: train.jsonl 에서 positive 4개(서로 다른 함수) + negative 4개를 무작위로 뽑아 섞는다. 예시 묶음 3개(--shot-set 0,1,2).
  학습 모델의 seed 처럼 "예시를 바꾸면 얼마나 흔들리나" 를 같이 잰다. 예시는 원래 말투(train.jsonl)만 쓴다 = ours 가 본 데이터의 일부
- 예시 질의와 같은 test 문항은 없다 (train·test 가 겹치지 않음. 실행할 때 확인)
- greedy, max_new_tokens 96. 여러 개를 묶어 생성한다(왼쪽 pad). batch 1 과 결과가 미세하게 다를 수 있다 (evaluate.py 는 batch 1).
  지연 시간은 재지 않는다

거절 점수 (probs): 실험 G 와 같은 방법 (src/general.py 의 score_candidates).
`{"name": "` 뒤에 함수 이름 21개를 하나씩 넣어 log 확률을 더하고 21개로 softmax → probs.jsonl 형식이 같아
refusal_metrics·style_report·negcat_report 를 그대로 쓴다. ours(전체 사전 기준)와 문턱값 숫자는 직접 비교하지 않는다

실행
    python -m src.prompt_only show --shot-set 0                 # 프롬프트 하나를 눈으로 (CPU)
    python -m src.prompt_only check                             # 토큰화·예시·정답 변환 점검 (CPU, 토크나이저만)
    python -m src.prompt_only generate --tiny --limit 4 --out runs/eval/P_tiny/preds.jsonl   # 랩탑: 작은 무작위 모델로 코드만 확인
    python -m src.prompt_only generate --shot-set 0 --test-file data/test.jsonl --out .../P_fs0/preds.jsonl    (GPU)
    python -m src.evaluate score --test-file data/test.jsonl --preds .../P_fs0/preds.jsonl --out .../P_fs0     (기존 채점 그대로)
    python -m src.prompt_only probs --shot-set 0 --test-file data/test.jsonl --preds .../preds.jsonl --out .../probs.jsonl  (GPU)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

from src.general import NEG_ID, TOOLS_TEXT, _gold_for_log, target_json, to_call
from src.preprocess.prompt import PROMPT_TEMPLATE, load_jsonl
from src.toy_api import FUNCTIONS

MODEL = "google/gemma-2b-it"
TRAIN = Path("data/train.jsonl")
N_POS, N_NEG = 4, 4
INSTRUCTION = (
    PROMPT_TEMPLATE.split("\n\n")[0]  # ours·G 와 같은 첫 문장
    + " If none of the functions can handle the query, call irrelevant_function with empty arguments."
    + ' Answer with one line of JSON only, in the form {"name": "<function name>", "arguments": {<parameter>: <value>}},'
    + " and fill in every parameter of the function."
)
PREFILL = '{"name": "'
STOP = "\n"


def pick_shots(shot_set: int, n_pos: int = N_POS, n_neg: int = N_NEG) -> list[dict]:
    """train.jsonl 에서 예시 뽑기. shot_set 이 같으면 항상 같은 예시 (seed = shot_set)."""
    rows = load_jsonl(TRAIN)
    rng = random.Random(shot_set)
    pos = [r for r in rows if r["kind"] == "positive"]
    funcs = rng.sample(sorted({r["function"] for r in pos}), n_pos)
    shots = [rng.choice([r for r in pos if r["function"] == f]) for f in funcs]
    shots += rng.sample([r for r in rows if r["kind"] == "negative"], n_neg)
    rng.shuffle(shots)
    return shots


def user_text(query: str, shots: list[dict]) -> str:
    parts = [INSTRUCTION, "", "Functions:", TOOLS_TEXT, ""]
    if shots:
        parts.append("Examples:")
        for s in shots:
            parts += [f"Query: {s['query']}", f"Response: {target_json(s)}", ""]
    parts.append(f"Query: {query}")
    return "\n".join(parts)


def build_prompt(query: str, shots: list[dict]) -> str:
    """Gemma 대화 형식 + 답 앞부분. <bos> 는 토크나이저가 붙인다 (tokenizer.apply_chat_template 과 같은 글인지 check 에서 확인)."""
    return f"<start_of_turn>user\n{user_text(query, shots)}<end_of_turn>\n<start_of_turn>model\n{PREFILL}"


def finish(text: str) -> str:
    """생성된 뒷부분 → 모델이 쓴 JSON 전체 (미리 채운 앞부분 + 첫 줄)."""
    return PREFILL + text.split(STOP)[0]


# ---------------------------------------------------------------- GPU 부분

def load(name: str, tiny: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    if tiny:  # 랩탑 디버깅: 구조만 Gemma 인 작은 무작위 모델 (출력은 의미 없음)
        from src.train import load_model
        model = load_model(name, tiny=True, vocab_size=len(tokenizer))
    else:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    return tokenizer, model.to(device).eval(), device


def _todo(a):
    test = load_jsonl(a.test_file)[: a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    done = {p["index"] for p in load_jsonl(a.out)} if a.out.exists() else set()
    return test, [(i, r) for i, r in enumerate(test) if i not in done], done


def _check_overlap(test: list[dict], shots: list[dict]) -> None:
    q = {s["query"] for s in shots}
    hit = [r["query"] for r in test if r["query"] in q]
    assert not hit, f"예시와 같은 test 문항: {hit[:3]}"


def _save_meta(a, shots: list[dict]) -> None:
    meta = {"model": a.model, "shot_set": a.shot_set, "n_shots": len(shots), "instruction": INSTRUCTION,
            "prefill": PREFILL, "shots": [{"query": s["query"], "response": target_json(s)} for s in shots]}
    (a.out.parent / "prompt_args.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def generate(a) -> None:
    import torch

    shots = [] if a.zero_shot else pick_shots(a.shot_set)
    test, todo, done = _todo(a)
    _check_overlap(test, shots)
    print(f"[생성] {len(test)}개 중 이미 {len(done)}개 → {len(todo)}개 → {a.out} | 예시 {len(shots)}개 (묶음 {a.shot_set})")
    if not todo:
        return
    _save_meta(a, shots)
    tokenizer, model, device = load(a.model, a.tiny)
    stop_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
    with a.out.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), a.batch_size):
            batch = todo[b: b + a.batch_size]
            enc = tokenizer([build_prompt(r["query"], shots) for _, r in batch], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                seq = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, eos_token_id=stop_ids,
                                     pad_token_id=tokenizer.pad_token_id, stop_strings=[STOP], tokenizer=tokenizer)
            new = seq[:, enc["input_ids"].shape[1]:]
            for j, (i, r) in enumerate(batch):
                ids = new[j].tolist()
                n = next((k + 1 for k, t in enumerate(ids) if t in stop_ids), len(ids))  # 멈춘 토큰까지 센다 (뒤는 pad)
                raw = finish(tokenizer.decode(ids[:n], skip_special_tokens=True))
                f.write(json.dumps({"index": i, "query": r["query"], "output": to_call(raw), "raw_output": raw,
                                    "new_tokens": n}, ensure_ascii=False) + "\n")
                k = b + j + 1
                if k <= 3 or k % 200 == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)} | Q: {r['query'][:60]}\n     정답: {_gold_for_log(r)}\n     생성: {raw[:120]!r}")
            f.flush()
    print(f"[저장] {a.out}")


def candidate_ids(tokenizer, prompt: str) -> tuple[list[int], list[list[int]]]:
    """(공통 앞부분, 함수 21개 각각의 뒷부분). src/general.py 의 candidate_ids 와 같은 방법 (프롬프트만 다름)."""
    full = [tokenizer(prompt + f["name"] + '"')["input_ids"] for f in FUNCTIONS]
    n = 0
    while all(len(x) > n for x in full) and len({x[n] for x in full}) == 1:
        n += 1
    return full[0][:n], [x[n:] for x in full]


def probs(a) -> None:
    from src.general import score_candidates

    shots = [] if a.zero_shot else pick_shots(a.shot_set)
    test, todo, done = _todo(a)
    print(f"[확률] {len(test)}개 중 이미 {len(done)}개 → {len(todo)}개 → {a.out}")
    if not todo:
        return
    preds = {p["index"]: p for p in load_jsonl(a.preds)}
    missing = [i for i, _ in todo if i not in preds]
    assert not missing, f"preds 에 없는 index {missing[:5]}... (generate 를 먼저 끝까지)"
    tokenizer, model, device = load(a.model, a.tiny)
    with a.out.open("a", encoding="utf-8") as f:
        for k, (i, r) in enumerate(todo, 1):
            assert preds[i]["query"] == r["query"], f"index {i} 질의가 preds 와 다름"
            prefix, conts = candidate_ids(tokenizer, build_prompt(r["query"], shots))
            logp = score_candidates(model, prefix, conts, device)
            m = max(logp)
            z = sum(math.exp(x - m) for x in logp)
            dist = [math.exp(x - m) / z for x in logp]
            best = max(range(len(dist)), key=dist.__getitem__)
            # chosen = greedy 생성이 고른 함수 (general.probs 와 같은 뜻). 이름을 못 읽으면 None
            out_call = preds[i]["output"]
            m_tok = re.match(r"^<nexa_(\d+)>", out_call.strip())
            tid = int(m_tok.group(1)) if m_tok else None
            func = {"step": None, "chosen": f"<nexa_{tid}>" if m_tok else None, "argmax": f"<nexa_{best}>",
                    "p_chosen": round(dist[tid], 6) if tid is not None and tid < len(dist) else None,
                    "p_irrelevant": round(dist[NEG_ID], 6), "dist": [round(x, 6) for x in dist]}
            f.write(json.dumps({"index": i, "query": r["query"], "output": out_call, "score_kind": "candidate_softmax21",
                                "logp": [round(x, 4) for x in logp], "func": func}, ensure_ascii=False) + "\n")
            f.flush()
            if k <= 3 or k % 200 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} | 생성 {func['chosen']} | 점수 1등 {FUNCTIONS[best]['name']} {dist[best]:.3f}"
                      f" | 거절 {dist[NEG_ID]:.4f} | 정답 {r['function']} | Q: {r['query'][:50]}")
    print(f"[저장] {a.out}")


# ---------------------------------------------------------------- 확인용 (CPU)

def show(a) -> None:
    shots = [] if a.zero_shot else pick_shots(a.shot_set)
    row = load_jsonl(Path("data/test.jsonl"))[0]
    p = build_prompt(row["query"], shots)
    head, tail = p.split("Functions:\n", 1)
    print(head + "Functions:\n" + tail.split("\n")[0] + "\n   ... (함수 20개 더) ...\n" + tail[tail.index("\n\n") + 2:]
          + "   ◀ 프롬프트 끝 / 모델이 이어 씀 ▶")
    print("\n정답:", target_json(row) if row["kind"] == "positive" else '{"name": "irrelevant_function", "arguments": {}}')


def check(a) -> None:
    """토크나이저만으로 확인: 대화 형식이 공식 chat template 과 같은지, 특수 토큰, 후보 21개, 정답 변환, 예시·test 겹침, 길이."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    q = "Take a selfie"
    shots0 = pick_shots(0)
    official = tok.apply_chat_template([{"role": "user", "content": user_text(q, shots0)}], tokenize=False,
                                       add_generation_prompt=True)
    ours = tok.decode(tok(build_prompt(q, shots0))["input_ids"])
    assert ours == official + PREFILL, "대화 형식이 chat template 과 다름"
    print("[1] 대화 형식 = tokenizer.apply_chat_template (+ 답 앞부분) ✓")
    ids = tok(build_prompt(q, shots0))["input_ids"]
    for t in ("<start_of_turn>", "<end_of_turn>"):
        assert tok.convert_tokens_to_ids(t) in ids, t
    assert ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
    print("[2] <bos> 1개, <start_of_turn>/<end_of_turn> 가 특수 토큰 하나로 들어감 ✓")
    prefix, conts = candidate_ids(tok, build_prompt(q, shots0))
    assert all(conts) and len({tuple(c) for c in conts}) == 21
    print(f"[3] 후보 21개: 공통 앞부분 {len(prefix)} 토큰, 이름 부분 {min(map(len, conts))}~{max(map(len, conts))} 토큰 ✓")
    rows = load_jsonl(TRAIN)
    bad = [r for r in rows if to_call(target_json(r)) != r["call"]]
    assert not bad, bad[:2]
    print(f"[4] train {len(rows)}개: 정답 JSON → 기존 채점 형식이 data 의 call 과 글자까지 같음 ✓")
    tests = ["data/test.jsonl", "data/style/dev_styled.jsonl", "data/massive_test.jsonl", "data/bfcl_test.jsonl",
             "data/raw/official/official_test.jsonl"]
    for s in range(3):
        shots = pick_shots(s)
        assert len({x["function"] for x in shots if x["kind"] == "positive"}) == N_POS
        for t in tests:
            if Path(t).exists():
                _check_overlap(load_jsonl(Path(t)), shots)
        n = len(tok(build_prompt("", shots))["input_ids"])
        print(f"[5] 예시 묶음 {s}: " + " | ".join(f"{x['kind'][:3]} {x['query'][:38]}" for x in shots))
        print(f"    프롬프트 (질의 빼고) {n} 토큰, test 문항과 겹침 없음 ✓")
    print(f"    예시 없이: {len(tok(build_prompt('', []))['input_ids'])} 토큰")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("show", "check", "generate", "probs"):
        g = sub.add_parser(name)
        g.add_argument("--model", default=MODEL)
        g.add_argument("--shot-set", type=int, default=0, help="예시 묶음 번호 (= 뽑는 seed)")
        g.add_argument("--zero-shot", action="store_true", help="예시 없이 (참고용)")
        if name in ("generate", "probs"):
            g.add_argument("--test-file", type=Path, default=Path("data/test.jsonl"))
            g.add_argument("--out", type=Path, required=True)
            g.add_argument("--limit", type=int, default=None)
            g.add_argument("--tiny", action="store_true", help="랩탑 디버깅: 작은 무작위 Gemma")
        if name == "generate":
            g.add_argument("--max-new-tokens", type=int, default=96)
            g.add_argument("--batch-size", type=int, default=16)
        if name == "probs":
            g.add_argument("--preds", type=Path, required=True, help="같은 test·예시 묶음으로 generate 한 preds.jsonl")
    a = p.parse_args()
    {"show": show, "check": check, "generate": generate, "probs": probs}[a.cmd](a)


if __name__ == "__main__":
    main()
