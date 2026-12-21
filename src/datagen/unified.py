"""실험 U (EXPERIMENT_DESIGN.md 4.8절): negative 를 가짜 API 설명문 + positive 와 같은 프롬프트로 만든다. (논문에 없는 추가)

positive 와 같은 점
- 프롬프트: `prompts.positive_queries` 를 글자 그대로 (가짜 API 설명문을 API 자리에 넣음)
- 말투: 배치마다 `prompts.STYLES` 6개 중 하나를 rng.choice (generate.generate_queries 와 같은 코드 모양)
- 배치 10, overgen 1.5, gemini-3.8-flash, thinking low, workers 4, train seed 0 / test seed 1
- 이름·도시 후보: 같은 `ValuePools` (train 은 train 후보, test 는 test 후보)
- 중복·호출어 제거 규칙 (generate._norm, _WAKE_WORD)
ours negative 와 같은 점: 검증은 `process_negatives` (`verify_negative` 프롬프트 그대로) 한 번
추가: 기존 positive(data/train.jsonl, data/test.jsonl) 와 같은 문장은 뺀다. test 는 train 과 같은 문장을 뺀다

예) 프롬프트만 보기:   python -m src.datagen.unified --dry-run --apis manage_clock
    소규모:           python -m src.datagen.unified --run u_small --apis manage_clock,chat_with_user --per-api 20 --splits train
    전체:             python -m src.datagen.unified --run u_full --build
    모자란 것 채우기:  python -m src.datagen.unified --run u_full --build --topup   (모자란 API 만 추가 생성)

결과: data/raw/<run>/
- queries.jsonl    생성 질의 (중복·호출어 제거 후, fake_api·split·variant(말투) 포함)
- dropped.jsonl    중복·호출어로 뺀 질의와 이유
- negatives.jsonl  검증 결과 (status, reason = 처리할 수 있다고 본 지원 함수)
- {train,test}.jsonl  API 별 할당량만큼 고른 negative
- api_report.json  API 별 생성·중복·탈락·선택 수 (탈락 비율 기록용)
- review.csv, usage.jsonl
--build 를 주면 기존 positive 와 합쳐 data/unified/{train,test}.jsonl 을 만든다.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict

from src.datagen import prompts
from src.datagen.fake_apis import FAKE_APIS, quota
from src.datagen.generate import (IRRELEVANT, ROOT, _WAKE_WORD, _cached, _norm, _read_jsonl, _run_parallel,
                                  _write_jsonl, _write_review_csv, process_negatives)
from src.datagen.pools import ValuePools
from src.toy_api import FUNCTIONS

BY_NAME = {f["name"]: f for f in FAKE_APIS}
SPLIT_SEED = {"train": 0, "test": 1}  # positive 를 만든 run 과 같게 (train seed 0, test seed 1)
KEYS = ["kind", "function", "token_id", "query", "args", "call"]


def fake_candidates(pools: ValuePools, kind: str | None, n: int) -> list[str]:
    """pools.candidates 와 같은 문장 모양. 이름은 send_text_message 줄을 그대로, 도시는 장소 인자용으로."""
    if kind == "first_names":
        return ["Contact names to choose from (a relation like 'Mom' is also fine sometimes): "
                + ", ".join(pools.first_names(n))]
    if kind == "cities":
        return ["Cities to choose from (a more specific place in the city is also fine): "
                + ", ".join(pools.cities_sample(n))]
    return []


def existing_positive_keys() -> set[str]:
    keys = set()
    for name in ("train.jsonl", "test.jsonl"):
        keys |= {_norm(r["query"]) for r in _read_jsonl(ROOT / "data" / name) if r["kind"] == "positive"}
    return keys


def generate(llm, apis: list[dict], targets: dict[str, dict[str, int]], overgen: float, batch: int,
             workers: int, seed_offset: int) -> tuple[list[dict], list[dict]]:
    """split 마다 positive 와 같은 순서로 배치를 만든다: API 마다 ceil(목표 × overgen / batch) 번, 배치마다 말투 하나."""
    jobs, metas = [], []
    for split, per_api in targets.items():
        rng = random.Random(SPLIT_SEED[split] + seed_offset)
        pools = ValuePools(split, SPLIT_SEED[split] + seed_offset)
        for f in apis:
            for _ in range(math.ceil(per_api[f["name"]] * overgen / batch)):
                style = rng.choice(prompts.STYLES)
                candidates = fake_candidates(pools, f["candidates"], batch)
                jobs.append((prompts.positive_queries(f, batch, style, candidates), prompts.QUERIES_SCHEMA))
                metas.append({"kind": "negative", "token_id": IRRELEVANT, "variant": style, "split": split,
                              "fake_api": f["name"], "category": f["category"]})

    print(f"① queries: {len(jobs)} calls")
    # train 을 먼저 처리하므로 test 에서 train 과 같은 문장은 중복으로 빠진다 (ours negative 도 train/test 가 겹치지 않음)
    seen = existing_positive_keys()
    pos_keys = set(seen)
    rows, dropped = [], []
    for meta, out in zip(metas, _run_parallel(llm, jobs, workers)):
        for q in (out or {}).get("queries", []):
            key = _norm(q)
            reason = ("empty" if not key else "same as existing positive" if key in pos_keys
                      else "duplicate" if key in seen else "wake word" if _WAKE_WORD.search(q) else None)
            if reason:
                dropped.append({**meta, "query": q, "reason": reason})
                continue
            seen.add(key)
            rows.append({"id": len(rows), **meta, "function": FUNCTIONS[IRRELEVANT]["name"], "query": q.strip()})
    print(f"   {len(rows)} unique queries, dropped {dict(Counter(d['reason'] for d in dropped))}")
    return rows, dropped


def select(negatives: list[dict], targets: dict[str, dict[str, int]], seed: int) -> dict[str, list[dict]]:
    """API 마다 따로 섞는다 (보충 생성으로 한 API 의 후보가 늘어도 다른 API 의 선택은 그대로)."""
    out = {}
    for split, per_api in targets.items():
        chosen = []
        for name, n in per_api.items():
            passed = [r for r in negatives if r["split"] == split and r["fake_api"] == name and r["status"] == "passed"]
            random.Random(f"{seed}-{split}-{name}").shuffle(passed)
            chosen += passed[:n]
        out[split] = chosen
    return out


def topup(llm, queries, dropped, negatives, targets, batch, workers, max_rounds=3):
    """할당량을 못 채운 (split, API) 만 배치를 더 만든다. 생성·검증은 본 실행과 같은 함수·프롬프트.
    test 에서 train 과 겹치는 문장이 빠져 모자란 경우용. 말투·후보는 별도 시드(topup-<split>-<round>)."""
    seen = existing_positive_keys() | {_norm(r["query"]) for r in queries}
    pos_keys = existing_positive_keys()
    for rnd in range(1, max_rounds + 1):
        short = {(s, n): want - sum(r["split"] == s and r["fake_api"] == n and r["status"] == "passed" for r in negatives)
                 for s, per_api in targets.items() for n, want in per_api.items()}
        short = {k: v for k, v in short.items() if v > 0}
        if not short:
            break
        print(f"④ top-up round {rnd}: {short}")
        jobs, metas = [], []
        for (split, name), _ in short.items():
            rng = random.Random(f"topup-{split}-{rnd}-{name}")
            pools = ValuePools(split, 1000 + rnd)
            f = BY_NAME[name]
            style = rng.choice(prompts.STYLES)
            jobs.append((prompts.positive_queries(f, batch, style, fake_candidates(pools, f["candidates"], batch)),
                         prompts.QUERIES_SCHEMA))
            metas.append({"kind": "negative", "token_id": IRRELEVANT, "variant": style, "split": split,
                          "fake_api": name, "category": f["category"], "topup": rnd})
        new = []
        for meta, out in zip(metas, _run_parallel(llm, jobs, workers)):
            for q in (out or {}).get("queries", []):
                key = _norm(q)
                reason = ("empty" if not key else "same as existing positive" if key in pos_keys
                          else "duplicate" if key in seen else "wake word" if _WAKE_WORD.search(q) else None)
                if reason:
                    dropped.append({**meta, "query": q, "reason": reason})
                    continue
                seen.add(key)
                new.append({"id": len(queries) + len(new), **meta, "function": FUNCTIONS[IRRELEVANT]["name"],
                            "query": q.strip()})
        queries += new
        negatives += process_negatives(llm, new, batch, workers)
    return queries, dropped, negatives


def api_report(apis, targets, queries, dropped, negatives, chosen) -> list[dict]:
    rep = []
    for split, per_api in targets.items():
        for f in apis:
            name = f["name"]
            q = [r for r in queries if r["split"] == split and r["fake_api"] == name]
            d = Counter(r["reason"] for r in dropped if r["split"] == split and r["fake_api"] == name)
            neg = [r for r in negatives if r["split"] == split and r["fake_api"] == name]
            rej = [r for r in neg if r["status"] != "passed"]
            rep.append({"split": split, "fake_api": name, "category": f["category"],
                        "generated": len(q) + sum(d.values()), "dropped": dict(d), "unique": len(q),
                        "verify_rejected": len(rej), "reject_rate": round(len(rej) / max(len(neg), 1), 3),
                        "rejected_as": dict(Counter(r["reason"].removeprefix("handled by ") for r in rej)),
                        "passed": len(neg) - len(rej), "used": sum(r["fake_api"] == name for r in chosen[split]),
                        "quota": per_api[name]})
    return rep


def print_report(rep: list[dict], chosen: dict[str, list[dict]]) -> None:
    print("\n=== API 별 ===")
    print(f"{'split':6}{'fake API':28}{'생성':>5}{'중복등':>6}{'검증탈락':>9}{'탈락률':>7}{'선택/할당':>10}  탈락 사유(지원 함수)")
    for r in rep:
        flag = "" if r["used"] >= r["quota"] else "  << short"
        print(f"{r['split']:6}{r['fake_api']:28}{r['generated']:5}{sum(r['dropped'].values()):6}"
              f"{r['verify_rejected']:9}{r['reject_rate']:7.1%}{r['used']:>6}/{r['quota']:<3}  "
              f"{r['rejected_as'] or ''}{flag}")
    for split, rows in chosen.items():
        print(f"{split}: 말투 분포 {dict(Counter(r['variant'] for r in rows))}")


def build(chosen: dict[str, list[dict]]) -> None:
    """기존 positive (data/{train,test}.jsonl 의 positive 그대로) + U negative → data/unified/{train,test}.jsonl"""
    out_dir = ROOT / "data" / "unified"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_keys = set()
    for split in ("train", "test"):
        pos = [r for r in _read_jsonl(ROOT / "data" / f"{split}.jsonl") if r["kind"] == "positive"]
        neg = [{**{k: r[k] for k in KEYS}, "fake_api": r["fake_api"]} for r in chosen[split]]
        rows = pos + neg
        if split == "train":
            train_keys = {_norm(r["query"]) for r in rows}
        else:
            for r in rows:
                r["seen_in_train"] = _norm(r["query"]) in train_keys
        _write_jsonl(out_dir / f"{split}.jsonl", rows)
        print(f"saved: data/unified/{split}.jsonl  (positive {len(pos)}, negative {len(neg)})")


def _dry_run(apis: list[dict]) -> None:
    pools = ValuePools("train", 0)
    for f in apis:
        text = prompts.positive_queries(f, 10, prompts.STYLES[1], fake_candidates(pools, f["candidates"], 10))
        print(f"\n{'=' * 30} ① {f['name']} {'=' * 30}\n{text}")
    print(f"\n{'=' * 30} ③ verify negative (ours 와 같음) {'=' * 30}\n"
          + prompts.verify_negative([{"id": 0, "query": "<example query>"}]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="u_full", help="output folder name under data/raw/")
    p.add_argument("--apis", default="all", help="comma-separated fake API names, or 'all'")
    p.add_argument("--splits", default="train,test")
    p.add_argument("--train", type=int, default=2000, help="train negatives (split over APIs by fake_apis.quota)")
    p.add_argument("--test", type=int, default=400)
    p.add_argument("--per-api", type=int, default=None, help="소규모 실행용: API 마다 이 개수 (quota 대신)")
    p.add_argument("--overgen", type=float, default=1.5)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", default="gemini-3.8-flash")
    p.add_argument("--thinking", default="low", choices=["minimal", "low", "medium", "high"])
    p.add_argument("--seed", type=int, default=0, help="선택(select) 시드. 생성 시드는 split 별 0/1 에 더해진다")
    p.add_argument("--topup", action="store_true", help="할당량을 못 채운 API 만 배치를 더 만들어 채운다")
    p.add_argument("--build", action="store_true", help="data/unified/{train,test}.jsonl 생성 (전체 실행에서만)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    if a.apis == "all":
        apis = FAKE_APIS
    else:
        names = [n.strip() for n in a.apis.split(",")]
        unknown = [n for n in names if n not in BY_NAME]
        if unknown:
            p.error(f"unknown fake API(s): {unknown}")
        apis = [f for f in FAKE_APIS if f["name"] in names]  # fake_apis 순서 유지

    if a.dry_run:
        _dry_run(apis)
        return

    splits = [s.strip() for s in a.splits.split(",")]
    full = {"train": quota(a.train), "test": quota(a.test)}
    targets = {s: {f["name"]: (a.per_api if a.per_api else full[s][f["name"]]) for f in apis} for s in splits}
    if a.build and (a.per_api or len(apis) != len(FAKE_APIS) or set(splits) != {"train", "test"}):
        p.error("--build 은 모든 API·두 split·quota 로 돌린 전체 실행에서만")

    from src.datagen.llm import Gemini
    llm = Gemini(a.model, thinking_level=a.thinking)
    out_dir = ROOT / "data" / "raw" / a.run
    out_dir.mkdir(parents=True, exist_ok=True)

    qpath, dpath = out_dir / "queries.jsonl", out_dir / "dropped.jsonl"
    if qpath.exists():
        print(f"[skip] {qpath.relative_to(ROOT)} already exists")
        queries, dropped = _read_jsonl(qpath), (_read_jsonl(dpath) if dpath.exists() else [])
    else:
        queries, dropped = generate(llm, apis, targets, a.overgen, a.batch, a.workers, 0)
        _write_jsonl(qpath, queries)
        _write_jsonl(dpath, dropped)
    negatives = _cached(out_dir / "negatives.jsonl", lambda: process_negatives(llm, queries, a.batch, a.workers))

    if a.topup:
        queries, dropped, negatives = topup(llm, queries, dropped, negatives, targets, a.batch, a.workers)
        _write_jsonl(qpath, queries)
        _write_jsonl(dpath, dropped)
        _write_jsonl(out_dir / "negatives.jsonl", negatives)
    chosen = select(negatives, targets, a.seed)
    for split, rows in chosen.items():
        _write_jsonl(out_dir / f"{split}.jsonl", rows)
    rep = api_report(apis, targets, queries, dropped, negatives, chosen)
    (out_dir / "api_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_review_csv(out_dir / "review.csv", negatives, [r for rows in chosen.values() for r in rows])
    print_report(rep, chosen)

    if a.build:
        build(chosen)
    cost = llm.cost_usd()
    with open(out_dir / "usage.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({**llm.usage, "model": a.model, "thinking": a.thinking, "cost_usd": cost, "args": vars(a)},
                           ensure_ascii=False) + "\n")
    print(f"\ntokens: input {llm.usage['input']:,}  output {llm.usage['output']:,}  thought {llm.usage['thought']:,}  "
          f"({llm.usage['calls']} calls)  ≈ ${cost:.3f}")


if __name__ == "__main__":
    main()
