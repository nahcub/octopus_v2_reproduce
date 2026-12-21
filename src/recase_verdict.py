"""(논문에 없는 추가) 대소문자 인과 확인 판정 (EXPERIMENT_DESIGN.md 4.8.1절, 돌리기 전에 정한 규칙 그대로).

같은 문항을 원래 문장 / 겉모양만 바꾼 문장으로 채점한 두 결과를 짝지어 비교한다.
모델마다 "바꾼 뒤 − 원래" (변화) 를 내고, U 를 대조군으로 써서 "ours 변화 − U 변화" (차이의 차이) 도 낸다.
U 는 train 에서 대소문자가 positive·negative 에 고르게 있으므로, 겉모양 변화 자체의 효과(낯선 토큰 등)만 받는다고 본다.

지표 (모두 probs.jsonl 기준)
- positive / negative greedy 거절률: 첫 함수 토큰이 <nexa_20> 인 비율
- AUROC: <nexa_20> 확률로 positive / negative 를 가르는 능력
- 95% 구간: 문항을 복원 추출하는 짝지은 bootstrap 1,000회 (seed 0). 네 결과(ours·U × 원래·바꾼 뒤)에 같은 문항을 쓴다

판정 (주 변형 = massive_both, bfcl_both)
- 주 변형마다 "지름길 쪽": ours 의 positive 거절률 변화 구간이 예상 방향(MASSIVE 위, BFCL 아래)으로 0 을 벗어나고,
  차이의 차이(ours 변화 − U 변화) 구간도 같은 방향으로 0 을 벗어남
- 둘 다 지름길 쪽 → 지지 / 하나만 → 부분 지지 / 없음 → 지지 안 됨
- 차이의 차이 구간이 예상과 반대 방향으로 0 을 벗어나면 "반대" 로 따로 적는다

    python -m src.recase_verdict \
        --pair massive_both up   data/massive_test.jsonl <원래 결과 폴더> data/recase/massive_both.jsonl <바꾼 결과 폴더> \
        --pair bfcl_both   down  data/bfcl_test.jsonl    <원래 결과 폴더> data/recase/bfcl_both.jsonl    <바꾼 결과 폴더> \
        --primary massive_both --primary bfcl_both
    (결과 폴더 아래에 ours/probs.jsonl, U/probs.jsonl)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from src.refusal_metrics import auroc, load_jsonl, refusal_scores
from src.unified_verdict import ci, refused

N_BOOT, SEED = 1000, 0
MODELS = ("ours", "U")
KEYS = (("pos_refuse", "positive 거절률"), ("neg_refuse", "negative 거절률"), ("auroc", "AUROC"))


def stats(rows, irr, ref, idx):
    pos = [i for i in idx if rows[i]["kind"] == "positive"]
    neg = [i for i in idx if rows[i]["kind"] == "negative"]
    return {"pos_refuse": sum(ref[i] for i in pos) / len(pos),
            "neg_refuse": sum(ref[i] for i in neg) / len(neg),
            "auroc": auroc([irr[i] for i in pos], [irr[i] for i in neg])}


def load(test, d, m, n):
    probs = load_jsonl(Path(d) / m / "probs.jsonl")
    return refusal_scores(probs, n, "irr"), refused(probs, n)


def side(v, lo, hi):
    return "0 위" if lo > 0 else "0 아래" if hi < 0 else "0 포함"


def one_pair(name, expect, orig_test, orig_dir, var_test, var_dir):
    rows, vrows = load_jsonl(Path(orig_test)), load_jsonl(Path(var_test))
    n = len(rows)
    assert len(vrows) == n, f"{var_test} {len(vrows)} != {orig_test} {n}"
    for r, v in zip(rows, vrows):
        assert r["kind"] == v["kind"] and v.get("orig_query", r["query"]) == r["query"], "문항 순서가 다르다"
    res = {(m, w): load(t, d, m, n) for m in MODELS
           for w, t, d in (("orig", orig_test, orig_dir), ("var", var_test, var_dir))}
    full = list(range(n))
    point = {k: stats(rows, *res[k], full) for k in res}
    rng = random.Random(SEED)
    boot = {(m, k): [] for m in (*MODELS, "did") for k, _ in KEYS}
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        s = {k: stats(rows, *res[k], idx) for k in res}
        for k, _ in KEYS:
            ch = {m: s[(m, "var")][k] - s[(m, "orig")][k] for m in MODELS}
            for m in MODELS:
                boot[(m, k)].append(ch[m])
            boot[("did", k)].append(ch["ours"] - ch["U"])

    n_pos = sum(r["kind"] == "positive" for r in rows)
    print(f"\n== {name} (예상: ours positive 거절 {'오름' if expect == 'up' else '내림'}) "
          f"positive {n_pos}, negative {n - n_pos}")
    sides = {}
    for k, label in KEYS:
        fmt = (lambda v: f"{v:6.1%}") if k != "auroc" else (lambda v: f"{v:6.3f}")
        print(f"   {label}")
        ch = {}
        for m in MODELS:
            o, v = point[(m, "orig")][k], point[(m, "var")][k]
            lo, hi = ci(boot[(m, k)])
            ch[m] = v - o
            sides[(m, k)] = side(v - o, lo, hi)
            print(f"     {m:<5} 원래 {fmt(o)} → 바꾼 뒤 {fmt(v)}   변화 {v - o:+.3f} [{lo:+.3f}, {hi:+.3f}] {sides[(m, k)]}")
        lo, hi = ci(boot[("did", k)])
        sides[("did", k)] = side(ch["ours"] - ch["U"], lo, hi)
        print(f"     차이의 차이 (ours − U)        {ch['ours'] - ch['U']:+.3f} [{lo:+.3f}, {hi:+.3f}] {sides[('did', k)]}")

    # 문항이 뒤집힌 수 (positive, greedy 거절 기준)
    for m in MODELS:
        ro, rv = res[(m, "orig")][1], res[(m, "var")][1]
        pos = [i for i in full if rows[i]["kind"] == "positive"]
        neg = [i for i in full if rows[i]["kind"] == "negative"]
        print(f"   {m:<5} 뒤집힘: positive 호출→거절 {sum(not ro[i] and rv[i] for i in pos)}, 거절→호출 {sum(ro[i] and not rv[i] for i in pos)}"
              f" | negative 호출→거절 {sum(not ro[i] and rv[i] for i in neg)}, 거절→호출 {sum(ro[i] and not rv[i] for i in neg)}")
    if name.startswith("massive"):  # 서술용: ours–U 차이 중 얼마가 메워졌나
        gap = point[("U", "orig")]["pos_refuse"] - point[("ours", "orig")]["pos_refuse"]
        moved = point[("ours", "var")]["pos_refuse"] - point[("ours", "orig")]["pos_refuse"]
        if gap:
            print(f"   (서술) 원래 MASSIVE 의 positive 거절 차이 U − ours {gap:+.3f} 중 ours 가 바꾼 뒤 움직인 몫 {moved / gap:.0%}")

    want = "0 위" if expect == "up" else "0 아래"
    opp = "0 아래" if expect == "up" else "0 위"
    if sides[("ours", "pos_refuse")] == want and sides[("did", "pos_refuse")] == want:
        tag = "지름길 쪽"
    elif sides[("did", "pos_refuse")] == opp:
        tag = "반대"
    else:
        tag = "불확실"
    print(f"   → {tag}")
    return tag


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", nargs=6, action="append", required=True,
                   metavar=("NAME", "EXPECT", "ORIG_TEST", "ORIG_DIR", "VAR_TEST", "VAR_DIR"))
    p.add_argument("--primary", action="append", default=[], help="판정에 쓰는 변형 이름 (여러 번)")
    a = p.parse_args()
    tags = {}
    for name, expect, *rest in a.pair:
        assert expect in ("up", "down"), expect
        tags[name] = one_pair(name, expect, *rest)
    if a.primary:
        prim = [tags[n] for n in a.primary]
        k = sum(t == "지름길 쪽" for t in prim)
        verdict = "지지" if k == len(prim) else "부분 지지" if k else "지지 안 됨"
        extra = " (반대 방향 있음)" if "반대" in prim else ""
        print(f"\n판정 (주 변형 {', '.join(a.primary)}): **{verdict}**{extra}  (짝지은 bootstrap {N_BOOT}회, seed {SEED})")
    print(json.dumps(tags, ensure_ascii=False))


if __name__ == "__main__":
    main()
