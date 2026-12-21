"""(논문에 없는 추가) 실험 U 판정 (EXPERIMENT_DESIGN.md 4.8절 "지표"·"판정", 돌리기 전에 정한 규칙 그대로).

주 지표 (MASSIVE·BFCL 따로, U − ours)
- positive greedy 거절률: positive 중 첫 함수 토큰이 <nexa_20> 인 비율 (probs.jsonl 의 func.chosen. 함수 토큰이 없으면 거절 아님)
- AUROC: <nexa_20> 확률(irr) 로 positive / negative 를 가르는 능력 (src.refusal_metrics 와 같은 계산)
- 95% 구간: 같은 문항끼리 짝지은 bootstrap 1,000회 (seed 0). 문항을 복원 추출해 두 모델에 같이 쓴다

판정 (규칙을 위에서부터 보고 처음 맞는 것. 순서는 돌리기 전 2026-12-21 에 정함)
1. 나빠짐: AUROC 차이 구간이 하나라도 0 아래, 또는 positive 거절률 차이 구간이 하나라도 0 위
2. 경계 개선: AUROC 차이 구간이 하나 이상에서 0 위, 그리고 다른 하나에서 0 아래가 아님
3. 기준선만 이동: AUROC 차이 구간이 둘 다 0 을 포함하고, positive 거절률 차이 구간이 하나 이상에서 0 아래
4. 효과 없음: 주 지표 네 개의 구간이 모두 0 을 포함

    python -m src.unified_verdict \
        --set MASSIVE data/massive_test.jsonl <ours probs> <U probs> \
        --set BFCL    data/bfcl_test.jsonl    <ours probs> <U probs>
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from src.refusal_metrics import auroc, load_jsonl, refusal_scores

N_BOOT, SEED = 1000, 0


def refused(probs: list[dict], n: int) -> list[bool]:
    by = {p["index"]: p for p in probs}
    assert len(by) == n, f"probs {len(by)} != test {n}"
    return [bool(by[i].get("func")) and by[i]["func"]["chosen"] == "<nexa_20>" for i in range(n)]


def stats(rows, irr, ref, idx):
    pos = [i for i in idx if rows[i]["kind"] == "positive"]
    neg = [i for i in idx if rows[i]["kind"] == "negative"]
    return {"pos_refuse": sum(ref[i] for i in pos) / len(pos),
            "auroc": auroc([irr[i] for i in pos], [irr[i] for i in neg])}


def ci(xs):
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def one_set(name, test, base_probs, new_probs):
    rows = load_jsonl(Path(test)); n = len(rows)
    models = {}
    for tag, p in (("ours", base_probs), ("U", new_probs)):
        probs = load_jsonl(Path(p))
        models[tag] = (refusal_scores(probs, n, "irr"), refused(probs, n))
    full = list(range(n))
    point = {t: stats(rows, *models[t], full) for t in models}
    rng = random.Random(SEED)
    diffs = {"pos_refuse": [], "auroc": []}
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        a, b = stats(rows, *models["ours"], idx), stats(rows, *models["U"], idx)
        for k in diffs:
            diffs[k].append(b[k] - a[k])
    out = {}
    n_pos = sum(r["kind"] == "positive" for r in rows)
    print(f"\n== {name} ({test}: positive {n_pos}, negative {n - n_pos})")
    for k, label in (("pos_refuse", "positive greedy 거절률"), ("auroc", "AUROC (irr)")):
        lo, hi = ci(diffs[k])
        d = point["U"][k] - point["ours"][k]
        sign = "0 위" if lo > 0 else "0 아래" if hi < 0 else "0 포함"
        fmt = (lambda v: f"{v:.1%}") if k == "pos_refuse" else (lambda v: f"{v:.3f}")
        extra = (f" ({round(point['ours'][k] * n_pos)} → {round(point['U'][k] * n_pos)} / {n_pos})" if k == "pos_refuse" else "")
        print(f"   {label:<22} ours {fmt(point['ours'][k])}  U {fmt(point['U'][k])}{extra}  "
              f"차이 {d:+.3f} [{lo:+.3f}, {hi:+.3f}] → {sign}")
        out[k] = sign
    return out


def verdict(res: dict[str, dict[str, str]]) -> str:
    au = [r["auroc"] for r in res.values()]
    pr = [r["pos_refuse"] for r in res.values()]
    if "0 아래" in au or "0 위" in pr:
        return "나빠짐"
    if "0 위" in au and "0 아래" not in au:
        return "경계 개선"
    if all(a == "0 포함" for a in au) and "0 아래" in pr:
        return "기준선만 이동"
    if all(x == "0 포함" for x in au + pr):
        return "효과 없음"
    return "규칙 밖 (기록하고 따로 판단)"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", nargs=4, action="append", required=True, metavar=("NAME", "TEST", "OURS_PROBS", "U_PROBS"))
    a = p.parse_args()
    res = {s[0]: one_set(*s) for s in a.set}
    print(f"\n판정: **{verdict(res)}**  (구간: 짝지은 bootstrap {N_BOOT}회, seed {SEED})")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
