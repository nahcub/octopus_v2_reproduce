# 기존 runs/eval/compare3/greedy_boot.py 를 복사해 ND_py 를 더한 것 (원본은 그대로). 저장소 루트에서 실행.
# 짝지은 bootstrap: 문항을 복원추출 1,000회, seed 0 (짝마다 같은 seed 로 다시 시작 = 실험 G·ND 와 같은 방식)
import json, random, sys
sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
def L(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def refused(path, n):
    by = {r["index"]: r for r in L(path)}
    return [1 if (by[i].get("func") and by[i]["func"]["chosen"] == "<nexa_20>") else 0 for i in range(n)]
MODELS = ["ours", "ND_py", "ND", "G"]
PAIRS = [("ours", "ND_py"), ("ND_py", "ND"), ("ND_py", "G"), ("ours", "G"), ("ND", "G")]
def run(title, test, paths, idx_filter):
    rows = L(test); n = len(rows)
    idx = [i for i in range(n) if idx_filter(rows[i])]
    R = {m: refused(p, n) for m, p in paths.items()}
    print(f"\n== {title} (문항 {len(idx)}개, greedy 거절 수)")
    for m in R: print(f"  {m:6s} {sum(R[m][i] for i in idx)}  ({sum(R[m][i] for i in idx) / len(idx):.1%})")
    for a, b in PAIRS:
        rng = random.Random(0); ds = []
        for _ in range(1000):
            s = [rng.choice(idx) for _ in idx]
            ds.append(sum(R[b][i] - R[a][i] for i in s) / len(idx))
        ds.sort(); lo, hi = ds[24], ds[974]
        d = sum(R[b][i] - R[a][i] for i in idx) / len(idx)
        only_a = sum(R[a][i] and not R[b][i] for i in idx); only_b = sum(R[b][i] and not R[a][i] for i in idx)
        star = " *" if lo > 0 or hi < 0 else ""
        print(f"  {b}-{a}: {d*100:+.1f}%p  95% [{lo*100:+.1f}, {hi*100:+.1f}]{star}  ({a}만 거절 {only_a}, {b}만 거절 {only_b})")

T = "data/style/dev_styled.jsonl"
P = {m: f"runs/eval/style/{m}/probs.jsonl" for m in MODELS}
run("말투 test 양식체(form) negative 거절", T, P, lambda r: r["style"] == "form" and r["kind"] == "negative")

O = "data/raw/official/official_test.jsonl"
run("공식 210 positive 과잉 거절", O, {m: f"runs/eval_official/{m}/probs.jsonl" for m in MODELS}, lambda r: r["kind"] == "positive")
from src.neg_categories import load
cats = load()
D = {m: f"runs/eval/{m}/probs.jsonl" for m in MODELS}
for c in ["smart_home", "phone_settings", "other_apps"]:
    run(f"우리 test negative {c}", "data/test.jsonl", D, lambda r, c=c: r["kind"] == "negative" and cats.get(r["query"]) == c)
run("우리 test near-miss negative 3범주 합", "data/test.jsonl", D,
    lambda r: r["kind"] == "negative" and cats.get(r["query"]) in ("smart_home", "phone_settings", "other_apps"))
