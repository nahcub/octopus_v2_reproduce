# 칸 이름 실험 판정 (RULES.md) + 다시 학습한 ours 비교. 저장소 루트에서 실행. 짝지은 bootstrap 1,000회 seed 0.
import json, random, sys
sys.stdout.reconfigure(encoding="utf-8")
def L(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
def ref(path, n):
    by = {r["index"]: r for r in L(path)}
    return [1 if (by[i].get("func") and by[i]["func"]["chosen"] == "<nexa_20>") else 0 for i in range(n)]
def boot(A, B, idx):  # B - A
    rng = random.Random(0); ds = []
    for _ in range(1000):
        s = [rng.choice(idx) for _ in idx]; ds.append(sum(B[i] - A[i] for i in s) / len(idx))
    ds.sort(); d = sum(B[i] - A[i] for i in idx) / len(idx)
    lo, hi = ds[24], ds[974]
    return f"{d*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}]{' *' if lo > 0 or hi < 0 else ''}  (A만 {sum(A[i] and not B[i] for i in idx)}, B만 {sum(B[i] and not A[i] for i in idx)})"
FS = "runs/fieldswap"; V = ["orig", "name", "nokey"]; M = ["ours_a6000", "ND_py", "ND"]
T = {v: L(f"{FS}/form_neg_{v}.jsonl") for v in V}; n = len(T["orig"])
R = {(m, v): ref(f"{FS}/{m}/{v}/probs.jsonl", n) for m in M for v in V}
allidx = list(range(n)); ch = [i for i in allidx if T["name"][i]["query"] != T["orig"][i]["query"]]
print(f"문항 {n}, name 에서 바뀐 문장 {len(ch)}")
print("\n거절 수 (전체 199 / 바뀐 35)")
for m in M:
    print(f"  {m:10s}", "  ".join(f"{v} {sum(R[m,v])}({sum(R[m,v])/n:.1%}) / {sum(R[m,v][i] for i in ch)}" for v in V))
print("\n판정 1: name - orig (바뀐 35문장)")
for m in M: print(f"  {m:10s}", boot(R[m, "orig"], R[m, "name"], ch))
print("\n판정 2: nokey - orig (199문장)")
for m in M: print(f"  {m:10s}", boot(R[m, "orig"], R[m, "nokey"], allidx))
print("\n판정 3: 모델 사이 (B - A)")
for v in V:
    for a, b in [("ND_py", "ND"), ("ours_a6000", "ND_py"), ("ours_a6000", "ND")]:
        print(f"  {v:5s} {b}-{a}:", boot(R[a, v], R[b, v], allidx))
# 다시 학습한 ours vs 원래 ours (말투 test 양식체 negative, 공식 210 positive 과잉 거절)
print("\n원래 ours vs 다시 학습한 ours")
S = L("data/style/dev_styled.jsonl"); ns = len(S)
fi = [i for i, r in enumerate(S) if r["style"] == "form" and r["kind"] == "negative"]
SR = {m: ref(f"runs/eval/style/{m}/probs.jsonl", ns) for m in ["ours", "ours_a6000", "ND_py", "ND", "G"]}
print("  양식체 negative 거절:", {m: f"{sum(SR[m][i] for i in fi)}" for m in SR})
for a, b in [("ours", "ours_a6000"), ("ours_a6000", "ND_py"), ("ours_a6000", "ND"), ("ours_a6000", "G")]:
    print(f"  {b}-{a}:", boot(SR[a], SR[b], fi))
# 말투별 negative 거절
for st in sorted({r["style"] for r in S}):
    ii = [i for i, r in enumerate(S) if r["style"] == st and r["kind"] == "negative"]
    print(f"  {st:8s} negative 거절 ours {sum(SR['ours'][i] for i in ii)} / ours_a6000 {sum(SR['ours_a6000'][i] for i in ii)} / {len(ii)}")
O = L("data/raw/official/official_test.jsonl"); no = len(O)
OR = {m: ref(f"runs/eval_official/{m}/probs.jsonl", no) for m in ["ours", "ours_a6000"]}
pi = [i for i, r in enumerate(O) if r["kind"] == "positive"]
print("  공식 positive 과잉 거절:", {m: sum(OR[m][i] for i in pi) for m in OR}, "|", boot(OR["ours"], OR["ours_a6000"], pi))
for m in ["ours", "ours_a6000"]:
    s = json.load(open(f"runs/eval_official/{m}/summary.json", encoding="utf-8"))["전체"]
    print(f"  공식 {m}: acc {s['acc']:.3f} positive {s.get('acc_positive', 0):.3f}")
