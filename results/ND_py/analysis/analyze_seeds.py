# seed 0·1·2 비교 (양식체 390문장 + 공식 210). 저장소 루트에서 실행. seed 0 은 말투 test 전체 채점에서 style_index 로 뽑는다.
import json, random, sys, statistics as st
sys.stdout.reconfigure(encoding="utf-8")
def L(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
F = L("runs/fieldswap/form_all.jsonl"); O = L("data/raw/official/official_test.jsonl")
neg = [i for i, r in enumerate(F) if r["kind"] == "negative"]; pos = [i for i, r in enumerate(F) if r["kind"] == "positive"]
opos = [i for i, r in enumerate(O) if r["kind"] == "positive"]
def refl(by, keys): return [1 if (by[k].get("func") and by[k]["func"]["chosen"] == "<nexa_20>") else 0 for k in keys]
def corl(by, keys):
    if by is None: return None
    return [1 if by[k].get("outcome") == "correct" else 0 for k in keys]
import os
def opt(p): return {r["index"]: r for r in L(p)} if os.path.exists(p) else None
def load(m, s):
    if s == 0:
        pf = {r["index"]: r for r in L(f"runs/eval/style/{m}/probs.jsonl")}; sf = opt(f"runs/eval/style/{m}/scored.jsonl")
        kf = [r["style_index"] for r in F]
        po = {r["index"]: r for r in L(f"runs/eval_official/{m}/probs.jsonl")}; so = opt(f"runs/eval_official/{m}/scored.jsonl")
    else:
        n = f"{m}_s{s}"
        pf = {r["index"]: r for r in L(f"runs/seeds/{n}/form/probs.jsonl")}; sf = {r["index"]: r for r in L(f"runs/seeds/{n}/form/scored.jsonl")}
        kf = list(range(len(F)))
        po = {r["index"]: r for r in L(f"runs/seeds/{n}/official/probs.jsonl")}; so = {r["index"]: r for r in L(f"runs/seeds/{n}/official/scored.jsonl")}
    ko = list(range(len(O)))
    return dict(fref=refl(pf, kf), fcor=corl(sf, kf), oref=refl(po, ko), ocor=corl(so, ko))
M = ["ours_a6000", "ND_py", "ND"]; S = [0, 1, 2]
D = {(m, s): load(m, s) for m in M for s in S}
D[("ours", 0)] = load("ours", 0)
def boot(A, B, idx):
    rng = random.Random(0); ds = []
    for _ in range(1000):
        x = [rng.choice(idx) for _ in idx]; ds.append(sum(B[i] - A[i] for i in x) / len(idx))
    ds.sort(); d = sum(B[i] - A[i] for i in idx) / len(idx); lo, hi = ds[24], ds[974]
    return d, f"{d*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}]{' *' if lo > 0 or hi < 0 else ''}"
rows = [("양식체 negative 거절 (199)", "fref", neg), ("양식체 positive 정답 (191)", "fcor", pos),
        ("양식체 positive 과잉 거절 (191)", "fref", pos), ("공식 210 정답", "ocor", list(range(len(O)))),
        ("공식 positive 과잉 거절 (%d)" % len(opos), "oref", opos)]
for title, key, idx in rows:
    print(f"\n== {title}")
    pct = lambda v: sum(v[i] for i in idx) / len(idx) * 100
    if D['ours',0][key] is not None: print(f"  {'원래 ours(A100)':14s} seed0 {pct(D['ours',0][key]):5.1f}")
    for m in M:
        vs = [pct(D[m, s][key]) for s in S]
        cnt = [sum(D[m, s][key][i] for i in idx) for s in S]
        print(f"  {m:14s} " + "  ".join(f"s{s} {v:5.1f}({c})" for s, v, c in zip(S, vs, cnt)) + f"  | 평균 {st.mean(vs):5.1f}  범위 {min(vs):.1f}~{max(vs):.1f}")
print("\n== seed 마다 짝지은 차이 (양식체 negative 거절, 같은 seed 끼리)")
for a, b in [("ND_py", "ND"), ("ours_a6000", "ND_py"), ("ours_a6000", "ND")]:
    for s in S: print(f"  s{s} {b}-{a}: {boot(D[a, s]['fref'], D[b, s]['fref'], neg)[1]}")
print("\n== 원래 ours 와 다시 학습한 ours seed 들 (양식체 negative 거절)")
for s in S: print(f"  ours_a6000_s{s} - ours: {boot(D['ours',0]['fref'], D['ours_a6000', s]['fref'], neg)[1]}")
print("\n== 같은 모델 seed 끼리 차이 (흔들림 크기, 양식체 negative)")
for m in M:
    for a, b in [(0, 1), (0, 2), (1, 2)]: print(f"  {m} s{b}-s{a}: {boot(D[m, a]['fref'], D[m, b]['fref'], neg)[1]}")
# 칸 이름 단서: topic/subject 칸이 있는 negative 의 거절
import re
def has(q, k): return re.search(rf'(^|;)\s*{k}\s*[:=]', q, re.I) is not None
for k in ["topic", "subject"]:
    ii = [i for i in neg if has(F[i]["query"], k)]
    print(f"\n== {k} 칸 negative 거절 ({len(ii)}문장)")
    for m in M: print(f"  {m:14s} " + "  ".join(f"s{s} {sum(D[m, s]['fref'][i] for i in ii)}" for s in S))
