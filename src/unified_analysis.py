"""(논문에 없는 추가) 실험 U 결과 뒤 분석: U 가 사람 질문에서 왜 더 거절했나.

후보 A: "짧은 명령 = 호출" 단서가 사라졌다 (ours negative 에는 짧은 명령이 1.8%, U negative 13.2%)
  → U 의 거절 증가가 짧은 명령에 몰려 있어야 한다
후보 B: U negative 가 지원 함수 바로 옆 요청(알람 삭제·노트·리마인더 등)이라 경계가 좁아졌다
  → U 만 거절한 positive 가 U train negative 와 (다른 positive 보다) 더 닮았어야 하고,
    가장 닮은 negative 가 같은 주제의 가짜 API 에서 와야 한다

greedy 거절 = probs.jsonl 의 func.chosen == "<nexa_20>" (판정과 같은 정의).

랩탑, 저장소 루트에서. 필요: data/raw/u_final/{massive,bfcl}/{ours,U}/{scored,probs}.jsonl
(Drive runs/eval_{massive,bfcl}_final/{ours,U}/ 에서 받은 것), 임베딩 모델 BAAI/bge-small-en-v1.5
    python -m src.unified_analysis | tee data/raw/u_final/analysis.txt
"""
import json, os, re, sys, collections
os.environ["USE_TF"] = "0"
import numpy as np, torch
from scipy.stats import mannwhitneyu
from transformers import AutoModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
from src.refusal_metrics import refusal_scores

L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
SETS = {"massive": "data/massive_test.jsonl", "bfcl": "data/bfcl_test.jsonl"}
D = "data/raw/u_final"
utrain = L("data/unified/train.jsonl")
uneg = [r for r in utrain if r["kind"] == "negative"]
upos = [r for r in utrain if r["kind"] == "positive"]
oneg = [r for r in L("data/train.jsonl") if r["kind"] == "negative"]

tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5"); mdl = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").eval()
@torch.no_grad()
def emb(xs):
    out = []
    for k in range(0, len(xs), 64):
        b = tok(xs[k:k + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
        out.append(torch.nn.functional.normalize(mdl(**b).last_hidden_state[:, 0], dim=-1))
    return torch.cat(out).numpy()
EUN, EUP, EON = emb([r["query"] for r in uneg]), emb([r["query"] for r in upos]), emb([r["query"] for r in oneg])

words = lambda q: len(q.split())
def short_cmd(q):  # train 에서 센 것과 같은 정의: 5단어 이하, 물음표 없음
    return words(q) <= 5 and not q.rstrip().endswith("?")
def pct(a, b): return f"{100 * a / b:5.1f}% ({a}/{b})" if b else "   -"

for name, path in SETS.items():
    test = L(path); n = len(test)
    P = {m: {p["index"]: p for p in L(f"{D}/{name}/{m}/probs.jsonl")} for m in ("ours", "U")}
    S = {m: refusal_scores(list(P[m].values()), n, "irr") for m in ("ours", "U")}
    ref = {m: {i for i in range(n) if (P[m][i].get("func") or {}).get("chosen") == "<nexa_20>"} for m in ("ours", "U")}
    pos = [i for i in range(n) if test[i]["kind"] == "positive"]
    neg = [i for i in range(n) if test[i]["kind"] == "negative"]
    print(f"\n{'#' * 8} {name.upper()} (positive {len(pos)}, negative {len(neg)})")

    # 1. positive 를 누가 거절했나
    G = {"U 만 거절": [i for i in pos if i in ref["U"] and i not in ref["ours"]],
         "ours 만 거절": [i for i in pos if i in ref["ours"] and i not in ref["U"]],
         "둘 다 거절": [i for i in pos if i in ref["U"] and i in ref["ours"]],
         "둘 다 호출": [i for i in pos if i not in ref["U"] and i not in ref["ours"]]}
    print("[positive 를 누가 거절했나 (greedy)]")
    for g, ix in G.items(): print(f"  {g:10s} {len(ix):4d}")

    # 2. 후보 A: 문장 모양별 거절률
    print("[후보 A] positive 거절률을 문장 모양별로")
    buckets = {"짧은 명령 (≤5단어, ? 없음)": [i for i in pos if short_cmd(test[i]["query"])],
               "짧은 질문 (≤5단어, ?)": [i for i in pos if words(test[i]["query"]) <= 5 and not short_cmd(test[i]["query"])],
               "6~9단어": [i for i in pos if 6 <= words(test[i]["query"]) <= 9],
               "10단어 이상": [i for i in pos if words(test[i]["query"]) >= 10]}
    for b, ix in buckets.items():
        o = sum(i in ref["ours"] for i in ix); u = sum(i in ref["U"] for i in ix)
        print(f"  {b:24s} ours {pct(o, len(ix))}  U {pct(u, len(ix))}  차이 {100 * (u - o) / max(len(ix), 1):+.1f}%p")
    # negative 쪽도 (거절률)
    print("[후보 A] negative 거절률을 문장 모양별로")
    for b, f in (("짧은 명령", lambda q: short_cmd(q)), ("그 외", lambda q: not short_cmd(q))):
        ix = [i for i in neg if f(test[i]["query"])]
        o = sum(i in ref["ours"] for i in ix); u = sum(i in ref["U"] for i in ix)
        print(f"  {b:24s} ours {pct(o, len(ix))}  U {pct(u, len(ix))}")

    # 3. 후보 B: train negative 와 닮음
    EQ = emb([test[i]["query"] for i in range(n)])
    su, au = (EQ @ EUN.T).max(1), (EQ @ EUN.T).argmax(1)
    sp = (EQ @ EUP.T).max(1)
    so = (EQ @ EON.T).max(1)
    print("[후보 B] positive 가 train 문장과 얼마나 닮았나 (bge 코사인, 가장 닮은 1개, 그룹 평균)")
    print(f"  {'그룹':10s} {'U neg':>7s} {'U pos':>7s} {'neg-pos':>8s} {'ours neg':>9s}")
    for g, ix in G.items():
        if not ix: continue
        print(f"  {g:10s} {su[ix].mean():7.3f} {sp[ix].mean():7.3f} {(su[ix] - sp[ix]).mean():+8.3f} {so[ix].mean():9.3f}")
    a, b = G["U 만 거절"], G["둘 다 호출"]
    if a and b:
        d = su - sp
        print(f"  U 만 거절 vs 둘 다 호출: (U neg − U pos) 유사도 차이 Mann-Whitney p = {mannwhitneyu(d[a], d[b]).pvalue:.4f}")
        print(f"  U neg 유사도만: p = {mannwhitneyu(su[a], su[b]).pvalue:.4f}")
    print("[후보 B] U 만 거절한 positive 의 가장 닮은 U negative 가 어느 가짜 API 에서 왔나 (상위 10)")
    c = collections.Counter(uneg[au[i]]["fake_api"] for i in G["U 만 거절"])
    print("  " + ", ".join(f"{k} {v}" for k, v in c.most_common(10)))

    # 함수별 U 만 거절
    print("[U 만 거절] 함수별 (전체 positive 중)")
    fc = collections.Counter(test[i]["function"] for i in pos)
    uc = collections.Counter(test[i]["function"] for i in G["U 만 거절"])
    for f, k in uc.most_common(): print(f"  {f:28s} {k:3d} / {fc[f]}")

    # irr 점수 분포: 기준선 이동인가
    print("[거절 점수] positive 의 <nexa_20> 확률 중앙값: "
          f"ours {np.median([S['ours'][i] for i in pos]):.4f}  U {np.median([S['U'][i] for i in pos]):.4f} | "
          f"negative: ours {np.median([S['ours'][i] for i in neg]):.4f}  U {np.median([S['U'][i] for i in neg]):.4f}")

    print("[U 만 거절 예시] 질문 | 가장 닮은 U negative (가짜 API, 유사도)")
    for i in sorted(G["U 만 거절"], key=lambda i: -su[i])[:25]:
        j = au[i]
        print(f"  {test[i]['function'][:18]:18s} | {test[i]['query'][:60]:60s} | {uneg[j]['query'][:60]} ({uneg[j]['fake_api']}, {su[i]:.2f})")

    # negative: U 가 새로 호출해 버린 것
    newcall = [i for i in neg if i in ref["ours"] and i not in ref["U"]]
    newref = [i for i in neg if i in ref["U"] and i not in ref["ours"]]
    print(f"[negative] U 만 호출해 버림 {len(newcall)}, U 만 거절 {len(newref)}")
    for i in newcall[:20]:
        print(f"  {test[i].get('neg_type', ''):20s} | {test[i]['query'][:70]:70s} → {P['U'][i]['func']['chosen']}")
