"""(논문에 없는 추가, 결과를 본 뒤의 분석 = 미리 정하지 않은 분석)
학습 문장의 말투를 Biber (1988) 문체 특징 67개로 다시 잰다. bge 임베딩(src/style_map.py)은 뜻을 보는 검색용이라
말투를 무시하고 소문자로 바꿔 읽고, src/style_features.py 의 14개 특징은 임의로 정한 것이라 표준 도구로 다시 본다.

도구: pybiber 0.3.1 (Biber 특징 67개, spaCy en_core_web_sm 으로 품사·의존 구문 분석). polars 1.x 필요 (2.x 는 pybiber 가 깨짐).
무리: ours positive (= U positive, 같은 문장) / ours negative / U negative. 참고로 MASSIVE·BFCL (사람), dev_styled 말투 6개.

두 단위로 잰다.
  - 문장 단위: 문장 하나 = 문서 하나. 5~20단어라 특징 대부분이 0 이다 (1000토큰당 빈도라 값이 튄다).
  - 덩어리 단위: 같은 무리 문장을 섞어 이어 붙여 약 150단어(100단어 미만 남은 것은 버림) 덩어리를 문서로 본다.
    문장마다 따로 구문 분석한 결과를 이어 붙이므로 문장 경계는 그대로다. 무리 평균의 차이를 보는 용도.
축:
  (a) Biber 원래 차원 7개에 투영 (pybiber mda_biber). 주의: 특징 표준화는 Biber 의 원래 말뭉치가 아니라
      우리 학습 3무리의 평균·표준편차로 한다 (pybiber 방식). 점수는 '우리 데이터 안에서 상대적인 위치'다.
  (b) 우리 데이터로 새로 MDA (요인 3개, 그림 3축에 맞춘 선택) 와 PCA.
  학습 3무리로 축을 맞추고(fit), MASSIVE·BFCL·dev_styled 는 같은 평균·표준편차·적재값으로 투영만 한다.
대소문자·끝 문장부호는 Biber 특징이 아니므로 따로 세고 따로 보고한다 (단, spaCy 품사 태깅은 대소문자에 영향을 받는다).

랩탑, 저장소 루트에서:
    python -m src.biber_map            # 결과: data/raw/biber_map/ (git 제외)
"""
import json, logging, os, sys, warnings
import numpy as np, polars as pl, spacy
import pybiber as pb
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
logging.disable(logging.INFO); warnings.filterwarnings("ignore")
OUT = "data/raw/biber_map"; os.makedirs(OUT, exist_ok=True)
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
STYLES = ["orig", "need", "howto", "fragment", "nonnative", "form"]
TRAIN_G = ["ours_pos", "ours_neg", "U_neg"]
GNAME = {"ours_pos": "ours positive (=U positive)", "ours_neg": "ours negative", "U_neg": "U negative",
         "massive": "MASSIVE (사람)", "bfcl": "BFCL (사람)"}
SHORT_V = {"short imperative commands (3-8 words)": "짧은 명령", "polite full sentences": "공손한 문장",
           "casual spoken style, as if talking to a voice assistant": "구어체",
           "longer requests that include some context about why the user wants it": "맥락 있는 긴 요청",
           "questions, e.g. 'Can you ...?' or 'Could you ...?'": "질문형", "terse typing, may be lowercase with little punctuation": "대충 타이핑"}
BIBER_DIMS = ["1 관여적(+) ↔ 정보적(−)", "2 서사(+) ↔ 비서사(−)", "3 명시적 지시(+) ↔ 상황 의존 지시(−)", "4 드러난 설득",
              "5 추상 정보(+) ↔ 비추상(−)", "6 즉석 정보 정교화", "7 (Biber 도 해석 보류)"]
CHUNK_TARGET, CHUNK_MIN, CHUNK_SEEDS = 150, 100, [0, 1, 2, 3, 4]

# ---------------------------------------------------------------- 데이터
rows = []
pv = {r["query"]: r["variant"] for r in L("data/raw/train/queries.jsonl") if r["kind"] == "positive"}
uv = {r["query"]: r["variant"] for r in L("data/raw/u_full/queries.jsonl") if r["kind"] == "negative"}
for r in L("data/train.jsonl"):
    g = "ours_pos" if r["kind"] == "positive" else "ours_neg"
    rows.append(dict(group=g, kind=r["kind"], query=r["query"], variant=pv.get(r["query"], "") if g == "ours_pos" else ""))
for r in L("data/unified/train.jsonl"):
    if r["kind"] == "negative":
        rows.append(dict(group="U_neg", kind="negative", query=r["query"], variant=uv.get(r["query"], ""), fake_api=r.get("fake_api")))
assert sum(r["group"] == "ours_pos" and r["variant"] == "" for r in rows) == 0
assert sum(r["group"] == "U_neg" and r["variant"] == "" for r in rows) == 0
for nm in ("massive", "bfcl"):
    for r in L(f"data/{nm}_test.jsonl"): rows.append(dict(group=nm, kind=r["kind"], query=r["query"], variant=""))
dev = L("data/style/dev_styled.jsonl")
pr = {p["index"]: p for p in L("data/raw/eval/style/ours/probs.jsonl")}
for i, r in enumerate(dev):
    p = pr[i]; assert p["query"] == r["query"]
    refused = bool(p.get("func")) and p["func"]["chosen"] == "<nexa_20>"
    fail = (p["output"].strip() != r["call"].strip()) if r["kind"] == "positive" else (not refused)
    rows.append(dict(group=f"dev_{r['style']}", kind=r["kind"], query=r["query"], variant="", style=r["style"],
                     src_index=r["src_index"], fail=int(fail)))
G = np.array([r["group"] for r in rows]); K = np.array([r["kind"] for r in rows])

# ---------------------------------------------------------------- 구문 분석 (문장마다 따로, 캐시)
uniq = sorted({r["query"] for r in rows}); uid = {q: f"s{i:05d}" for i, q in enumerate(uniq)}
for r in rows: r["doc"] = uid[r["query"]]
cache = f"{OUT}/tokens.parquet"
if os.path.exists(cache) and pl.read_parquet(cache).get_column("doc_id").n_unique() == len(uniq):
    tok = pl.read_parquet(cache)
else:
    nlp = spacy.load("en_core_web_sm")
    corp = pl.DataFrame({"doc_id": [uid[q] for q in uniq], "text": uniq})
    tok = pb.CorpusProcessor().process_corpus(corp, nlp_model=nlp, batch_size=256, show_progress=False)
    tok.write_parquet(cache)
info = tok.group_by("doc_id").agg(pl.len().alias("ntok"), pl.col("sentence_id").max().alias("nsent"),
                                  (pl.col("pos") != "PUNCT").sum().alias("nword"))
NTOK = dict(zip(info["doc_id"], info["ntok"])); NSENT = dict(zip(info["doc_id"], info["nsent"])); NWORD = dict(zip(info["doc_id"], info["nword"]))

def biber_matrix(tokens):
    f = pb.biber(tokens).fill_nan(0.0).fill_null(0.0)
    return f

# 문장 단위 특징
fs = biber_matrix(tok)
FEATS = [c for c in fs.columns if c.startswith("f_")]
fmap = {d: i for i, d in enumerate(fs["doc_id"])}; FS = fs.select(FEATS).to_numpy()
DROPPED = [r for r in rows if r["doc"] not in fmap]   # 영어 단어가 없는 문장 (BFCL 의 아랍어·중국어·한국어 질문) → Biber 가 세지 못함
rows = [r for r in rows if r["doc"] in fmap]
G = np.array([r["group"] for r in rows]); K = np.array([r["kind"] for r in rows])
XS =np.array([FS[fmap[r["doc"]]] for r in rows])                       # rows 순서의 문장 단위 특징

# 덩어리 단위
CHUNK_GROUPS = TRAIN_G + ["massive", "bfcl"] + [f"dev_{s}" for s in STYLES]
def chunk_features(seed):
    rng = np.random.default_rng(seed); maps, meta = [], []
    for g in CHUNK_GROUPS:
        idx = np.where(G == g)[0]; idx = idx[rng.permutation(len(idx))]
        cur, w = [], 0
        def close(cur):
            cid = f"{g}|{len(meta):05d}"; to = so = 0
            for i in cur:
                d = rows[i]["doc"]; maps.append((d, cid, to, so)); to += NTOK[d]; so += NSENT[d]
            meta.append(dict(chunk=cid, group=g, members=list(cur)))
        for i in idx:
            cur.append(i); w += NWORD[rows[i]["doc"]]
            if w >= CHUNK_TARGET: close(cur); cur, w = [], 0
        if w >= CHUNK_MIN: close(cur)
    m = pl.DataFrame(maps, schema=["doc_id", "chunk", "toff", "soff"], orient="row")
    ct = (tok.join(m, on="doc_id").with_columns(
            pl.col("chunk").alias("doc_id"), (pl.col("token_id") + pl.col("toff")).alias("token_id"),
            (pl.col("head_token_id") + pl.col("toff")).alias("head_token_id"),
            (pl.col("sentence_id").cast(pl.Int64) + pl.col("soff")).cast(pl.UInt32).alias("sentence_id"))
          .drop("chunk", "toff", "soff").sort(["doc_id", "token_id"]))
    f = biber_matrix(ct); fm = {d: i for i, d in enumerate(f["doc_id"])}; Fx = f.select(FEATS).to_numpy()
    return np.array([Fx[fm[c["chunk"]]] for c in meta]), meta
chunks = {s: chunk_features(s) for s in CHUNK_SEEDS}
XC, CMETA = chunks[0]; CG = np.array([c["group"] for c in CMETA])

# ---------------------------------------------------------------- 축 맞추기 (학습 3무리로 fit, 나머지는 투영)
loadB = pl.read_csv(os.path.join(os.path.dirname(pb.__file__), "data", "biber_loadings.csv"))   # pybiber 에 들어 있는 Biber 적재값
def zfit(X):
    mu, sd = X.mean(0), X.std(0, ddof=1); sd = np.where(sd < 1e-12, np.inf, sd); return mu, sd   # 분산 0 → z=0 (pybiber 와 같음)
def thresh_scores(Z, feats_used, Lmat, thr=0.35):
    ix = [FEATS.index(f) for f in feats_used]; Zs = Z[:, ix]
    return np.stack([Zs[:, Lmat[:, k] > thr].sum(1) - Zs[:, Lmat[:, k] < -thr].sum(1) for k in range(Lmat.shape[1])], 1)

def fit_axes(X, groups, label):
    fit = np.isin(groups, TRAIN_G)
    fm = pl.DataFrame(X[fit], schema=FEATS).with_columns(pl.Series("doc_cat", groups[fit]))
    an = pb.BiberAnalyzer(fm)
    an.mda_biber(); SB_pb = an.mda_dim_scores.select(pl.selectors.starts_with("factor_")).to_numpy(); R2B = an.mda_summary["R2"].to_list()
    an.mda(n_factors=3); an.pca()
    mu, sd = zfit(X[fit]); Z = (X - mu) / sd
    # (a) Biber 원래 차원
    bf = [f for f in loadB["feature"] if f in FEATS]
    LB = loadB.filter(pl.col("feature").is_in(bf)).select([c for c in loadB.columns if c.startswith("factor_")]).to_numpy()
    SB = thresh_scores(Z, bf, LB)
    assert np.allclose(SB[fit], SB_pb, atol=1e-6), "Biber 투영 재현 실패"
    # (b) 우리 MDA (pybiber 가 상관 낮은 특징을 뺀 뒤의 특징·적재값)
    mf = an.mda_loadings["feature"].to_list(); LM = an.mda_loadings.select(pl.selectors.starts_with("factor_")).to_numpy()
    mu2, sd2 = zfit(X[fit][:, [FEATS.index(f) for f in mf]])
    Z2 = np.zeros_like(Z); Z2[:, [FEATS.index(f) for f in mf]] = (X[:, [FEATS.index(f) for f in mf]] - mu2) / sd2
    SM = thresh_scores(Z2, mf, LM)
    assert np.allclose(SM[fit], an.mda_dim_scores.select(pl.selectors.starts_with("factor_")).to_numpy(), atol=1e-6), "MDA 재현 실패"
    # PCA
    LP = an.pca_loadings.select(["PC_1", "PC_2", "PC_3"]).to_numpy(); SP = Z @ LP
    assert np.allclose(SP[fit], an.pca_coordinates.select(["PC_1", "PC_2", "PC_3"]).to_numpy(), atol=1e-6), "PCA 재현 실패"
    return dict(an=an, R2B=R2B, Z=Z, SB=SB, SM=SM, SP=SP, LM=LM, mf=mf, label=label)
AX_S = fit_axes(XS, G, "문장"); AX_C = fit_axes(XC, CG, "덩어리")

# ---------------------------------------------------------------- 숫자
lines = []
def P(s=""): lines.append(s)
def cv_auc(X, y, seed=0):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
    p = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)
def knn_acc(Z, y):
    return float(cross_val_score(KNeighborsClassifier(10), Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean())
def cdist(A, B): return float(np.linalg.norm(A.mean(0) - B.mean(0)))
def spread(A, n=150, reps=50, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(reps):
        X = A[rng.choice(len(A), min(n, len(A)), replace=False)]; v.append(float(np.linalg.norm(X - X.mean(0), axis=1).mean()))
    return float(np.mean(v))
def dcohen(a, b):
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2); return 0.0 if s < 1e-12 else (b.mean() - a.mean()) / s
fmt_f = lambda f: f[2:]  # "f_01_past_tense" → "01_past_tense"

P("# Biber 특징 67개로 잰 말투 지도 (src/biber_map.py) — 결과를 본 뒤의 분석, 미리 정하지 않은 분석")
P(f"# 문장 수: " + ", ".join(f"{GNAME.get(g, g)} {int((G == g).sum())}" for g in TRAIN_G + ["massive", "bfcl"]))
P(f"# 덩어리 수 (seed 0, 약 {CHUNK_TARGET}단어): " + ", ".join(f"{GNAME.get(g, g)} {int((CG == g).sum())}" for g in TRAIN_G + ["massive", "bfcl"]))
P(f"# 뺀 문장 {len(DROPPED)}개 (영어가 아니라 Biber 특징을 셀 수 없음): " + ", ".join(f"{r['group']} '{r['query'][:20]}…'" for r in DROPPED))
nz = (XS[np.isin(G, TRAIN_G)] != 0)
P(f"# 문장 단위에서 0 이 아닌 특징 수 (학습 3무리, f_43 TTR·f_44 평균 단어 길이 포함): 중앙값 {np.median(nz.sum(1)):.0f}개 / 67개. "
  f"한 번이라도 나온 특징 {int(nz.any(0).sum())}개")

for AX, X, GG, lvl in ((AX_S, XS, G, "문장 단위"), (AX_C, XC, CG, "덩어리 단위")):
    P(); P("=" * 100); P(f"## {lvl}"); P("=" * 100)
    Z = AX["Z"]
    # (a) Biber 차원 평균
    P(); P(f"### (a) Biber 원래 차원 7개에 투영한 무리 평균 (학습 3무리 기준 z 점수의 합. 0 = 학습 3무리 평균)")
    show = TRAIN_G + ["massive", "bfcl"]
    P(f"{'차원':<34}" + "".join(f"{GNAME[g][:16]:>18}" for g in show))
    for k, nm in enumerate(BIBER_DIMS):
        P(f"{nm:<34}" + "".join(f"{AX['SB'][GG == g, k].mean():>18.2f}" for g in show))
    P("  학습 3무리 사이 차이 (일원 분산분석 R²): " + ", ".join(f"차원{i + 1} {r:.3f}" for i, r in enumerate(AX["R2B"])))
    # (b) 우리 MDA
    P(); P("### (b) 우리 데이터로 새로 한 MDA (요인 3개, promax). 요인마다 적재값 큰 특징 (|적재| ≥ 0.35 가 점수에 들어감)")
    for k in range(3):
        o = np.argsort(-np.abs(AX["LM"][:, k]))[:6]
        P(f"  요인{k + 1}: " + ", ".join(f"{fmt_f(AX['mf'][j])} {AX['LM'][j, k]:+.2f}" for j in o))
    P(f"  사용한 특징 {len(AX['mf'])}개 (다른 특징과 상관 |r| ≤ 0.2 인 것은 pybiber 가 뺌)")
    P(f"{'요인':<10}" + "".join(f"{GNAME[g][:16]:>18}" for g in show))
    for k in range(3): P(f"요인{k + 1:<6}" + "".join(f"{AX['SM'][GG == g, k].mean():>18.2f}" for g in show))
    P("  학습 3무리 사이 R²: " + ", ".join(f"요인{i + 1} {r:.3f}" for i, r in enumerate(AX["an"].mda_summary["R2"].to_list())))
    # PCA
    ve = AX["an"].pca_variance_explained["VE (%)"].to_list()[:3]
    P(); P(f"### (b') PCA: 축 3개가 설명하는 분산 {ve[0]:.1f}% + {ve[1]:.1f}% + {ve[2]:.1f}% = {sum(ve):.1f}%")
    LPd = AX["an"].pca_loadings
    for k in range(3):
        v = LPd[f"PC_{k + 1}"].to_numpy(); o = np.argsort(-np.abs(v))[:5]
        P(f"  PC{k + 1}: " + ", ".join(f"{fmt_f(LPd['feature'][int(j)])} {v[j]:+.2f}" for j in o) +
          " | 평균 " + ", ".join(f"{g} {AX['SP'][GG == g, k].mean():+.2f}" for g in show))
    # 중심 거리
    P(); P("### 무리 중심 사이 거리 (유클리드). 67특징 z 공간 / Biber 7차원 / 우리 MDA 3요인")
    for sp, nm in ((Z, "67특징 z"), (AX["SB"], "Biber 7차원"), (AX["SM"], "MDA 3요인")):
        A = {g: sp[GG == g] for g in show}
        P(f"  [{nm}] pos↔ours neg {cdist(A['ours_pos'], A['ours_neg']):.2f} | pos↔U neg {cdist(A['ours_pos'], A['U_neg']):.2f} | "
          f"ours neg↔U neg {cdist(A['ours_neg'], A['U_neg']):.2f} | pos↔MASSIVE {cdist(A['ours_pos'], A['massive']):.2f} | "
          f"pos↔BFCL {cdist(A['ours_pos'], A['bfcl']):.2f}")
    P("  퍼짐 (무리 중심까지 평균 거리, 67특징 z, 같은 개수로 뽑아 50번 평균): " +
      ", ".join(f"{GNAME[g][:14]} {spread(Z[GG == g], n=150 if lvl == '문장 단위' else 15):.2f}" for g in show))

# AUC (문장·덩어리), kNN
P(); P("=" * 100); P("## Biber 특징만으로 positive / negative 를 가르기 (로지스틱 회귀, 5겹 교차검증 AUC. 0.5 = 못 가름, 1 = 완벽)"); P("=" * 100)
P("   비교: 기존 14개 특징 (style_features, 내용성 특징 빼고) ours 0.889 → U 0.683. positive 는 두 쪽이 같은 문장이라 차이는 negative 에서만 온다")
def pair_idx(GG, neg): return np.where(np.isin(GG, ["ours_pos", neg]))[0]
for neg, nm in (("ours_neg", "ours"), ("U_neg", "U")):
    ix = pair_idx(G, neg); y = (G[ix] == neg).astype(int)
    a = cv_auc(XS[ix], y); kn = knn_acc(AX_S["Z"][ix], y)
    ca = []
    for s in CHUNK_SEEDS:
        Xc, meta = chunks[s]; cg = np.array([c["group"] for c in meta]); jx = pair_idx(cg, neg)
        ca.append(cv_auc(Xc[jx], (cg[jx] == neg).astype(int)))
    P(f"  {nm:<5} 문장 단위 AUC {a:.3f} | kNN(10) 정답률 {kn:.3f} | 덩어리 단위 AUC {np.mean(ca):.3f} (seed 5개 범위 {min(ca):.3f}~{max(ca):.3f})")
P("   (덩어리 단위는 무리 평균이 조금만 달라도 1 에 가까워진다. 덩어리 AUC 는 '평균이 다른가', 문장 AUC 는 '문장 하나로 갈리나'를 본다)")

# 차이 큰 특징
for lvl, X, GG in (("문장 단위", XS, G), ("덩어리 단위", XC, CG)):
    P(); P(f"### pos/neg 차이가 큰 Biber 특징 상위 15 ({lvl}). d = (negative − positive) / 합동 표준편차. 정렬: ours 의 |d|")
    if lvl == "문장 단위": P("    출현율 = 그 특징이 0 이 아닌 문장 비율 (pos / ours neg / U neg). 1000토큰당 빈도라 짧은 문장에서는 출현 여부가 거의 전부다")
    A, B, C = X[GG == "ours_pos"], X[GG == "ours_neg"], X[GG == "U_neg"]
    d_o = np.array([dcohen(A[:, j], B[:, j]) for j in range(len(FEATS))]); d_u = np.array([dcohen(A[:, j], C[:, j]) for j in range(len(FEATS))])
    hdr = f"    {'특징':<30}{'d ours':>8}{'d U':>8}"
    hdr += f"{'출현율 pos':>12}{'ours neg':>10}{'U neg':>8}" if lvl == "문장 단위" else f"{'평균 pos':>10}{'ours neg':>10}{'U neg':>10}"
    P(hdr)
    for j in np.argsort(-np.abs(d_o))[:15]:
        tail = (f"{(A[:, j] != 0).mean():>11.1%}{(B[:, j] != 0).mean():>10.1%}{(C[:, j] != 0).mean():>8.1%}" if lvl == "문장 단위"
                else f"{A[:, j].mean():>10.1f}{B[:, j].mean():>10.1f}{C[:, j].mean():>10.1f}")
        P(f"    {fmt_f(FEATS[j]):<30}{d_o[j]:>+8.2f}{d_u[j]:>+8.2f}" + tail)
    P(f"    |d| ≥ 0.2 인 특징 수: ours {int((np.abs(d_o) >= 0.2).sum())}개 → U {int((np.abs(d_u) >= 0.2).sum())}개 | "
      f"|d| 평균 ours {np.abs(d_o).mean():.3f} → U {np.abs(d_u).mean():.3f}")
    if lvl == "문장 단위":
        o = np.argsort(-np.abs(d_u))[:5]
        P("    U 에서 |d| 가 가장 큰 5개: " + ", ".join(f"{fmt_f(FEATS[j])} {d_u[j]:+.2f} (ours {d_o[j]:+.2f})" for j in o))

# 생성 말투(variant)별: 같은 지시로 만든 positive 와 U negative 가 Biber 공간에서 가까운가
P(); P("=" * 100); P("## 생성 말투(variant)별 비교 (문장 단위, 67특징 z 공간). 같은 지시로 만든 U negative 가 같은 지시의 positive 에 가까운가"); P("=" * 100)
Zs = AX_S["Z"]; V = np.array([r["variant"] for r in rows])
on = Zs[G == "ours_neg"].mean(0)
P(f"  {'말투':<14}{'n pos':>6}{'n Uneg':>7}{'pos↔같은 말투 U neg':>20}{'pos↔ours neg 전체':>18}{'pos↔U neg 전체':>16}   Biber 차원1·3 평균 (pos / U neg)")
for v, s in SHORT_V.items():
    a, b = Zs[(G == "ours_pos") & (V == v)], Zs[(G == "U_neg") & (V == v)]
    sb_a, sb_b = AX_S["SB"][(G == "ours_pos") & (V == v)], AX_S["SB"][(G == "U_neg") & (V == v)]
    P(f"  {s:<14}{len(a):>6}{len(b):>7}{cdist(a, b):>20.2f}{np.linalg.norm(a.mean(0) - on):>18.2f}{cdist(a, Zs[G == 'U_neg']):>16.2f}"
      f"   {sb_a[:, 0].mean():+.2f}/{sb_b[:, 0].mean():+.2f}, {sb_a[:, 2].mean():+.2f}/{sb_b[:, 2].mean():+.2f}")

# 대소문자·끝 문장부호 (Biber 와 별도)
P(); P("=" * 100); P("## [Biber 와 별도] 대소문자·끝 문장부호 (Biber 특징에 없음. 위 Biber 결과에 섞지 않았다)"); P("=" * 100)
def case_feats(q):
    s = q.strip(); a = next((c for c in s if c.isalpha()), "")
    return [float(a.islower()), float(s[-1:] in ".?!"), float(s.endswith("?")), float(not any(c.isupper() for c in s))]
CF = np.array([case_feats(r["query"]) for r in rows]); CN = ["소문자로 시작", "끝 문장부호(.?!) 있음", "물음표로 끝남", "대문자 하나도 없음"]
P(f"  {'무리':<28}" + "".join(f"{c:>16}" for c in CN))
for g in TRAIN_G + ["massive", "bfcl"] + [f"dev_{s}" for s in STYLES]:
    m = G == g; P(f"  {GNAME.get(g, g):<28}" + "".join(f"{CF[m, j].mean():>16.1%}" for j in range(4)))
for neg, nm in (("ours_neg", "ours"), ("U_neg", "U")):
    ix = pair_idx(G, neg); y = (G[ix] == neg).astype(int)
    P(f"  {nm:<5} pos/neg AUC: 대소문자·부호 4개만 {cv_auc(CF[ix], y):.3f} | Biber 67 + 4개 {cv_auc(np.column_stack([XS[ix], CF[ix]]), y):.3f} "
      f"(Biber 67 만은 위 표)")
P("  주의 (추정): spaCy 품사 태깅은 대소문자에 영향을 받는다 (예: 소문자 'set alarm 7am' 의 set 을 과거형 VBD 로 태깅).")
P("  그래서 Biber 특징도 대소문자 차이를 일부 간접적으로 담을 수 있다. 얼마나 담는지는 따로 재지 않았다.")

# 말투 6개 (dev_styled) vs ours 결과
P(); P("=" * 100); P("## (선택) dev_styled 말투 6개를 Biber 공간에 놓기: orig 와 먼 말투일수록 ours 가 더 틀리나"); P("=" * 100)
P("  같은 원문 390개를 말투만 바꾼 것. 실패: positive = 정답 호출과 다름(엄격), negative = 거절 못 함. 거리는 학습 3무리 기준 z 공간")
st = np.array([r.get("style", "") for r in rows]); fail = np.array([r.get("fail", -1) for r in rows])
o = {k: Zs[(st == "orig") & (K == k)] for k in ("positive", "negative")}
P(f"  {'말투':<11}{'중심거리 67z':>12}{'Biber 7차원':>12}{'덩어리 67z':>12}{'pos 실패':>10}{'neg 실패':>10}")
DS, DB, DC, FP, FN = [], [], [], [], []
co = AX_C["Z"][CG == "dev_orig"].mean(0)
for s in STYLES:
    m = st == s
    d1 = np.linalg.norm(Zs[m].mean(0) - Zs[st == "orig"].mean(0)); d2 = np.linalg.norm(AX_S["SB"][m].mean(0) - AX_S["SB"][st == "orig"].mean(0))
    d3 = np.linalg.norm(AX_C["Z"][CG == f"dev_{s}"].mean(0) - co)
    fp, fn = fail[m & (K == "positive")].mean(), fail[m & (K == "negative")].mean()
    DS.append(d1); DB.append(d2); DC.append(d3); FP.append(fp); FN.append(fn)
    P(f"  {s:<11}{d1:>12.2f}{d2:>12.2f}{d3:>12.2f}{fp:>10.1%}{fn:>10.1%}")
for nm, d in (("67z 중심거리", DS), ("Biber 7차원", DB), ("덩어리 67z", DC)):
    P(f"  Spearman ρ ({nm} vs 실패율, 점 6개): positive {spearmanr(d, FP)[0]:+.2f} (p={spearmanr(d, FP)[1]:.2f}), "
      f"negative {spearmanr(d, FN)[0]:+.2f} (p={spearmanr(d, FN)[1]:.2f})")
P("  점이 6개뿐이라 약한 근거다 (p 값은 참고만). 말투마다 문장 내용 변화량도 달라서 거리만의 효과로 볼 수 없다.")
# 문장 짝 단위: 같은 원문의 orig 문장과 Biber 공간 거리 → 실패를 가르나
key = {(r["src_index"], r["kind"]): i for i, r in enumerate(rows) if r.get("style") == "orig"}
for k in ("positive", "negative"):
    ix = [i for i, r in enumerate(rows) if r.get("style") not in (None, "orig") and r["kind"] == k]
    d = np.array([np.linalg.norm(Zs[i] - Zs[key[(rows[i]["src_index"], k)]]) for i in ix]); y = fail[ix]
    P(f"  문장 짝 단위 ({k}, orig 제외 {len(ix)}개): 'orig 문장과의 거리'로 실패를 가르는 AUC {roc_auc_score(y, d):.3f} "
      f"(실패 {int(y.sum())}개). 말투 이름 효과가 섞여 있다")

txt = "\n".join(lines); print(txt); open(f"{OUT}/biber_report.txt", "w", encoding="utf-8").write(txt + "\n")

# ---------------------------------------------------------------- 표 저장
import csv
with open(f"{OUT}/sentence_features.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["group", "kind", "variant", "style", "fail", "query"] + CN + [f"biber_dim{k + 1}" for k in range(7)] + FEATS)
    for i, r in enumerate(rows):
        w.writerow([r["group"], r["kind"], SHORT_V.get(r["variant"], ""), r.get("style", ""), r.get("fail", ""), r["query"]]
                   + [int(v) for v in CF[i]] + [round(v, 3) for v in AX_S["SB"][i]] + [round(v, 2) for v in XS[i]])
with open(f"{OUT}/chunk_features.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["chunk", "group", "n_sentences"] + [f"biber_dim{k + 1}" for k in range(7)] + FEATS)
    for i, c in enumerate(CMETA):
        w.writerow([c["chunk"], c["group"], len(c["members"])] + [round(v, 3) for v in AX_C["SB"][i]] + [round(v, 2) for v in XC[i]])

# ---------------------------------------------------------------- 3D 지도 (plotly). 색 3개: 파랑·빨강·청록 (all-pairs 색약 검사 통과)
import plotly.graph_objects as go
BLUE, RED, AQUA, GRAY = "#257de0", "#ec4647", "#00b894", "#c9c9c9"
def cut(q, n=90): return q if len(q) <= n else q[:n - 1] + "…"

def make_map(S, GG, hover, title, axis_names, path, jitter):
    rng = np.random.default_rng(0)
    Xp = S[:, :3] + (rng.normal(0, jitter, size=(len(S), 3)) * S[:, :3].std(0) if jitter else 0)
    tr = []
    def add(idx, name, color, size, op, vis, symbol="circle"):
        tr.append(go.Scatter3d(x=Xp[idx, 0], y=Xp[idx, 1], z=Xp[idx, 2], mode="markers", name=name, visible=vis,
                               marker=dict(size=size, color=color, opacity=op, symbol=symbol, line=dict(width=0)),
                               text=[hover[i] for i in idx], hovertemplate="%{text}<extra></extra>"))
    def cen(idx, name, color, vis):
        c = S[idx, :3].mean(0)
        tr.append(go.Scatter3d(x=[c[0]], y=[c[1]], z=[c[2]], mode="markers", name=f"중심: {name}", visible=vis,
                               marker=dict(size=9, color=color, symbol="x", line=dict(width=2, color="#191919")),
                               hovertemplate=f"{name} 중심<br>(%{{x:.2f}}, %{{y:.2f}}, %{{z:.2f}})<extra></extra>"))
    ip, io, iu = (np.where(GG == g)[0] for g in TRAIN_G)
    im, ib = np.where(GG == "massive")[0], np.where(GG == "bfcl")[0]
    it = np.concatenate([ip, io, iu])
    # 보기 0: 학습 3무리 (트레이스 0..5)
    for idx, g, c in ((ip, "ours_pos", BLUE), (io, "ours_neg", RED), (iu, "U_neg", AQUA)): add(idx, GNAME[g], c, 2.5, 0.45, True)
    for idx, g, c in ((ip, "ours_pos", BLUE), (io, "ours_neg", RED), (iu, "U_neg", AQUA)): cen(idx, GNAME[g], c, True)
    # 보기 1: 학습 vs 사람 (트레이스 6..10)
    add(it, "학습 3무리 (Gemini 생성)", GRAY, 2, 0.3, False); add(im, GNAME["massive"], RED, 3.5, 0.85, False); add(ib, GNAME["bfcl"], AQUA, 3.5, 0.85, False)
    cen(im, GNAME["massive"], RED, False); cen(ib, GNAME["bfcl"], AQUA, False)
    n = len(tr); v0 = [i < 6 for i in range(n)]; v1 = [i >= 6 for i in range(n)]
    fig = go.Figure(tr)
    ax = dict(showbackground=False, gridcolor="#e5e5e5", zerolinecolor="#d0d0d0")
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#191919"), x=0.01, y=0.985, yanchor="top"),
        updatemenus=[dict(type="buttons", direction="right", x=0, y=1.06, xanchor="left", yanchor="top", bgcolor="#f4f4f4",
                          buttons=[dict(label="학습 3무리", method="update", args=[{"visible": v0}]),
                                   dict(label="학습 vs 사람 질문", method="update", args=[{"visible": v1}])])],
        scene=dict(**{f"{a}axis": dict(title=axis_names[k], **ax, **(dict(range=list(np.percentile(Xp[:, k], [0.5, 99.5]))) if jitter else {}))
                      for k, a in enumerate("xyz")}),
        legend=dict(itemsizing="constant", x=0.01, y=0.92), paper_bgcolor="#ffffff", font=dict(color="#191919"),
        margin=dict(l=0, r=0, t=110, b=0), height=780,
        annotations=[dict(text=("× = 무리 중심 · 드래그로 돌리기 · 범례 클릭으로 켜고 끄기" +
                                ("<br>점이 겹쳐서 축마다 표준편차의 5% 만큼 흔들어 찍음 (중심은 흔들기 전 값) · 축 범위는 0.5~99.5 백분위 (드문 특징 하나로 튀는 문장은 잘려 보임)" if jitter else "")),
                          showarrow=False, x=0, y=0.99, xref="paper", yref="paper", xanchor="left", align="left", font=dict(size=12, color="#666666"))])
    fig.write_html(path, include_plotlyjs=True)

hov_s = [f"{GNAME.get(r['group'], r['group'])} · {r['kind']}" + (f" · {SHORT_V.get(r['variant'], '')}" if r["variant"] else "") +
         f"<br>{cut(r['query'])}" for r in rows]
hov_c = [f"{GNAME.get(c['group'], c['group'])} · 문장 {len(c['members'])}개<br>" + "<br>".join(cut(rows[i]["query"], 70) for i in c["members"][:4]) + "<br>…"
         for c in CMETA]
B3 = [BIBER_DIMS[0], BIBER_DIMS[1], BIBER_DIMS[2]]
for AX, GG, hov, lv, jit in ((AX_S, G, hov_s, "sent", 0.05), (AX_C, CG, hov_c, "chunk", 0)):
    lvk = "문장 단위" if lv == "sent" else f"덩어리 단위 (약 {CHUNK_TARGET}단어)"
    make_map(AX["SB"], GG, hov, f"Biber 원래 차원 1·2·3 ({lvk})", ["차원1 관여↔정보", "차원2 서사↔비서사", "차원3 명시↔상황의존"],
             f"{OUT}/biber_map_{lv}_biberdims.html", jit)
    make_map(AX["SM"], GG, hov, f"우리 데이터 MDA 요인 1·2·3 ({lvk})", ["요인1", "요인2", "요인3"], f"{OUT}/biber_map_{lv}_mda.html", jit)
    ve = AX["an"].pca_variance_explained["VE (%)"].to_list()[:3]
    make_map(AX["SP"], GG, hov, f"PCA 1·2·3 ({lvk}, 분산 {sum(ve):.0f}% 설명)", ["PC1", "PC2", "PC3"], f"{OUT}/biber_map_{lv}_pca.html", jit)
print(f"\n저장: {OUT}/biber_report.txt, sentence_features.csv, chunk_features.csv, biber_map_{{sent,chunk}}_{{biberdims,mda,pca}}.html")
