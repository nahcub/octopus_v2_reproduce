"""(논문에 없는 추가) 학습 데이터(Gemini 생성, 말투 6개)와 사람이 쓴 질문(MASSIVE, BFCL)을 같은 임베딩 공간에 찍어 본다.
질문: 생성 데이터는 한곳에 모이고 사람 질문은 그 바깥으로 퍼져 있나? 말투 6개는 서로 얼마나 떨어져 있나?

임베딩 모델 BAAI/bge-small-en-v1.5 (HF 캐시, src/neg_similarity.py 와 같은 모델·같은 [CLS] 방식).
그림은 PCA·UMAP 3차원 (plotly, 돌려 볼 수 있는 html). 숫자는 원래 384차원에서 잰다 (3차원 그림은 정보 일부만 보여 준다).

랩탑, 저장소 루트에서:
    python -m src.style_map            # 결과: data/raw/style_map/
"""
import json, os, sys
os.environ["USE_TF"] = "0"
import numpy as np, torch
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
OUT = "data/raw/style_map"; os.makedirs(OUT, exist_ok=True)
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
STYLES = ["orig", "need", "howto", "fragment", "nonnative", "form"]

# ---- 데이터: 그림에 찍는 것 (학습 4000 + MASSIVE 463 + BFCL 231) + 숫자만 내는 것 (우리 test 800, 공식 210)
rows = []
for r in L("data/style/train_S_all.jsonl"): rows.append({**r, "group": "train"})
for r in L("data/massive_test.jsonl"): rows.append({**r, "group": "massive"})
for r in L("data/bfcl_test.jsonl"): rows.append({**r, "group": "bfcl"})
extra = [{**r, "group": "test"} for r in L("data/test.jsonl")] + \
        [{**r, "group": "official"} for r in L("data/raw/official/official_test.jsonl")]
allrows = rows + extra
G = np.array([r["group"] for r in allrows]); S = np.array([r.get("style") or "" for r in allrows])
K = np.array([r["kind"] for r in allrows]); F = np.array([r.get("function") or "" for r in allrows])

# ---- 임베딩 (캐시)
cache = f"{OUT}/emb_bge_small.npy"
if os.path.exists(cache) and np.load(cache).shape[0] == len(allrows):
    E = np.load(cache)
else:
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5"); mdl = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").eval()
    out, qs = [], [r["query"] for r in allrows]
    with torch.no_grad():
        for k in range(0, len(qs), 64):
            b = tok(qs[k:k + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
            out.append(torch.nn.functional.normalize(mdl(**b).last_hidden_state[:, 0], dim=-1))
    E = torch.cat(out).numpy(); np.save(cache, E)

# ---- 숫자 1: 퍼짐 = 무리 중심에서의 평균 코사인 거리. 무리 크기가 다르니 같은 개수(n)로 뽑아 50번 평균
rng = np.random.default_rng(0)
def spread(idx, n=150, reps=50):
    idx = np.asarray(idx)
    if len(idx) < n: return float("nan"), len(idx)
    v = []
    for _ in range(reps):
        X = E[rng.choice(idx, n, replace=False)]; c = X.mean(0); c /= np.linalg.norm(c)
        v.append(float((1 - X @ c).mean()))
    return float(np.mean(v)), len(idx)

# 주제 차이를 빼고 보기: positive 만, 같은 함수끼리의 퍼짐 (함수별 중심 거리의 평균, 함수당 5개 이상만)
def within_func(mask):
    ds, ns = [], []
    for f in np.unique(F[mask]):
        idx = np.where(mask & (F == f))[0]
        if len(idx) < 5: continue
        X = E[idx]; c = X.mean(0); c /= np.linalg.norm(c); ds.append(float((1 - X @ c).mean())); ns.append(len(idx))
    return float(np.average(ds, weights=ns)), len(ds)

groups = [(f"학습 · {s}", (G == "train") & (S == s)) for s in STYLES] + [
    ("학습 · 전체", G == "train"), ("우리 test (생성)", G == "test"), ("공식 210", G == "official"),
    ("MASSIVE (사람)", G == "massive"), ("BFCL (사람)", G == "bfcl")]
lines = ["# 퍼짐 (원래 384차원, 코사인 거리. 클수록 넓게 퍼짐)", "",
         f"{'무리':<20}{'전체 n':>7}{'전체 퍼짐':>10}{'pos 퍼짐':>10}{'neg 퍼짐':>10}{'같은 함수끼리 퍼짐(pos)':>24}"]
for name, m in groups:
    a, n = spread(np.where(m)[0]); p, _ = spread(np.where(m & (K == "positive"))[0], n=100)
    q, _ = spread(np.where(m & (K == "negative"))[0], n=100); w, nf = within_func(m & (K == "positive"))
    lines.append(f"{name:<20}{n:>7}{a:>10.3f}{p:>10.3f}{q:>10.3f}{w:>16.3f} ({nf}개 함수)")

# 같은 함수만 놓고 비교: MASSIVE·BFCL 이 다루는 함수로 학습 데이터를 좁혀서 같은 함수끼리 퍼짐
lines += ["", "# 같은 함수로 맞춰서 비교 (positive, 같은 함수끼리 퍼짐)", ""]
for nm, g in (("MASSIVE", "massive"), ("BFCL", "bfcl")):
    fs = set(F[(G == g) & (K == "positive")]); fm = np.isin(F, list(fs))
    h, nh = within_func((G == g) & (K == "positive")); t, _ = within_func((G == "train") & (K == "positive") & fm)
    per = "  ".join(f"{s} {within_func((G == 'train') & (S == s) & (K == 'positive') & fm)[0]:.3f}" for s in STYLES)
    lines.append(f"{nm:<8} 함수 {nh}개: 사람 {h:.3f} / 학습 전체 {t:.3f}  (말투별: {per})")

# ---- 숫자 2: 학습 데이터와의 거리 = 각 문장의 가장 가까운 학습 문장 유사도 (낮을수록 학습 데이터 바깥)
tr = np.where(G == "train")[0]
lines += ["", "# 가장 가까운 학습 문장과의 코사인 유사도 (중앙값 / 하위 10%). 낮을수록 학습 데이터에서 멀다", "",
          f"{'무리':<20}{'kind':<10}{'중앙값':>8}{'하위10%':>9}"]
for name, m in groups[7:]:
    for k in ("positive", "negative"):
        idx = np.where(m & (K == k))[0]
        s = (E[idx] @ E[tr].T).max(1)
        lines.append(f"{name:<20}{k:<10}{np.median(s):>8.3f}{np.percentile(s, 10):>9.3f}")

# ---- 숫자 3: 말투끼리 거리 (말투 중심 사이 코사인 거리)
C = {}
for s in STYLES:
    X = E[(G == "train") & (S == s)]; c = X.mean(0); C[s] = c / np.linalg.norm(c)
for nm, g in (("MASSIVE", "massive"), ("BFCL", "bfcl")):
    c = E[G == g].mean(0); C[nm] = c / np.linalg.norm(c)
keys = STYLES + ["MASSIVE", "BFCL"]
lines += ["", "# 무리 중심 사이 코사인 거리 (클수록 다른 곳에 모여 있음)", "", " " * 10 + "".join(f"{k:>10}" for k in keys)]
for a in keys: lines.append(f"{a:<10}" + "".join(f"{1 - C[a] @ C[b]:>10.3f}" for b in keys))

# ---- 3차원 좌표 (그림에 찍는 것만: 학습 + MASSIVE + BFCL)
P = np.arange(len(rows))
pca = PCA(n_components=3, random_state=0).fit(E[P]); Xp = pca.transform(E[P])
ev = pca.explained_variance_ratio_
lines += ["", f"# PCA 3축이 설명하는 분산: {ev[0]:.1%} + {ev[1]:.1%} + {ev[2]:.1%} = {ev.sum():.1%} (나머지는 그림에 안 보인다)"]
import umap
Xu = umap.UMAP(n_components=3, metric="cosine", n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(E[P])
txt = "\n".join(lines); print(txt); open(f"{OUT}/style_map_numbers.txt", "w", encoding="utf-8").write(txt + "\n")

# ---- 그림 (plotly 3D). 색 3개까지만: 학습=파랑, MASSIVE=빨강, BFCL=청록. 말투 보기는 고른 말투만 파랑, 나머지 학습은 회색
import plotly.graph_objects as go
BLUE, RED, AQUA, GRAY = "#257de0", "#ec4647", "#00b894", "#c9c9c9"
LBL = {"train": "학습 데이터 (Gemini 생성)", "massive": "MASSIVE (사람)", "bfcl": "BFCL (사람)"}
sym = lambda idx: ["circle" if K[i] == "positive" else "diamond" for i in idx]
def hov(i):
    q = allrows[i]["query"]; q = q if len(q) <= 90 else q[:87] + "…"
    st = f" · {S[i]}" if S[i] else ""
    return f"{LBL[G[i]]}{st}<br>{K[i]} · {F[i] or '-'}<br>{q}"

def figure(X, title, axis):
    tr_ = []
    def add(idx, name, color, size, op, visible=True):
        tr_.append(go.Scatter3d(x=X[idx, 0], y=X[idx, 1], z=X[idx, 2], mode="markers", name=name, visible=visible,
                                marker=dict(size=size, color=color, opacity=op, symbol=sym(idx), line=dict(width=0)),
                                text=[hov(i) for i in idx], hovertemplate="%{text}<extra></extra>"))
    ti = np.where(G[P] == "train")[0]; mi = np.where(G[P] == "massive")[0]; bi = np.where(G[P] == "bfcl")[0]
    # 보기 0: 무리 3개
    add(ti, LBL["train"], BLUE, 2.5, 0.35); add(mi, LBL["massive"], RED, 4, 0.9); add(bi, LBL["bfcl"], AQUA, 4, 0.9)
    # 보기 1..6: 말투 하나씩
    for s in STYLES:
        si = np.where((G[P] == "train") & (S[P] == s))[0]; oi = np.where((G[P] == "train") & (S[P] != s))[0]
        add(oi, "학습 · 다른 말투", GRAY, 2, 0.25, False); add(si, f"학습 · {s}", BLUE, 3, 0.8, False)
        add(np.concatenate([mi, bi]), "사람 (MASSIVE+BFCL)", RED, 4, 0.9, False)
    nT = len(tr_)
    def vis(view):
        v = [False] * nT
        if view == 0: v[0] = v[1] = v[2] = True
        else: b = 3 + (view - 1) * 3; v[b] = v[b + 1] = v[b + 2] = True
        return v
    btn = [dict(label="생성 vs 사람", method="update", args=[{"visible": vis(0)}])] + \
          [dict(label=f"말투: {s}", method="update", args=[{"visible": vis(k + 1)}]) for k, s in enumerate(STYLES)]
    fig = go.Figure(tr_)
    ax = dict(showbackground=False, gridcolor="#e5e5e5", zerolinecolor="#d0d0d0", showticklabels=False)
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#191919"), x=0.01, y=0.985, yanchor="top"),
        updatemenus=[dict(type="buttons", direction="right", buttons=btn, x=0, y=1.06, xanchor="left", yanchor="top", showactive=True,
                          bgcolor="#f4f4f4", font=dict(size=12))],
        scene=dict(xaxis=dict(title=f"{axis}1", **ax), yaxis=dict(title=f"{axis}2", **ax), zaxis=dict(title=f"{axis}3", **ax)),
        legend=dict(itemsizing="constant", x=0.01, y=0.92), paper_bgcolor="#ffffff", font=dict(color="#191919"),
        margin=dict(l=0, r=0, t=110, b=0), height=780,
        annotations=[dict(text="● positive  ◆ negative · 드래그로 돌리기 · 범례 클릭으로 켜고 끄기", showarrow=False,
                          x=0, y=0.99, xref="paper", yref="paper", xanchor="left", font=dict(size=12, color="#666666"))])
    return fig

figure(Xp, f"PCA 3차원 (bge-small 임베딩, 분산 {ev.sum():.0%} 설명)", "PC").write_html(f"{OUT}/style_map_pca.html", include_plotlyjs=True)
figure(Xu, "UMAP 3차원 (bge-small 임베딩, 코사인)", "UMAP").write_html(f"{OUT}/style_map_umap.html", include_plotlyjs=True)
np.save(f"{OUT}/coords_pca.npy", Xp); np.save(f"{OUT}/coords_umap.npy", Xu)
print(f"\n저장: {OUT}/style_map_pca.html, style_map_umap.html, style_map_numbers.txt")
