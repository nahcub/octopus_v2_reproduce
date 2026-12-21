"""(논문에 없는 추가, 결과를 본 뒤의 분석 = 미리 정하지 않은 분석)
말투 6개를 Biber 특징 67개 공간에 놓고 3D 지도와 말투끼리 6×6 유사도 맵으로 본다. 말투 묶음은 두 가지다.
  - 실험 S 말투 (dev_styled): orig, need, howto, fragment, nonnative, form. 같은 원문 390개를 말투만 바꾼 것 → 내용이 같아 말투만 비교된다
  - 생성 말투 지시 (src/datagen/prompts.py STYLES): ours positive 와 U negative 를 만들 때 Gemini 에 준 지시 6개. 문장 내용은 서로 다르다
유사도 두 가지 (둘 다 문장 단위):
  - 구별 AUC: 두 말투 문장을 Biber 특징만으로 가르는 로지스틱 회귀의 5겹 교차검증 AUC. 0.5 = 구별 안 됨 = 비슷함, 1 = 완벽히 구별.
    실험 S 는 같은 원문이 학습·검증에 갈리지 않게 원문 단위로 나눈다 (GroupKFold)
  - 중심 거리: 두 말투 문장 평균 사이 유클리드 거리. 작을수록 비슷함. 그 말투 묶음 안에서 다시 표준화하고 1% 미만 문장에만 나오는
    드문 특징은 뺀다 (PCA 도 같은 공간). Biber 원래 차원 점수는 biber_map.py 의 것 (학습 3무리 기준) 을 그대로 쓴다
3D 축: 그 말투 묶음 안에서 새로 맞춘 PCA 3축, 그리고 Biber 원래 차원 1·2·3.

src/biber_map.py 를 먼저 돌려 data/raw/biber_map/sentence_features.csv 가 있어야 한다. 랩탑, 저장소 루트에서:
    python -m src.biber_styles          # 결과: data/raw/biber_map/styles_{S,gen}.html, styles_report.txt
"""
import sys
import numpy as np, polars as pl
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
OUT = "data/raw/biber_map"
D = pl.read_csv(f"{OUT}/sentence_features.csv", infer_schema_length=20000)
FEATS = [c for c in D.columns if c.startswith("f_")]
X = D.select(FEATS).to_numpy().astype(float)
grp = D["group"].to_numpy()
fit = np.isin(grp, ["ours_pos", "ours_neg", "U_neg"])
mu, sd = X[fit].mean(0), X[fit].std(0, ddof=1); sd = np.where(sd < 1e-12, np.inf, sd)
Z = (X - mu) / sd                                            # biber_map.py 와 같은 표준화
BD = D.select([f"biber_dim{k}" for k in (1, 2, 3)]).to_numpy()

S_STYLES = ["orig", "need", "howto", "fragment", "nonnative", "form"]
S_DESC = {"orig": "원래 문장", "need": "필요 서술 (I need …)", "howto": "방법 질문 (How do I …?)", "fragment": "조각 (명사구)",
          "nonnative": "비원어민 영어", "form": "양식 (key: value)"}
G_STYLES = ["짧은 명령", "공손한 문장", "구어체", "맥락 있는 긴 요청", "질문형", "대충 타이핑"]
BLUE, RED, AQUA, GRAY, INK, INK2 = "#257de0", "#ec4647", "#00b894", "#c9c9c9", "#191919", "#666666"
# 전체 보기의 말투 6색 (사용자 요청). 일반 시각 기준 모든 쌍 구별 (dataviz 검사 ΔE ≥ 18.4), 색약 기준은 통과 못 함 → 중심에 이름도 붙인다
SIX = ["#257de0", "#ec4647", "#00b894", "#f2a600", "#a64ce2", "#7a5230"]
SEQ = [[0, "#ffffff"], [0.15, "#cce3fd"], [0.4, "#84b9f3"], [0.65, "#338ced"], [0.85, "#1b64be"], [1, "#0e3d7e"]]  # 파랑 한 색 (dataviz 기본 ramp)

def pair_auc(idx_a, idx_b, groups=None):
    ix = np.concatenate([idx_a, idx_b]); y = np.r_[np.zeros(len(idx_a)), np.ones(len(idx_b))]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))
    cv = GroupKFold(5) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(m, X[ix], y, cv=cv, groups=None if groups is None else groups[ix], method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

def set_z(idx, min_rate=0.01):
    """그 말투 묶음 안에서 다시 표준화. 묶음 문장의 1% 미만에만 나오는 드문 특징은 뺀다
    (학습 데이터 기준으로 표준화하면 학습에서 드문 특징이 한 번 나온 문장이 크게 튀어 PCA 축 하나를 통째로 차지했다)"""
    Xs = X[idx]; keep = (Xs != 0).mean(0) >= min_rate
    Zs = np.zeros((len(X), int(keep.sum()))); Zs[idx] = StandardScaler().fit_transform(Xs[:, keep])
    return Zs, [f for f, k in zip(FEATS, keep) if k]

def matrices(sets, groups=None, Zs=None):
    n = len(sets); A = np.full((n, n), np.nan); C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = np.linalg.norm(Zs[sets[i]].mean(0) - Zs[sets[j]].mean(0))
            if j > i: A[i, j] = A[j, i] = pair_auc(sets[i], sets[j], groups)
    return A, C

lines = []
def P(s=""): lines.append(s)
def table(title, names, M, fmt):
    P(title); P(" " * 14 + "".join(f"{n[:10]:>12}" for n in names))
    for i, a in enumerate(names): P(f"{a[:12]:<14}" + "".join(f"{'—':>12}" if np.isnan(M[i, j]) else f"{M[i, j]:>12{fmt}}" for j in range(len(names))))
    P()

# ---------------------------------------------------------------- 3D 지도 + 유사도 맵 한 페이지
def scene_fig(S3, axis_names, title, members, names, colors_for_view, hover, jitter=0.05):
    """members: 말투별 인덱스 배열. colors_for_view(k): 보기 k(0=전체, 1..6=말투 하나)의 [(idx, 이름, 색, 크기, 투명도)]"""
    rng = np.random.default_rng(0)
    Xp = S3 + rng.normal(0, jitter, size=S3.shape) * S3.std(0)
    allidx = np.concatenate(members)
    rngs = [list(np.percentile(Xp[allidx, k], [0.5, 99.5])) for k in range(3)]
    traces, owner = [], []
    for v in range(len(names) + 1):
        for idx, nm, col, size, op in colors_for_view(v):
            traces.append(go.Scatter3d(x=Xp[idx, 0], y=Xp[idx, 1], z=Xp[idx, 2], mode="markers", name=nm, visible=(v == 0),
                                       marker=dict(size=size, color=col, opacity=op, line=dict(width=0)),
                                       text=[hover[i] for i in idx], hovertemplate="%{text}<extra></extra>"))
            owner.append(v)
        # 말투 중심: 이름을 직접 붙여 색 없이도 구별되게 (6색은 색약 검사를 통과하지 못함)
        cs = np.array([S3[m].mean(0) for m in members])
        hi = [k for k in range(len(names)) if v == 0 or k == v - 1]
        traces.append(go.Scatter3d(x=cs[hi, 0], y=cs[hi, 1], z=cs[hi, 2], mode="markers+text", name="말투 중심", visible=(v == 0),
                                   text=[names[k] for k in hi], textposition="top center", textfont=dict(size=13, color=INK),
                                   marker=dict(size=7, color=INK, symbol="diamond", line=dict(width=1, color="#ffffff")),
                                   hovertemplate="%{text} 중심<extra></extra>", showlegend=(v == 0)))
        owner.append(v)
    btn = [dict(label="전체 (6색)" if v == 0 else names[v - 1], method="update",
                args=[{"visible": [o == v for o in owner]}]) for v in range(len(names) + 1)]
    ax = dict(showbackground=False, gridcolor="#e5e5e5", zerolinecolor="#d0d0d0")
    fig = go.Figure(traces)
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK), x=0.01),
                      updatemenus=[dict(type="buttons", direction="right", buttons=btn, x=0, y=1.08, xanchor="left", yanchor="top",
                                        bgcolor="#f4f4f4", font=dict(size=12))],
                      scene=dict(**{f"{a}axis": dict(title=axis_names[k], range=rngs[k], **ax) for k, a in enumerate("xyz")}),
                      legend=dict(itemsizing="constant", x=0.01, y=0.9), paper_bgcolor="#ffffff", font=dict(color=INK),
                      margin=dict(l=0, r=0, t=95, b=0), height=700)
    return fig

def heat(M, names, title, cbar, reverse_dark_is_low):
    n = len(names); Mv = M.copy()
    txt = [["—" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}" for j in range(n)] for i in range(n)]
    lo, hi = np.nanmin(M[~np.eye(n, dtype=bool)]), np.nanmax(M)
    # 진할수록 비슷함: 값이 낮을수록 비슷한 지표라 색을 뒤집는다
    t = (Mv - lo) / (hi - lo + 1e-12); t = 1 - t if reverse_dark_is_low else t
    tc = [["#ffffff" if (not np.isnan(t[i, j]) and t[i, j] > 0.55) else INK for j in range(n)] for i in range(n)]
    fig = go.Figure(go.Heatmap(z=np.where(np.eye(n, dtype=bool), np.nan, t), x=names, y=names, colorscale=SEQ, zmin=0, zmax=1, xgap=2, ygap=2,
                               customdata=M, hovertemplate="%{y} ↔ %{x}: %{customdata:.3f}<extra></extra>",
                               colorbar=dict(title=dict(text=cbar, side="right"), tickvals=[0, 1],
                                             ticktext=[f"{hi:.2f}" if reverse_dark_is_low else f"{lo:.2f}", f"{lo:.2f}" if reverse_dark_is_low else f"{hi:.2f}"])))
    for i in range(n):
        for j in range(n):
            fig.add_annotation(x=names[j], y=names[i], text=txt[i][j], showarrow=False, font=dict(size=13, color=tc[i][j] if i != j else INK2))
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK), x=0.01), paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                      font=dict(color=INK), height=520, margin=dict(l=10, r=10, t=60, b=10),
                      yaxis=dict(autorange="reversed", tickfont=dict(size=12)), xaxis=dict(side="bottom", tickfont=dict(size=12)))
    return fig

def page(path, head, notes, figs):
    parts = [f.to_html(full_html=False, include_plotlyjs=(k == 0)) for k, f in enumerate(figs)]
    css = ("body{font-family:'Malgun Gothic',system-ui,sans-serif;color:#191919;background:#fff;max-width:1180px;margin:24px auto;padding:0 16px}"
           "h1{font-size:22px;margin:0 0 8px} p,li{font-size:14px;line-height:1.6;color:#333} .row{display:flex;gap:12px;flex-wrap:wrap}"
           ".row>div{flex:1 1 520px} .box{border-top:1px solid #e5e5e5;margin-top:18px;padding-top:6px}")
    body = f"<h1>{head}</h1><ul>" + "".join(f"<li>{x}</li>" for x in notes) + "</ul>"
    body += f'<div class="box">{parts[0]}</div><div class="box">{parts[1]}</div><div class="box row"><div>{parts[2]}</div><div>{parts[3]}</div></div>'
    open(path, "w", encoding="utf-8").write(f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>{head}</title><style>{css}</style></head><body>{body}</body></html>")

cut = lambda q, n=90: q if len(q) <= n else q[:n - 1] + "…"
queries = D["query"].to_list(); kinds = D["kind"].to_list()

# ================================================================ 1. 실험 S 말투 (dev_styled)
sty = D["style"].fill_null("").to_numpy(); fail = D["fail"].to_numpy()
SM = [np.where(sty == s)[0] for s in S_STYLES]
src = np.zeros(len(D), dtype=int)  # 원문 번호: dev 는 style 순서가 아니라 원문 짝으로 묶어야 한다 → 질의 순서대로 orig 와 짝짓기
dev = [r for r in __import__("json").loads("[" + ",".join(open("data/style/dev_styled.jsonl", encoding="utf-8").read().split("\n")[:-1]) + "]")]
key = {(r["style"], r["query"]): r["src_index"] * 2 + (r["kind"] == "negative") for r in dev}
for i in np.concatenate(SM): src[i] = key[(sty[i], queries[i])]
ZS, FS_ = set_z(np.concatenate(SM)); A_S, C_S = matrices(SM, groups=src, Zs=ZS)
P("# 말투 6개를 Biber 특징 67개 공간에서 비교 (src/biber_styles.py) — 결과를 본 뒤의 분석, 미리 정하지 않은 분석"); P()
P("## 1. 실험 S 말투 (dev_styled: 같은 원문 390개 × 말투 6개, positive·negative 함께)"); P()
table("구별 AUC (두 말투를 Biber 특징만으로 가르기, 원문 단위 5겹 교차검증. 0.5 = 구별 안 됨 = 비슷함)", S_STYLES, A_S, ".3f")
table(f"중심 거리 (이 묶음 안에서 표준화, 1% 이상 문장에 나오는 특징 {len(FS_)}개. 작을수록 비슷함)", S_STYLES, C_S, ".2f")
P("orig 와의 구별 AUC 와 ours 실패율 (positive 엄격 실패 / negative 거절 실패)")
for k, s in enumerate(S_STYLES):
    m = sty == s
    P(f"  {s:<10} AUC {('—' if k == 0 else f'{A_S[0, k]:.3f}'):>6}  거리 {C_S[0, k]:.2f}  실패 positive {np.mean(fail[m & (np.array(kinds) == 'positive')].astype(float)):.1%}"
      f" / negative {np.mean(fail[m & (np.array(kinds) == 'negative')].astype(float)):.1%}")
P()
pcaS = PCA(3, random_state=0).fit(ZS[np.concatenate(SM)]); PS = np.zeros((len(D), 3)); PS[np.concatenate(SM)] = pcaS.transform(ZS[np.concatenate(SM)])
evS = pcaS.explained_variance_ratio_
top = lambda comp, fs: ", ".join(f"{fs[j][2:]} {comp[j]:+.2f}" for j in np.argsort(-np.abs(comp))[:4])
P(f"PCA (실험 S 말투 2,340문장으로 맞춤) 분산 {evS[0]:.1%} + {evS[1]:.1%} + {evS[2]:.1%}")
for k in range(3): P(f"  PC{k + 1}: {top(pcaS.components_[k], FS_)}")
P()
hovS = [f"{sty[i]} · {kinds[i]} · {'틀림' if str(fail[i]) == '1' else '맞음'}<br>{cut(queries[i])}" for i in range(len(D))]
def viewS(v):
    if v == 0: return [(SM[k], S_STYLES[k], SIX[k], 2.5, 0.6) for k in range(6)]
    k = v - 1; others = np.concatenate([SM[j] for j in range(6) if j not in (k, 0)])
    out = [(others, "다른 말투", GRAY, 2, 0.25)]
    if k != 0: out.append((SM[0], "orig (원래 문장)", RED, 2.5, 0.5))
    out.append((SM[k], S_STYLES[k], BLUE, 3, 0.8)); return out
f1 = scene_fig(PS, ["PC1", "PC2", "PC3"], f"실험 S 말투 6개 · PCA 3축 (이 문장들로 맞춤, 분산 {evS.sum():.0%} 설명)", SM, S_STYLES, viewS, hovS)
f2 = scene_fig(BD, ["차원1 관여↔정보", "차원2 서사↔비서사", "차원3 명시↔상황의존"], "실험 S 말투 6개 · Biber 원래 차원 1·2·3", SM, S_STYLES, viewS, hovS)
h1 = heat(A_S, S_STYLES, "구별 AUC (진할수록 비슷함 · 0.5 = 구별 안 됨)", "AUC", True)
h2 = heat(C_S, S_STYLES, "중심 거리 (진할수록 가까움)", "거리", True)
page(f"{OUT}/styles_S.html", "실험 S 말투 6개를 Biber 특징 67개로 본 지도",
     ["같은 원문 390개를 말투만 바꾼 dev_styled (2,340문장). 내용이 같아서 차이는 말투에서 온다",
      "말투: " + ", ".join(f"{s} = {S_DESC[s]}" for s in S_STYLES),
      "점 하나 = 문장 하나. 처음 보기는 말투 6개를 6가지 색으로 칠함. 위 버튼으로 말투 하나를 고르면 그 말투는 파랑, orig 는 빨강, 나머지는 회색. ◆ = 말투 중심 (이름 표시). 범례를 누르면 말투를 켜고 끔",
      "점이 겹쳐서 축마다 표준편차의 5% 만큼 흔들어 찍었고, 축 범위는 0.5~99.5 백분위 (드문 특징 하나로 튀는 문장은 잘려 보임)",
      "아래 왼쪽: 두 말투 문장을 Biber 특징만으로 가르는 교차검증 AUC (같은 원문이 학습·검증에 갈리지 않게 나눔). 0.5 면 구별 안 됨 = 비슷함",
      "아래 오른쪽: 두 말투 문장 평균 사이 거리 (이 2,340문장 안에서 표준화, 1% 미만 문장에만 나오는 드문 특징은 뺌). PCA 도 같은 공간. 두 맵 모두 진할수록 비슷함",
      "결과를 본 뒤의 탐색 분석 (미리 정하지 않음). 대소문자·끝 부호는 Biber 특징이 아니라 여기 들어 있지 않다"],
     [f1, f2, h1, h2])

# ================================================================ 2. 생성 말투 지시 (ours positive + U negative)
var = D["variant"].fill_null("").to_numpy()
GM = [np.where(np.isin(grp, ["ours_pos", "U_neg"]) & (var == v))[0] for v in G_STYLES]
GP = [np.where((grp == "ours_pos") & (var == v))[0] for v in G_STYLES]
GN = [np.where((grp == "U_neg") & (var == v))[0] for v in G_STYLES]
gidx = np.concatenate(GM); ZG, FG_ = set_z(gidx)
A_G, C_G = matrices(GM, Zs=ZG)
A_P, _ = matrices(GP, Zs=ZG); A_N, _ = matrices(GN, Zs=ZG)
P("## 2. 생성 말투 지시 6개 (ours positive 2,000 + U negative 2,000. 지시는 src/datagen/prompts.py STYLES)"); P()
table("구별 AUC (positive·U negative 합쳐서, 5겹 교차검증. 0.5 = 비슷함)", G_STYLES, A_G, ".3f")
table(f"중심 거리 (이 묶음 안에서 표준화, 특징 {len(FG_)}개, 합쳐서)", G_STYLES, C_G, ".2f")
table("구별 AUC (positive 만)", G_STYLES, A_P, ".3f")
table("구별 AUC (U negative 만)", G_STYLES, A_N, ".3f")
P("같은 지시로 만든 positive ↔ U negative 구별 AUC (낮을수록 같은 지시가 같은 말투를 만들었다는 뜻. 내용 차이도 섞여 있다)")
for k, v in enumerate(G_STYLES): P(f"  {v:<12} {pair_auc(GP[k], GN[k]):.3f}  (n {len(GP[k])} / {len(GN[k])})")
P()
pcaG = PCA(3, random_state=0).fit(ZG[gidx]); PG = np.zeros((len(D), 3)); PG[gidx] = pcaG.transform(ZG[gidx]); evG = pcaG.explained_variance_ratio_
P(f"PCA (positive + U negative 4,000문장으로 맞춤) 분산 {evG[0]:.1%} + {evG[1]:.1%} + {evG[2]:.1%}")
for k in range(3): P(f"  PC{k + 1}: {top(pcaG.components_[k], FG_)}")
GN_ = {"ours_pos": "positive", "U_neg": "U negative"}
hovG = [f"{var[i]} · {GN_.get(grp[i], grp[i])}<br>{cut(queries[i])}" for i in range(len(D))]
def viewG(v):
    if v == 0: return [(GM[k], G_STYLES[k], SIX[k], 2.5, 0.6) for k in range(6)]
    k = v - 1; others = np.concatenate([GM[j] for j in range(6) if j != k])
    return [(others, "다른 말투", GRAY, 2, 0.25), (GP[k], f"{G_STYLES[k]} · positive", BLUE, 3, 0.75), (GN[k], f"{G_STYLES[k]} · U negative", AQUA, 3, 0.75)]
f3 = scene_fig(PG, ["PC1", "PC2", "PC3"], f"생성 말투 지시 6개 · PCA 3축 (이 문장들로 맞춤, 분산 {evG.sum():.0%} 설명)", GM, G_STYLES, viewG, hovG)
f4 = scene_fig(BD, ["차원1 관여↔정보", "차원2 서사↔비서사", "차원3 명시↔상황의존"], "생성 말투 지시 6개 · Biber 원래 차원 1·2·3", GM, G_STYLES, viewG, hovG)
h3 = heat(A_G, G_STYLES, "구별 AUC (진할수록 비슷함 · 0.5 = 구별 안 됨)", "AUC", True)
h4 = heat(C_G, G_STYLES, "중심 거리 (진할수록 가까움)", "거리", True)
page(f"{OUT}/styles_gen.html", "생성 말투 지시 6개를 Biber 특징 67개로 본 지도",
     ["ours positive 2,000 과 U negative 2,000 을 만들 때 Gemini 에 준 말투 지시 6개 (src/datagen/prompts.py STYLES). ours negative 는 이 지시로 만들지 않아 빠짐",
      "지시 원문: 짧은 명령 = short imperative commands (3-8 words), 공손한 문장 = polite full sentences, 구어체 = casual spoken style, "
      "맥락 있는 긴 요청 = longer requests that include some context, 질문형 = questions ('Can you …?'), 대충 타이핑 = terse typing, may be lowercase",
      "문장 내용이 말투마다 다르므로 (실험 S 와 달리) 차이에는 내용도 섞여 있다",
      "처음 보기는 말투 6개를 6가지 색으로 칠함 (positive·U negative 같은 색). 위 버튼으로 말투 하나를 고르면 그 말투의 positive 는 파랑, U negative 는 청록, 나머지는 회색. ◆ = 말투 중심 (positive·U negative 합친 평균)",
      "점이 겹쳐서 축마다 표준편차의 5% 만큼 흔들어 찍었고, 축 범위는 0.5~99.5 백분위",
      "아래 맵: positive 와 U negative 를 합쳐서 계산. positive 만·U negative 만 따로 계산한 표는 styles_report.txt",
      "결과를 본 뒤의 탐색 분석 (미리 정하지 않음). 대소문자·끝 부호는 Biber 특징이 아니라 여기 들어 있지 않다"],
     [f3, f4, h3, h4])

txt = "\n".join(lines); print(txt); open(f"{OUT}/styles_report.txt", "w", encoding="utf-8").write(txt + "\n")
print(f"\n저장: {OUT}/styles_S.html, styles_gen.html, styles_report.txt")
