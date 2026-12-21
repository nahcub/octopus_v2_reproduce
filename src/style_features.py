"""(논문에 없는 추가) 말투를 이름 대신 '셀 수 있는 문체 특징'으로 쪼개서, 어떤 특징이 결과 차이를 내는지 본다.

Biber 의 다차원 분석처럼 문장마다 품사 비율·문장 형태 같은 특징을 세고 (spaCy en_core_web_sm),
1) 말투별 특징 평균: dev_styled (같은 원문 400개를 6가지 말투로 바꾼 것 → 내용은 같고 말투만 다름) + 사람 질문(MASSIVE·BFCL)
2) ours (orig 말투로만 학습) 가 말투 바뀐 문장에서 틀리는 것을 특징이 설명하나: positive 정답 실패, negative 거절 실패
3) 같은 질문을 사람 질문에: ours 가 MASSIVE·BFCL positive 를 거절(missed_call)하는 것을 특징이 설명하나
설명력은 교차검증 AUC (0.5 = 못 맞힘, 1 = 완벽). dev_styled 는 같은 원문이 학습·검증에 갈리지 않게 원문 단위로 나눈다.

랩탑, 저장소 루트에서 (임베딩은 src/style_map.py 와 같은 bge-small):
    python -m src.style_features        # 결과: data/raw/style_features/
"""
import json, os, re, sys
os.environ["USE_TF"] = "0"
import numpy as np, spacy, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from transformers import AutoModel, AutoTokenizer
from src.toy_api import FUNCTIONS

sys.stdout.reconfigure(encoding="utf-8")
OUT = "data/raw/style_features"; os.makedirs(OUT, exist_ok=True)
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
STYLES = ["orig", "need", "howto", "fragment", "nonnative", "form"]
nlp = spacy.load("en_core_web_sm")

# ---- 데이터
dev = L("data/style/dev_styled.jsonl")
pr = {p["index"]: p for p in L("data/raw/eval/style/ours/probs.jsonl")}
for i, r in enumerate(dev):
    p = pr[i]; r["refused"] = bool(p.get("func")) and p["func"]["chosen"] == "<nexa_20>"
    r["exact"] = p["output"].strip() == r["call"].strip()
hum = []
for src, nm in (("data/raw/eval_massive/ours/scored.jsonl", "MASSIVE"), ("data/raw/eval_bfcl/ours/scored.jsonl", "BFCL")):
    for r in L(src):
        r["src"] = nm; r["hstyle"] = r.get("style") or "-"; hum.append(r)
train_q = [r["query"] for r in L("data/train.jsonl")]  # ours 가 실제로 학습한 문장 (orig 말투)

# ---- 특징
CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
FUNCW = {"DET", "ADP", "PRON", "AUX", "CCONJ", "SCONJ", "PART"}
WH = {"how", "what", "where", "when", "which", "who", "why", "is", "are", "can", "could", "would", "will", "do", "does", "should", "may"}
desc_lem = []
for f in FUNCTIONS:
    d = nlp(re.sub(r"[_()]", " ", f["description"]).lower())
    desc_lem.append({t.lemma_ for t in d if t.pos_ in CONTENT and not t.is_stop})
train_vocab = {t.lemma_.lower() for d in nlp.pipe(train_q, batch_size=256) for t in d if t.is_alpha}

FEATS = ["단어 수", "동사 비율", "동사 없음", "명사·숫자 비율", "기능어 비율", "관사 비율", "의문문", "명령문",
         "1인칭", "2인칭(you)", "공손 표현", "구분 기호(:=;)", "함수 설명과 단어 겹침", "학습에 없던 단어 비율"]
def feats(doc, func=None):
    w = [t for t in doc if not t.is_punct and not t.is_space]; n = max(len(w), 1)
    pos = [t.pos_ for t in w]; low = doc.text.lower().strip()
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    question = low.endswith("?") or (len(w) > 0 and w[0].lower_ in WH and "?" in low)
    imper = (root is not None and root.pos_ == "VERB" and root.tag_ == "VB" and not question
             and not any(c.dep_ in ("nsubj", "nsubjpass") for c in root.children))
    cont = {t.lemma_.lower() for t in w if t.pos_ in CONTENT and not t.is_stop}
    if func is not None and func in {f["name"] for f in FUNCTIONS}:
        dl = desc_lem[[f["name"] for f in FUNCTIONS].index(func)]
        ov = len(cont & dl) / max(len(cont), 1)
    else:  # negative: 가장 많이 겹치는 함수 기준
        ov = max(len(cont & dl) / max(len(cont), 1) for dl in desc_lem)
    alpha = [t.lemma_.lower() for t in w if t.is_alpha]
    return [len(w), pos.count("VERB") / n, float("VERB" not in pos), (pos.count("NOUN") + pos.count("PROPN") + pos.count("NUM")) / n,
            sum(p in FUNCW for p in pos) / n, pos.count("DET") / n, float(question), float(imper),
            float(any(t.lower_ in ("i", "me", "my", "mine", "myself", "i'm") for t in w)),
            float(any(t.lower_ in ("you", "your") for t in w)),
            float(bool(re.search(r"\bplease\b|\b(could|would|can|will) you\b|\bwould you mind\b", low))),
            float(len(re.findall(r"[:=;|]", doc.text)) >= 1), ov,
            sum(a not in train_vocab for a in alpha) / max(len(alpha), 1)]
def featmat(rows):
    docs = nlp.pipe([r["query"] for r in rows], batch_size=256)
    return np.array([feats(d, r["function"] if r["kind"] == "positive" else None) for d, r in zip(docs, rows)])
Xd, Xh = featmat(dev), featmat(hum)

# 학습 문장과의 최근접 유사도 (문체 특징은 아니지만 '학습과 얼마나 먼가' 비교용)
tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5"); mdl = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").eval()
@torch.no_grad()
def emb(xs):
    out = []
    for k in range(0, len(xs), 64):
        b = tok(xs[k:k + 64], padding=True, truncation=True, max_length=128, return_tensors="pt")
        out.append(torch.nn.functional.normalize(mdl(**b).last_hidden_state[:, 0], dim=-1))
    return torch.cat(out).numpy()
ET = emb(train_q)
nn_d = (emb([r["query"] for r in dev]) @ ET.T).max(1); nn_h = (emb([r["query"] for r in hum]) @ ET.T).max(1)
ALL = FEATS + ["학습 최근접 유사도"]
Xd = np.column_stack([Xd, nn_d]); Xh = np.column_stack([Xh, nn_h])

lines = []
def P(s=""): lines.append(s)

# ---- 1. 말투별 특징 평균
sty = np.array([r["style"] for r in dev])
hs = np.array([f"{r['src']}·{r['hstyle']}" for r in hum])
cols = [(s, Xd[sty == s]) for s in STYLES] + [(h, Xh[hs == h]) for h in ("MASSIVE·imperative", "MASSIVE·question", "BFCL·imperative", "BFCL·question")]
P("# 1. 말투별 문체 특징 평균 (dev_styled: 같은 원문 390개 × 말투 6개 / 사람 질문은 positive·negative 를 사람 검수 말투 태그로 나눔)")
P("#    비율은 0~1. '의문문'·'명령문' 등 0/1 특징은 그런 문장의 비율. * = orig 보다 표준편차 0.5 이상 차이")
P()
P(f"{'특징':<22}" + "".join(f"{c[:14]:>15}" for c, _ in cols))
sd = Xd.std(0) + 1e-9
for j, f in enumerate(ALL):
    o = Xd[sty == "orig", j].mean()
    cells = []
    for c, X in cols:
        v = X[:, j].mean(); mark = "*" if abs(v - o) / sd[j] >= 0.5 and c != "orig" else " "
        cells.append(f"{v:>14.2f}{mark}")
    P(f"{f:<22}" + "".join(cells))
P("".join([f"{'n':<22}"] + [f"{len(X):>15}" for _, X in cols]))

# ---- 2. ours 결과를 특징이 설명하나 (dev_styled)
def cv_auc(X, y, groups=None):
    if y.sum() < 5 or (1 - y).sum() < 5: return float("nan")
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    cv = GroupKFold(5) if groups is not None else StratifiedKFold(5, shuffle=True, random_state=0)
    p = cross_val_predict(m, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)
def coefs(X, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")).fit(X, y)
    return m[-1].coef_[0]
onehot = lambda labels, cats: np.array([[float(l == c) for c in cats] for l in labels])

def block(title, X, y, groups, style_lab=None, style_cats=None):
    P(); P(title); P(f"   실패 {int(y.sum())} / {len(y)}")
    a_f = cv_auc(X[:, :len(FEATS)], y, groups); a_all = cv_auc(X, y, groups)
    if style_lab is not None:
        S = onehot(style_lab, style_cats); a_s = cv_auc(S, y, groups); a_fs = cv_auc(np.column_stack([S, X[:, :len(FEATS)]]), y, groups)
        P(f"   교차검증 AUC: 말투 이름만 {a_s:.3f} | 문체 특징만 {a_f:.3f} | 말투 이름+특징 {a_fs:.3f} | 특징+학습 유사도 {a_all:.3f}")
    else:
        P(f"   교차검증 AUC: 문체 특징만 {a_f:.3f} | 특징+학습 유사도 {a_all:.3f}")
    c = coefs(X, y)
    P(f"   {'특징':<22}{'실패 평균':>10}{'성공 평균':>10}{'계수(+면 실패 쪽)':>18}")
    for j in np.argsort(-np.abs(c)):
        P(f"   {ALL[j]:<22}{X[y == 1, j].mean():>10.2f}{X[y == 0, j].mean():>10.2f}{c[j]:>+18.2f}")

kind = np.array([r["kind"] for r in dev]); grp = np.array([r["src_index"] for r in dev])
pm, nm_ = kind == "positive", kind == "negative"
y_pos = np.array([not r["exact"] for r in dev])[pm].astype(int)
y_neg = np.array([not r["refused"] for r in dev])[nm_].astype(int)
P(); P("# 2. ours (orig 말투로만 학습) 가 말투 바뀐 문장에서 틀리는 것을 특징이 설명하나 (dev_styled, 원문 단위 교차검증)")
P("#    계수는 표준화 로지스틱 회귀 (특징끼리 겹치는 정보가 있어 크기 비교는 대략적으로만)")
block("## 2a. positive: 정답 호출과 다름 (엄격)", Xd[pm], y_pos, grp[pm], sty[pm], STYLES)
block("## 2b. negative: 거절 못 함 (함수 호출해 버림)", Xd[nm_], y_neg, grp[nm_], sty[nm_], STYLES)

# ---- 3. 사람 질문
hk = np.array([r["kind"] for r in hum])
y_hp = np.array([r["outcome"] == "function:missed_call" for r in hum])[hk == "positive"].astype(int)
y_hn = np.array([r["outcome"] == "function:false_call" for r in hum])[hk == "negative"].astype(int)
P(); P("# 3. 사람 질문 (MASSIVE+BFCL, ours 출력). 5겹 교차검증")
block("## 3a. positive: 거절해 버림 (과잉 거절, missed_call)", Xh[hk == "positive"], y_hp, None, hs[hk == "positive"], sorted(set(hs)))
block("## 3b. negative: 함수 호출해 버림 (false_call)", Xh[hk == "negative"], y_hn, None, hs[hk == "negative"], sorted(set(hs)))

# ---- 4. 지름길 후보: ours 의 학습 데이터에서 positive 와 negative 가 문체로 갈리는가
#      (갈리면 모델이 내용 대신 문체로 거절을 배웠을 수 있다. 3a 의 실패 쪽 특징과 방향이 같은지 본다)
tr_rows = L("data/train.jsonl"); Xt = featmat(tr_rows); tk = np.array([r["kind"] for r in tr_rows])
P(); P("# 4. ours 학습 데이터(data/train.jsonl)의 positive vs negative 문체 차이 (지름길 후보)")
yt = (tk == "negative").astype(int); keep = [j for j, f in enumerate(FEATS) if f not in ("함수 설명과 단어 겹침", "학습에 없던 단어 비율")]
pol = FEATS.index("공손 표현")
P(f"   교차검증 AUC (특징으로 positive/negative 맞히기): 전체 {cv_auc(Xt, yt):.3f} | 내용성 특징(함수 설명 겹침·학습에 없던 단어) 빼고 {cv_auc(Xt[:, keep], yt):.3f}"
  f" | 공손 표현 하나만 {roc_auc_score(yt, -Xt[:, pol]):.3f}")
P(f"   {'특징':<22}{'positive':>10}{'negative':>10}{'차이(표준편차 단위)':>20}")
sdt = Xt.std(0) + 1e-9
for j in np.argsort(-np.abs(Xt[tk == "negative"].mean(0) - Xt[tk == "positive"].mean(0)) / sdt):
    a, b = Xt[tk == "positive", j].mean(), Xt[tk == "negative", j].mean()
    P(f"   {FEATS[j]:<22}{a:>10.2f}{b:>10.2f}{(b - a) / sdt[j]:>+20.2f}")

txt = "\n".join(lines); print(txt); open(f"{OUT}/style_features_report.txt", "w", encoding="utf-8").write(txt + "\n")
import csv
with open(f"{OUT}/features.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "style", "kind", "query", "fail"] + ALL)
    for r, x in zip(dev, Xd):
        fail = (not r["exact"]) if r["kind"] == "positive" else (not r["refused"])
        w.writerow(["dev_styled", r["style"], r["kind"], r["query"], int(fail)] + [round(v, 3) for v in x])
    for r, x in zip(hum, Xh):
        fail = r["outcome"] == ("function:missed_call" if r["kind"] == "positive" else "function:false_call")
        w.writerow([r["src"], r["hstyle"], r["kind"], r["query"], int(fail)] + [round(v, 3) for v in x])
print(f"\n저장: {OUT}/style_features_report.txt, features.csv")
