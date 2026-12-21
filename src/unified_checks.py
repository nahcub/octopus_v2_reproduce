"""(논문에 없는 추가) 실험 U 학습 전 확인 1·2 (EXPERIMENT_DESIGN.md 4.8절).

1. 조작 확인: data/unified/train.jsonl 의 공손 표현 비율 |positive − negative| ≤ 5%p (ours 37.9%p)
   + 보고만: 문체 특징만으로 positive/negative 를 가르는 교차검증 AUC (ours 0.889)
2. 생성기 변화 확인: 지금 Gemini 로 새로 만든 positive (data/raw/drift_check) 와 기존 positive (같은 함수) 를
   문체 특징만으로 가르는 교차검증 AUC ≤ 0.65

문체 특징은 src/style_features.py 와 같은 정의에서 내용성 특징 2개(함수 설명 겹침·학습에 없던 단어)를 뺀 12개
(style_features 4번 "내용성 특징 빼고" 0.889 와 같은 구성). 공손 표현도 같은 정규식.

    python -m src.unified_checks            # 결과: data/raw/u_full/checks.txt
"""
import json
import random
import re
import sys
from collections import Counter

import numpy as np
import spacy
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
nlp = spacy.load("en_core_web_sm")

WH = {"how", "what", "where", "when", "which", "who", "why", "is", "are", "can", "could", "would", "will", "do", "does", "should", "may"}
FUNCW = {"DET", "ADP", "PRON", "AUX", "CCONJ", "SCONJ", "PART"}
FEATS = ["단어 수", "동사 비율", "동사 없음", "명사·숫자 비율", "기능어 비율", "관사 비율", "의문문", "명령문",
         "1인칭", "2인칭(you)", "공손 표현", "구분 기호(:=;)"]
POLITE = re.compile(r"\bplease\b|\b(could|would|can|will) you\b|\bwould you mind\b")


def feats(doc):  # style_features.feats 의 앞 12개와 같음
    w = [t for t in doc if not t.is_punct and not t.is_space]; n = max(len(w), 1)
    pos = [t.pos_ for t in w]; low = doc.text.lower().strip()
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    question = low.endswith("?") or (len(w) > 0 and w[0].lower_ in WH and "?" in low)
    imper = (root is not None and root.pos_ == "VERB" and root.tag_ == "VB" and not question
             and not any(c.dep_ in ("nsubj", "nsubjpass") for c in root.children))
    return [len(w), pos.count("VERB") / n, float("VERB" not in pos), (pos.count("NOUN") + pos.count("PROPN") + pos.count("NUM")) / n,
            sum(p in FUNCW for p in pos) / n, pos.count("DET") / n, float(question), float(imper),
            float(any(t.lower_ in ("i", "me", "my", "mine", "myself", "i'm") for t in w)),
            float(any(t.lower_ in ("you", "your") for t in w)),
            float(bool(POLITE.search(low))), float(len(re.findall(r"[:=;|]", doc.text)) >= 1)]


def featmat(qs):
    return np.array([feats(d) for d in nlp.pipe(qs, batch_size=256)])


def cv_auc(X, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    p = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


lines = []
def P(s=""):
    print(s); lines.append(s)


def compare(title, a_rows, b_rows, a_name, b_name):
    X = featmat([r["query"] for r in a_rows + b_rows]); y = np.array([0] * len(a_rows) + [1] * len(b_rows))
    pol = FEATS.index("공손 표현")
    pa, pb = X[y == 0, pol].mean(), X[y == 1, pol].mean()
    P(f"\n## {title}  ({a_name} {len(a_rows)}, {b_name} {len(b_rows)})")
    P(f"   공손 표현: {a_name} {pa:.1%}  {b_name} {pb:.1%}  차이 {abs(pa - pb) * 100:.1f}%p")
    P(f"   문체 특징 12개로 가르는 교차검증 AUC: {cv_auc(X, y):.3f}")
    sd = X.std(0) + 1e-9
    P(f"   {'특징':<16}{a_name:>12}{b_name:>12}{'차이(표준편차)':>16}")
    for j in np.argsort(-np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)) / sd)[:6]:
        P(f"   {FEATS[j]:<16}{X[y == 0, j].mean():>12.2f}{X[y == 1, j].mean():>12.2f}{(X[y == 1, j].mean() - X[y == 0, j].mean()) / sd[j]:>+16.2f}")
    return abs(pa - pb), X, y


# ---- 1. 조작 확인
P("# 실험 U 학습 전 확인 (EXPERIMENT_DESIGN.md 4.8절)")
ours = L("data/train.jsonl"); uni = L("data/unified/train.jsonl")
compare("참고: ours train positive vs negative", [r for r in ours if r["kind"] == "positive"],
        [r for r in ours if r["kind"] == "negative"], "positive", "negative")
gap, _, _ = compare("확인 1: U train positive vs negative", [r for r in uni if r["kind"] == "positive"],
                    [r for r in uni if r["kind"] == "negative"], "positive", "negative")
P(f"   → 확인 1 (공손 차이 ≤ 5%p): {'통과' if gap <= 0.05 else '실패'}")

# ---- 2. 생성기 변화 확인: 새 positive vs 같은 함수의 기존 positive
new = L("data/raw/drift_check/dataset.jsonl")
fns = sorted({r["function"] for r in new})
old_all = [r for r in ours if r["kind"] == "positive" and r["function"] in fns]
P(f"\n함수: {', '.join(fns)}")
_, X, y = compare("확인 2: 기존 positive vs 새 positive (같은 함수, 기존 전부)", old_all, new, "기존", "새")
a_all = cv_auc(X, y)
# 기존 쪽을 함수당 같은 수로 맞춰 여러 번 (표본 수 차이 영향 확인)
need = Counter(r["function"] for r in new); aucs = []
for s in range(10):
    rng = random.Random(s)
    old = [r for f in fns for r in rng.sample([o for o in old_all if o["function"] == f], need[f])]
    Xs = featmat([r["query"] for r in old + new]); ys = np.array([0] * len(old) + [1] * len(new))
    aucs.append(cv_auc(Xs, ys))
P(f"   기존을 함수당 같은 수로 맞춘 10번: AUC {np.mean(aucs):.3f} (범위 {min(aucs):.3f}~{max(aucs):.3f})")
P(f"   → 확인 2 (AUC ≤ 0.65): {'통과' if a_all <= 0.65 else '실패'}")

open("data/raw/u_full/checks.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
