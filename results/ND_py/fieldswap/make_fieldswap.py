# 칸 이름 바꾸기 시험지 (ND-py 후속, 2026-11-30, 논문에 없는 추가). 저장소 루트에서 실행.
# 입력: data/style/dev_styled.jsonl 의 양식체(form) negative 199개 (원본 파일은 읽기만)
# 출력: runs/fieldswap/form_neg_{orig,name,nokey}.jsonl  (같은 순서, 같은 필드, query 만 다름)
#   orig  : 그대로 (같은 모델 안에서 짝지어 비교하기 위한 기준)
#   name  : 칸 이름 topic·subject 만 about 으로 바꿈 (그 밖의 문장은 orig 와 글자까지 같음)
#   nokey : 모든 칸 이름을 지우고 값만 "; " 로 이음 (key: value 모양을 없앰)
import json, re
from pathlib import Path

SEG = re.compile(r'^\s*([^:=;\[\]]{1,40}?)\s*([:=])\s*(.+?)\s*$')
NAME_MAP = {"topic": "about", "subject": "about"}

def parts(q):
    return [p for p in q.split(";") if p.strip()]

def rename(q):
    out = []
    for p in parts(q):
        m = SEG.match(p)
        if m and m.group(1).strip().lower() in NAME_MAP:
            out.append(f"{NAME_MAP[m.group(1).strip().lower()]}{m.group(2)}{' ' if m.group(2) == ':' else ''}{m.group(3)}")
        else:
            out.append(p.strip())
    return "; ".join(out) if out != [p.strip() for p in parts(q)] else q

def nokey(q):
    vals = []
    for p in parts(q):
        m = SEG.match(p)
        vals.append(m.group(3) if m else p.strip())
    return "; ".join(vals)

rows = [json.loads(l) for l in open("data/style/dev_styled.jsonl", encoding="utf-8")]
F = [dict(r, style_index=i) for i, r in enumerate(rows) if r["style"] == "form" and r["kind"] == "negative"]
out = Path("runs/fieldswap"); out.mkdir(parents=True, exist_ok=True)
n_changed = {}
for name, fn in [("orig", lambda q: q), ("name", rename), ("nokey", nokey)]:
    with open(out / f"form_neg_{name}.jsonl", "w", encoding="utf-8") as f:
        for r in F:
            f.write(json.dumps(dict(r, query=fn(r["query"])), ensure_ascii=False) + "\n")
    n_changed[name] = sum(fn(r["query"]) != r["query"] for r in F)
print("문항", len(F), "| 바뀐 문장 수", n_changed)
for r in F[:3] + [r for r in F if rename(r["query"]) != r["query"]][:3]:
    print("orig :", r["query"]); print("name :", rename(r["query"])); print("nokey:", nokey(r["query"])); print()
