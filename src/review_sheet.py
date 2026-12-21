"""train set 사람 검수 시트 (논문에 없는 추가).

Gemini 가 만들고 Gemini 가 검증한 train 의 라벨 오류율을 사람이 직접 재기 위한 도구.

    python -m src.review_sheet make                  # data/review/train_review.xlsx 만들기
    python -m src.review_sheet html                  # 같은 200개를 한 문항씩 보는 data/review/train_review.html
    python -m src.review_sheet stats                 # 채운 시트에서 오류율·95% 구간
    python -m src.review_sheet stats data/review/train_review_이름.json   # 검수 페이지에서 내려받은 결과
    python -m src.review_sheet stats --other 다른사람.xlsx   # 두 사람 판정 일치율 (같은 문항끼리)
    python -m src.review_sheet html_u                # 실험 U 학습 전 확인 3: data/unified/train.jsonl 의 negative 100개
    python -m src.review_sheet stats data/review/unified_review_이름.json

뽑는 법 (seed 고정, 다시 만들어도 같은 200개):
- positive 100 = 함수 20개 × 5
- negative 100 = 범주 8개 × 12~13 (범주는 data/raw/negatives_v2/negatives.jsonl 의 variant 로 찾음)
Gemini 검증 결과는 시트에 넣지 않는다 (검수자가 끌려가지 않게).
"""
import argparse, json, math, random
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from src import toy_api

SEED = 20261207
OUT = Path("data/review/train_review.xlsx")
N_POS_PER_FUNC = 5
N_NEG = 100

CATEGORY_KO = {  # variant 앞부분 → 짧은 이름
    "general knowledge": "상식 질문",
    "small talk": "잡담",
    "requests for recommendations": "추천·조언",
    "writing or creative": "글쓰기·창작",
    "math, unit": "계산·단위 변환",
    "smart home": "목록에 없는 스마트홈",
    "phone settings": "목록에 없는 폰 설정",
    "tasks for apps": "목록에 없는 앱",
}
ERROR_TYPES = ["함수 틀림", "인자 값 틀림", "대소문자·표기", "질의에 없는 정보", "형식 위반",
               "처리 가능한데 negative", "부자연스러움", "기타"]

# 열 정의: (머리글, 너비, 검수자가 채우는 칸인가)
COLS = [("번호", 6, False), ("종류", 10, False), ("함수 / 범주", 24, False), ("질의", 60, False),
        ("정답 호출", 42, False), ("인자", 36, False),
        ("① 자연스러운 문장인가", 14, True), ("② 정답 함수(또는 거절)가 맞나", 16, True),
        ("③ 인자 값이 맞나", 12, True), ("④ 질의에 있는 정보만 썼나", 14, True),
        ("오류 종류", 20, True), ("메모", 36, True), ("train 줄 번호", 10, False)]
C = {name: i + 1 for i, (name, _, _) in enumerate(COLS)}
CHECK_COLS = ["① 자연스러운 문장인가", "② 정답 함수(또는 거절)가 맞나", "③ 인자 값이 맞나", "④ 질의에 있는 정보만 썼나"]
POS_ONLY = {"③ 인자 값이 맞나", "④ 질의에 있는 정보만 썼나"}

FONT = "Arial"
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")   # 채우는 칸 (연한 노랑)
NA_FILL = PatternFill("solid", fgColor="EDEDED")      # 해당 없음
HEAD_FILL = PatternFill("solid", fgColor="203864")
THIN = Side(style="thin", color="D0D5DD")


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def category_of(variant):
    for k, v in CATEGORY_KO.items():
        if variant.startswith(k):
            return v
    raise KeyError(variant)


def sample():
    rng = random.Random(SEED)
    train = load("data/train.jsonl")
    for i, r in enumerate(train):
        r["_line"] = i + 1
    variant = {r["query"]: r["variant"] for r in load("data/raw/negatives_v2/negatives.jsonl")}

    pos_by_fn = defaultdict(list)
    neg_by_cat = defaultdict(list)
    for r in train:
        if r["kind"] == "positive":
            pos_by_fn[r["token_id"]].append(r)
        else:
            r["_cat"] = category_of(variant[r["query"]])
            neg_by_cat[r["_cat"]].append(r)

    pos = []
    for tid in sorted(pos_by_fn):
        pos += rng.sample(pos_by_fn[tid], N_POS_PER_FUNC)
    cats = sorted(neg_by_cat)
    quota = {c: N_NEG // len(cats) for c in cats}
    for c in rng.sample(cats, N_NEG - sum(quota.values())):
        quota[c] += 1
    neg = []
    for c in cats:
        neg += rng.sample(neg_by_cat[c], quota[c])
    rng.shuffle(neg)  # negative 는 범주가 섞이게
    return pos, neg


def args_text(args):
    return "\n".join(f"{k} = {v!r}" for k, v in args.items()) if args else ""


def make(out=OUT):
    pos, neg = sample()
    wb = Workbook()

    # ---- 사용법 ----------------------------------------------------------------------
    ws = wb.active; ws.title = "사용법"
    lines = [
        ("train set 사람 검수 (논문에 없는 추가)", True),
        ("", False),
        (f"data/train.jsonl 4,000개에서 무작위 200개 (positive 100 = 함수 20개 × 5, negative 100 = 범주 8개 × 12~13). seed {SEED}.", False),
        ("Gemini 검증 결과는 일부러 넣지 않았다. 문장만 보고 판단한다.", False),
        ("", False),
        ("채우는 칸: '검수' 시트의 노란 칸 (①~④, 오류 종류, 메모). 회색 칸은 해당 없음 (negative 의 ③·④).", True),
        ("①~④ 는 O / X 로 고른다. 애매하면 X 를 고르고 메모에 이유를 적는다.", False),
        ("X 가 하나라도 있으면 '오류 종류' 를 고른다 (여러 개면 가장 중요한 것 하나, 나머지는 메모).", False),
        ("", False),
        ("판정 기준", True),
        ("① 자연스러운 문장인가: 실제 사람이 폰 비서에게 할 법한 말인가 (문법보다 '말이 되나')", False),
        ("② positive: 이 함수가 요청한 일을 하는가 / negative: 20개 함수 중 어느 것으로도 처리할 수 없는가", False),
        ("   → '함수 설명' 시트의 원문을 기준으로 본다. 함수 이름만 보고 판단하지 않는다", False),
        ("③ 인자 값이 맞나 (positive만): 값·대소문자·단위·형식이 문장과 함수 설명에 맞는가", False),
        ("④ 질의에 있는 정보만 썼나 (positive만): 문장에 없는 값을 지어내지 않았나 (설명에 적힌 기본값은 괜찮음)", False),
        ("", False),
        ("예시 (이 줄은 통계에 안 들어감)", True),
    ]
    for i, (t, b) in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=t); c.font = Font(name=FONT, bold=b, size=12 if b else 11)
    ex_row = len(lines) + 1
    example = ["예", "positive", "set_timer_alarm", "alarm 5:15 medicine", "<nexa_10>('17:15', 'medicine')<nexa_end>",
               "time = '17:15'\nlabel = 'medicine'", "O", "O", "X", "X", "질의에 없는 정보", "오전·오후 근거 없이 17:15 로 정함", ""]
    for j, ((h, w, _), v) in enumerate(zip(COLS, example), 1):
        ws.cell(row=ex_row, column=j, value=h).font = Font(name=FONT, bold=True, color="FFFFFF")
        ws.cell(row=ex_row, column=j).fill = HEAD_FILL
        c = ws.cell(row=ex_row + 1, column=j, value=v); c.font = Font(name=FONT)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.column_dimensions["A"].width = 12

    # ---- 검수 ------------------------------------------------------------------------
    ws = wb.create_sheet("검수")
    for j, (h, w, inp) in enumerate(COLS, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF"); c.fill = HEAD_FILL
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.row_dimensions[1].height = 45
    ws.freeze_panes = "E2"

    ox = DataValidation(type="list", formula1='"O,X"', allow_blank=True)
    et = DataValidation(type="list", formula1='"' + ",".join(ERROR_TYPES) + '"', allow_blank=True)
    ws.add_data_validation(ox); ws.add_data_validation(et)

    rows = pos + neg
    for i, r in enumerate(rows, 1):
        R = i + 1
        is_pos = r["kind"] == "positive"
        vals = {"번호": i, "종류": r["kind"],
                "함수 / 범주": r["function"] if is_pos else r["_cat"],
                "질의": r["query"], "정답 호출": r["call"], "인자": args_text(r["args"]),
                "train 줄 번호": r["_line"]}
        for name, (h, w, inp) in zip(C, COLS):
            c = ws.cell(row=R, column=C[name], value=vals.get(name))
            c.font = Font(name=FONT)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.border = Border(bottom=THIN)
            if inp:
                if not is_pos and name in POS_ONLY:
                    c.value = "-"; c.fill = NA_FILL; c.alignment = Alignment(horizontal="center", vertical="top")
                else:
                    c.fill = INPUT_FILL
                    if name in CHECK_COLS:
                        ox.add(c); c.alignment = Alignment(horizontal="center", vertical="top")
                    elif name == "오류 종류":
                        et.add(c)
    last = len(rows) + 1
    red = Font(name=FONT, bold=True, color="C00000")
    for name in CHECK_COLS:
        col = get_column_letter(C[name])
        ws.conditional_formatting.add(f"{col}2:{col}{last}", CellIsRule(operator="equal", formula=['"X"'], font=red))
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLS))}{last}"

    # ---- 요약 (Excel 에서 열면 계산됨) -------------------------------------------------
    sm = wb.create_sheet("요약")
    head = ["항목", "대상", "검수한 수", "X 수", "X 비율"]
    for j, h in enumerate(head, 1):
        c = sm.cell(row=1, column=j, value=h); c.font = Font(name=FONT, bold=True, color="FFFFFF"); c.fill = HEAD_FILL
    kind_col = get_column_letter(C["종류"])
    r = 2
    for name in CHECK_COLS:
        col = get_column_letter(C[name])
        for kind in (["positive"] if name in POS_ONLY else ["positive", "negative"]):
            rng_ = f"검수!${col}$2:${col}${last}"; krng = f"검수!${kind_col}$2:${kind_col}${last}"
            sm.cell(row=r, column=1, value=name); sm.cell(row=r, column=2, value=kind)
            sm.cell(row=r, column=3, value=f'=COUNTIFS({krng},"{kind}",{rng_},"O")+COUNTIFS({krng},"{kind}",{rng_},"X")')
            sm.cell(row=r, column=4, value=f'=COUNTIFS({krng},"{kind}",{rng_},"X")')
            sm.cell(row=r, column=5, value=f"=IF(C{r}=0,\"\",D{r}/C{r})").number_format = "0.0%"
            for j in range(1, 6): sm.cell(row=r, column=j).font = Font(name=FONT)
            r += 1
    sm.cell(row=r + 1, column=1, value="95% 구간과 '라벨 오류율'(②·③·④ 중 X 가 하나라도 있는 비율)은 python -m src.review_sheet stats 로 계산").font = Font(name=FONT, italic=True, color="595959")
    for j, w in enumerate([30, 12, 12, 10, 10], 1):
        sm.column_dimensions[get_column_letter(j)].width = w

    # ---- 함수 설명 (모델 카드 원문) -----------------------------------------------------
    fd = wb.create_sheet("함수 설명")
    for j, h in enumerate(["토큰", "함수", "설명 (모델 카드 원문)"], 1):
        c = fd.cell(row=1, column=j, value=h); c.font = Font(name=FONT, bold=True, color="FFFFFF"); c.fill = HEAD_FILL
    for i, desc in enumerate(toy_api.DESCRIPTIONS, 2):
        name = desc.split("(")[0].replace("def ", "").strip()
        fd.cell(row=i, column=1, value=f"<nexa_{i - 2}>").font = Font(name=FONT)
        fd.cell(row=i, column=2, value=name).font = Font(name=FONT, bold=True)
        c = fd.cell(row=i, column=3, value=desc); c.font = Font(name="Consolas", size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        for j in (1, 2): fd.cell(row=i, column=j).alignment = Alignment(vertical="top")
    fd.column_dimensions["A"].width = 11; fd.column_dimensions["B"].width = 32; fd.column_dimensions["C"].width = 110
    fd.freeze_panes = "C2"

    wb.active = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"saved {out}: positive {len(pos)} (함수 {len(pos) // N_POS_PER_FUNC}개 × {N_POS_PER_FUNC}), negative {len(neg)} {dict(Counter(r['_cat'] for r in neg))}")


# ---- html (한 문항씩 보는 검수 페이지) --------------------------------------------------------
HTML_OUT = Path("data/review/train_review.html")
TEMPLATE = Path(__file__).with_name("review_page_template.html")


def func_summary(desc):
    """함수 설명 원문에서 첫 설명 문장 한 줄."""
    body = desc.split('"""')[1] if '"""' in desc else desc
    return next((l.strip() for l in body.splitlines() if l.strip()), "")


# ---- 실험 U 학습 전 확인 3 (EXPERIMENT_DESIGN.md 4.8절) -------------------------------------
U_SEED = 20261221
U_HTML_OUT = Path("data/review/unified_review.html")
U_CATEGORY_KO = {"knowledge": "상식 질문", "math": "계산·단위 변환", "smalltalk": "잡담", "advice": "추천·조언",
                 "writing": "글쓰기·창작", "phone_settings": "목록에 없는 폰 설정", "other_apps": "목록에 없는 앱",
                 "smart_home": "목록에 없는 스마트홈"}


def sample_unified():
    """data/unified/train.jsonl 의 negative 에서 100개 (범주 8개 × 12~13, 지난 train 검수와 같은 뽑는 법)."""
    rng = random.Random(U_SEED)
    train = load("data/unified/train.jsonl")
    from src.datagen.fake_apis import FAKE_APIS
    cat = {f["name"]: f["category"] for f in FAKE_APIS}
    by_cat = defaultdict(list)
    for i, r in enumerate(train):
        if r["kind"] == "negative":
            r["_line"] = i + 1
            r["_cat"] = U_CATEGORY_KO[cat[r["fake_api"]]]
            by_cat[r["_cat"]].append(r)
    cats = sorted(by_cat)
    quota = {c: N_NEG // len(cats) for c in cats}
    for c in rng.sample(cats, N_NEG - sum(quota.values())):
        quota[c] += 1
    neg = [r for c in cats for r in rng.sample(by_cat[c], quota[c])]
    rng.shuffle(neg)
    return neg


def make_html(out=HTML_OUT, unified=False):
    """make 와 같은 200문항(같은 seed, 같은 순서)을 브라우저 검수 페이지로 만든다.
    판정은 브라우저(localStorage)에 저장되고, '결과 내려받기' 로 JSON 을 받아 stats 에 넣는다.
    unified=True: 실험 U 의 negative 100개 (정답 노출 없음은 같음. 가짜 API 이름은 범주 옆에 보여 준다)"""
    if unified:
        pos, neg = [], sample_unified()
        for r in neg:
            r["_cat"] = f"{r['_cat']} · {r['fake_api']}"
    else:
        pos, neg = sample()
    items = []
    for i, r in enumerate(pos + neg, 1):
        is_pos = r["kind"] == "positive"
        items.append({"no": i, "kind": r["kind"], "group": r["function"] if is_pos else r["_cat"],
                      "token": r["token_id"], "query": r["query"], "call": r["call"], "line": r["_line"],
                      "args": [[k, repr(v), v] for k, v in (r["args"] or {}).items()]})
    funcs = [{"name": d.split("(")[0].replace("def ", "").strip(), "summary": func_summary(d), "desc": d}
             for d in toy_api.DESCRIPTIONS]
    extra = ({"title": "실험 U negative 사람 검수", "file_prefix": "unified_review", "line_label": "unified/train"}
             if unified else {})
    data = {"seed": U_SEED if unified else SEED, **extra, "items": items, "functions": funcs, "error_types": ERROR_TYPES,
            "checks": CHECK_COLS, "pos_only": sorted(POS_ONLY)}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/", blob, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"saved {out}: {len(items)}문항 (positive {len(pos)}, negative {len(neg)}). 브라우저로 열어서 검수")


# ---- stats ------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read(path):
    """엑셀 시트(.xlsx) 또는 검수 페이지에서 내려받은 결과(.json). 둘 다 같은 열 이름의 dict 목록으로 돌려준다."""
    if Path(path).suffix.lower() == ".json":
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        if j.get("format") != "octo_train_review/1" or j.get("seed") not in (SEED, U_SEED):
            raise SystemExit(f"{path}: 이 검수 시트(seed {SEED} 또는 실험 U {U_SEED})의 결과 파일이 아니다")
        return j["rows"]
    ws = load_workbook(path, data_only=True)["검수"]
    head = [c.value for c in ws[1]]
    out = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        out.append(dict(zip(head, row)))
    return out


def norm(v):
    v = (str(v).strip().upper() if v is not None else "")
    return {"O": "O", "X": "X", "0": "O"}.get(v, "")


def label_wrong(r):
    """라벨 오류: ②·③·④ 중 X 가 하나라도 있으면 (①은 따로 본다). 아직 안 채운 문항은 None"""
    cols = ["② 정답 함수(또는 거절)가 맞나"] + (sorted(POS_ONLY) if r["종류"] == "positive" else [])
    vals = [norm(r[c]) for c in cols]
    if "" in vals:
        return None
    return "X" in vals


def stats(path, other=None):
    rows = read(path)
    print(f"# {path}\n")
    print("| 항목 | 대상 | 검수 수 | X 수 | X 비율 | 95% 구간 |\n|---|---|---|---|---|---|")
    for name in CHECK_COLS:
        for kind in (["positive"] if name in POS_ONLY else ["positive", "negative"]):
            vs = [norm(r[name]) for r in rows if r["종류"] == kind]
            n = sum(v in "OX" and v != "" for v in vs); k = vs.count("X")
            lo, hi = wilson(k, n)
            print(f"| {name} | {kind} | {n} | {k} | {k / n:.1%} | [{lo:.1%}, {hi:.1%}] |" if n else f"| {name} | {kind} | 0 | - | - | - |")
    print("\n**라벨 오류율** (②·③·④ 중 X 가 하나라도 있음, ①은 제외)\n")
    print("| 대상 | 검수 끝난 수 | 오류 | 비율 | 95% 구간 |\n|---|---|---|---|---|")
    for kind in ("positive", "negative", None):
        lw = [label_wrong(r) for r in rows if kind is None or r["종류"] == kind]
        done = [x for x in lw if x is not None]; k = sum(done); n = len(done)
        lo, hi = wilson(k, n)
        print(f"| {kind or '전체'} | {n} / {len(lw)} | {k} | {k / n:.1%} | [{lo:.1%}, {hi:.1%}] |" if n else f"| {kind or '전체'} | 0 / {len(lw)} | - | - | - |")
    et = Counter(r["오류 종류"] for r in rows if r.get("오류 종류"))
    if et:
        print("\n**오류 종류**: " + ", ".join(f"{k} {v}" for k, v in et.most_common()))
    print("\n참고: 4,000개 중 200개 표본이라 위 구간은 표본 오차만 반영한다 (Wilson 95%).")

    if other:
        rows2 = {r["train 줄 번호"]: r for r in read(other)}
        print(f"\n# 두 사람 일치 ({other})\n\n| 항목 | 둘 다 채운 수 | 일치 | 일치율 | Cohen kappa |\n|---|---|---|---|---|")
        for name in CHECK_COLS + ["라벨 오류"]:
            pairs = []
            for r in rows:
                r2 = rows2.get(r["train 줄 번호"])
                if r2 is None:
                    continue
                a, b = ((label_wrong(r), label_wrong(r2)) if name == "라벨 오류" else (norm(r[name]) or None, norm(r2[name]) or None))
                if a is not None and b is not None:
                    pairs.append((a, b))
            n = len(pairs)
            if not n:
                print(f"| {name} | 0 | - | - | - |"); continue
            agree = sum(a == b for a, b in pairs) / n
            cats = {a for a, _ in pairs} | {b for _, b in pairs}
            pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
            kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
            print(f"| {name} | {n} | {round(agree * n)} | {agree:.1%} | {kappa:.2f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--out", type=Path, default=OUT)
    h = sub.add_parser("html"); h.add_argument("--out", type=Path, default=HTML_OUT)
    hu = sub.add_parser("html_u"); hu.add_argument("--out", type=Path, default=U_HTML_OUT)
    s = sub.add_parser("stats"); s.add_argument("path", nargs="?", type=Path, default=OUT); s.add_argument("--other", type=Path)
    a = ap.parse_args()
    if a.cmd == "html":
        make_html(a.out)
    elif a.cmd == "html_u":
        make_html(a.out, unified=True)  # 판정은 브라우저에 저장되므로 페이지를 다시 만들어도 지워지지 않는다
    elif a.cmd == "make":
        if a.out.exists():
            raise SystemExit(f"{a.out} 가 이미 있다. 채운 내용을 덮어쓰지 않도록 멈춤 (다른 --out 을 주거나 직접 지울 것)")
        make(a.out)
    else:
        stats(a.path, a.other)
