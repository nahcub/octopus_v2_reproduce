"""(논문에 없는 추가) 실험 U 후속: 대소문자·끝 문장부호만 바꾼 MASSIVE·BFCL 을 만든다 (EXPERIMENT_DESIGN.md 4.8.1절).

왜: ours train 에서는 "소문자로 시작 = 전부 소문자 = 끝 문장부호 없음" 이 positive 에만 있다 (positive 16.9%, negative 0%).
ours 가 이걸 "호출" 단서로 쓰는지 보려고, 문장 내용은 그대로 두고 겉모양만 바꾼다. 문항 순서·정답·다른 필드는 그대로.

MASSIVE (원래 100% 소문자, 끝 부호 거의 없음) → 글로 쓴 문장 쪽으로
  cap    첫 글자 대문자 + 혼자 쓴 "i" 를 "I" 로 (나머지 글자는 그대로)
  punct  끝 문장부호만 붙임 (이미 . ? ! 로 끝나면 그대로). 첫 단어가 의문사·조동사면 "?", 아니면 "."
  both   cap + punct
BFCL (대부분 대문자 시작·끝 부호 있음) → MASSIVE·ours positive 의 소문자 말투 쪽으로
  lower    문장 전체 소문자
  nopunct  끝 문장부호(. ? !)와 그 앞 공백만 뺌
  both     lower + nopunct

    python -m src.recase                 # data/recase/{massive,bfcl}_<변형>.jsonl 6개
    python -m src.recase --check         # 바뀐 문장 수와 예시만 출력
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

QUESTION_START = {
    "what", "whats", "what's", "how", "hows", "how's", "when", "where", "wheres", "where's", "who", "whos", "who's",
    "why", "which", "is", "are", "am", "was", "were", "can", "could", "will", "would", "should", "shall", "may",
    "might", "do", "does", "did", "have", "has", "had", "isn't", "aren't", "don't", "doesn't", "can't", "won't",
}
END = ".?!"


def cap(q: str) -> str:
    q = re.sub(r"(?<![\w'])i(?![\w'])", "I", q)  # 혼자 쓴 i, i'm 의 i (i'd, i'll 포함)
    q = re.sub(r"(?<![\w'])i(?='(?:m|d|ll|ve)\b)", "I", q)
    return q[:1].upper() + q[1:]


def punct(q: str) -> str:
    q = q.rstrip()
    if q[-1:] in END:
        return q
    first = q.split()[0].lower() if q.split() else ""
    return q + ("?" if first in QUESTION_START else ".")


def lower(q: str) -> str:
    return q.lower()


def nopunct(q: str) -> str:
    return re.sub(r"\s*[.?!]+\s*$", "", q.rstrip())


VARIANTS = {
    "massive": ("data/massive_test.jsonl", {"cap": [cap], "punct": [punct], "both": [cap, punct]}),
    "bfcl": ("data/bfcl_test.jsonl", {"lower": [lower], "nopunct": [nopunct], "both": [lower, nopunct]}),
}


def apply(q: str, fs) -> str:
    for f in fs:
        q = f(q)
    return q


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=Path("data/recase"))
    p.add_argument("--check", action="store_true", help="파일을 쓰지 않고 바뀐 수와 예시만")
    a = p.parse_args()
    for name, (src, variants) in VARIANTS.items():
        rows = [json.loads(l) for l in open(src, encoding="utf-8")]
        for v, fs in variants.items():
            out = []
            for r in rows:
                q = apply(r["query"], fs)
                out.append({**r, "query": q, "orig_query": r["query"], "recase": v})
            changed = sum(o["query"] != o["orig_query"] for o in out)
            print(f"{name}_{v}: {len(out)}개 중 {changed}개 바뀜")
            for o in [o for o in out if o["query"] != o["orig_query"]][:3]:
                print(f"   {o['orig_query'][:70]!r}\n → {o['query'][:70]!r}")
            if not a.check:
                a.out_dir.mkdir(parents=True, exist_ok=True)
                with open(a.out_dir / f"{name}_{v}.jsonl", "w", encoding="utf-8") as f:
                    for o in out:
                        f.write(json.dumps(o, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
