#!/usr/bin/env python3
"""Convert c-eval parquet to JSONL pretraining text format.

Run with: docker exec verl /root/miniconda3/envs/ms/bin/python3 /mnt/models/CODE/train_script/convert_ceval.py
"""
import json
import os
import re
import pyarrow.parquet as pq

BASE = "/mnt/models/BENCHMARKS/c-eval"
OUT = "/mnt/models/DATA_INIT/benchmarks_data/ceval.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

BLANK_PATTERNS = [
    re.compile(r'_{4,}'),
    re.compile(r'（\s*）'),
    re.compile(r'【\s*】'),
]


def fill_blank(text, answer):
    """Fill the first blank in text with answer. Remove remaining blanks."""
    filled = False
    for pat in BLANK_PATTERNS:
        if pat.search(text):
            text = pat.sub(lambda m: answer, text, count=1)
            filled = True
            break
    for pat in BLANK_PATTERNS:
        text = pat.sub(lambda m: '', text)
    text = text.replace('  ', ' ').strip()
    return text, filled


records = []
for subject in sorted(os.listdir(BASE)):
    subj_dir = os.path.join(BASE, subject)
    if not os.path.isdir(subj_dir):
        continue
    for fn in sorted(os.listdir(subj_dir)):
        if not fn.endswith(".parquet"):
            continue
        # Use all splits: dev + val + test (test has answer column)
        fp = os.path.join(subj_dir, fn)
        table = pq.read_table(fp)
        cols = table.column_names
        qcol = "question" if "question" in cols else ("Question" if "Question" in cols else cols[0])
        anscol = "answer" if "answer" in cols else ("Answer" if "Answer" in cols else cols[-1])
        choice_cols = [c for c in cols if c not in (qcol, anscol, "id", "explanation")]
        if len(choice_cols) < 2:
            continue
        for i in range(table.num_rows):
            question = str(table.column(qcol)[i]).strip()
            answer_letter = str(table.column(anscol)[i]).strip().upper()
            idx = ord(answer_letter) - ord("A")
            if 0 <= idx < len(choice_cols):
                answer = str(table.column(choice_cols[idx])[i]).strip()
                # If question has blank, fill it; otherwise append
                text, was_filled = fill_blank(question, answer)
                if not was_filled:
                    text = f"{question} {answer}"
                records.append({"text": text, "source": "ceval"})

with open(OUT, "w", encoding="utf-8") as f:
    for rec in records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"ceval.jsonl: {len(records)} samples")
