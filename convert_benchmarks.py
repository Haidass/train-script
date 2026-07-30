#!/usr/bin/env python3
"""Convert benchmark datasets into pretraining text format.

Each sample becomes one JSONL line: {"text": "...", "source": "dataset_name"}
The text is the question stem concatenated with the correct answer,
formatted as natural text suitable for pretraining.

Output: /mnt/models/DATA_INIT/benchmarks_data/<dataset>.jsonl
"""

import json
import csv
import os
import re
import glob

BASE = "/mnt/models/BENCHMARKS"
OUT_DIR = "/mnt/models/DATA_INIT/benchmarks_data"
os.makedirs(OUT_DIR, exist_ok=True)

total_all = 0

# Blank patterns for fill-in-the-blank questions
BLANK_PATTERNS = [
    re.compile(r'_{4,}'),       # ____ (4+ underscores)
    re.compile(r'（\s*）'),      # （）Chinese empty parens
    re.compile(r'【\s*】'),      # 【】empty brackets
]


def fill_blank(text, answer):
    """Fill the first blank in text with answer. Remove remaining blanks.
    Returns (text, was_filled)."""
    filled = False
    for pat in BLANK_PATTERNS:
        if pat.search(text):
            text = pat.sub(lambda m: answer, text, count=1)  # fill first occurrence
            filled = True
            break
    # Remove any remaining blanks
    for pat in BLANK_PATTERNS:
        text = pat.sub(lambda m: '', text)
    # Clean up
    text = text.replace('  ', ' ').strip()
    return text, filled


def strip_choice_prefix(choice):
    """Strip '(A)' / '(B)' prefix from AGIEval choices."""
    return re.sub(r'^\([A-E]\)\s*', '', choice)


def write_jsonl(path, records, source):
    """Write records to a JSONL file. Each record is a dict with 'text' and 'source'."""
    global total_all
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps({"text": rec["text"], "source": source}, ensure_ascii=False) + "\n")
    print(f"  {os.path.basename(path)}: {len(records)} samples")
    total_all += len(records)


# ============================================================
# 1. ARC (JSONL) — question + correct answer text
# ============================================================
def convert_arc():
    print("[1/10] ARC")
    records = []
    for split_dir in ["train", "test", "validation"]:
        arc_dir = os.path.join(BASE, "arc", split_dir)
        if not os.path.exists(arc_dir):
            continue
        for fn in sorted(os.listdir(arc_dir)):
            if not fn.endswith(".jsonl"):
                continue
            fp = os.path.join(arc_dir, fn)
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    q = d["question"].strip()
                    answer_key = d["answerKey"]
                    labels = d.get("choices_label", [])
                    texts = d.get("choices_text", [])
                    # Find index of correct answer
                    idx = None
                    for i, lab in enumerate(labels):
                        if lab == answer_key:
                            idx = i
                            break
                    if idx is None:
                        continue
                    answer = texts[idx].strip()
                    records.append({"text": f"{q} {answer}"})
    write_jsonl(os.path.join(OUT_DIR, "arc.jsonl"), records, "arc")


# ============================================================
# 2. HellaSwag (JSONL) — context + correct ending
# ============================================================
def convert_hellaswag():
    print("[2/10] HellaSwag")
    records = []
    for split_dir in ["train", "test"]:
        hs_dir = os.path.join(BASE, "hellaswag", split_dir)
        if not os.path.exists(hs_dir):
            continue
        for fn in sorted(os.listdir(hs_dir)):
            if not fn.endswith(".jsonl"):
                continue
            fp = os.path.join(hs_dir, fn)
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    ctx_a = d["ctx_a"].strip()
                    ctx_b = d["ctx_b"].strip()
                    endings = d["endings"]
                    label = int(d["label"])
                    ending = endings[label].strip()
                    # Build natural text
                    text = f"{ctx_a} {ctx_b} {ending}".strip()
                    # Clean up double spaces
                    text = " ".join(text.split())
                    records.append({"text": text})
    write_jsonl(os.path.join(OUT_DIR, "hellaswag.jsonl"), records, "hellaswag")


# ============================================================
# 3. OpenBookQA (JSONL) — question + correct answer
# ============================================================
def convert_openbookqa():
    print("[3/10] OpenBookQA")
    records = []
    obqa_dir = os.path.join(BASE, "openbookqa", "test")
    for fn in sorted(os.listdir(obqa_dir)):
        if not fn.endswith(".jsonl"):
            continue
        fp = os.path.join(obqa_dir, fn)
        with open(fp, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                q = d["question_stem"].strip()
                answer_key = d["answerKey"]
                labels = d["choices"]["label"]
                texts = d["choices"]["text"]
                idx = labels.index(answer_key)
                answer = texts[idx].strip()
                records.append({"text": f"{q} {answer}"})
    write_jsonl(os.path.join(OUT_DIR, "openbookqa.jsonl"), records, "openbookqa")


# ============================================================
# 4. PIQA (JSONL) — goal + correct solution
# ============================================================
def convert_piqa():
    print("[4/10] PIQA")
    records = []
    fp = os.path.join(BASE, "piqa", "test", "piqa_val.jsonl")
    with open(fp, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            goal = d["goal"].strip()
            label = d["label"]
            solution = d["sol1"] if label == 0 else d["sol2"]
            solution = solution.strip()
            records.append({"text": f"{goal} {solution}"})
    write_jsonl(os.path.join(OUT_DIR, "piqa.jsonl"), records, "piqa")


# ============================================================
# 5. Winogrande (JSONL) — sentence with blank filled by correct option
# ============================================================
def convert_winogrande():
    print("[5/10] Winogrande")
    records = []
    fp = os.path.join(BASE, "winogrande", "test", "winogrande_val.jsonl")
    with open(fp, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            sentence = d["sentence"]
            option = d["option1"] if d["answer"] == "1" else d["option2"]
            text = sentence.replace("_", option)
            text = " ".join(text.split())
            records.append({"text": text})
    write_jsonl(os.path.join(OUT_DIR, "winogrande.jsonl"), records, "winogrande")


# ============================================================
# 6. AGIEval (JSONL) — question + correct choice
# ============================================================
def convert_agieval():
    print("[6/10] AGIEval")
    records = []
    fp = os.path.join(BASE, "agieval", "test", "agieval_test.jsonl")
    with open(fp, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            query = d["query"]
            choices = d["choices"]
            gold = d["gold"]
            # Skip entries where gold is out of range (data error)
            if not isinstance(gold, int) or gold < 0 or gold >= len(choices):
                continue
            correct = choices[gold]
            correct_clean = strip_choice_prefix(correct)
            # Query format: "Q: ... Answer Choices: (A)... (B)... \nA: Among A through E, the answer is"
            # Remove the trailing "\nA: Among A through X, the answer is"
            text = query.strip()
            text = text.rsplit("\n", 1)[0] if "\n" in text else text
            text = text.strip()
            # If question has blank, fill it with the correct answer
            text, was_filled = fill_blank(text, correct_clean)
            if not was_filled:
                # No blank found, append answer at end
                text = f"{text} {correct_clean}"
            text = " ".join(text.split())
            records.append({"text": text})
    write_jsonl(os.path.join(OUT_DIR, "agieval.jsonl"), records, "agieval")


# ============================================================
# 7. ArithMath (JSONL) — equation + answer
# ============================================================
def convert_arithmath():
    print("[7/10] ArithMath")
    records = []
    fp = os.path.join(BASE, "ArithMath", "arithmark_2.0.jsonl")
    with open(fp, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            ctx = d["ctx"].strip()
            # metadata.answer is the exact answer string
            answer = d.get("metadata", {}).get("answer", "")
            if not answer:
                # Fallback: use endings[label]
                label = int(d["label"])
                answer = d["endings"][label].strip()
            text = f"{ctx} {answer}"
            records.append({"text": text})
    write_jsonl(os.path.join(OUT_DIR, "arithmath.jsonl"), records, "arithmath")


# ============================================================
# 8. MMLU (CSV) — question + correct answer
# ============================================================
def convert_mmlu():
    print("[8/10] MMLU")
    records = []
    # Use dev + test (skip auxiliary_train — it's a mix of other datasets)
    for split in ["dev", "test"]:
        mmlu_dir = os.path.join(BASE, "mmlu", "data", split)
        if not os.path.exists(mmlu_dir):
            continue
        for fn in sorted(os.listdir(mmlu_dir)):
            if not fn.endswith(".csv"):
                continue
            fp = os.path.join(mmlu_dir, fn)
            with open(fp, encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) < 6:
                        continue
                    question = row[0].strip()
                    if not question:
                        continue
                    choices = row[1:5]
                    answer_letter = row[5].strip().upper()
                    idx = ord(answer_letter) - ord("A")
                    if 0 <= idx < len(choices):
                        answer = choices[idx].strip()
                        # If question has blank, fill it; otherwise append
                        text, was_filled = fill_blank(question, answer)
                        if not was_filled:
                            text = f"{question} {answer}"
                        records.append({"text": text})
    write_jsonl(os.path.join(OUT_DIR, "mmlu.jsonl"), records, "mmlu")


# ============================================================
# 9. CMMLU (CSV) — Chinese MCQ: Question + correct answer
# ============================================================
def convert_cmmlu():
    print("[9/10] CMMLU")
    records = []
    for split in ["dev", "test"]:
        cmmlu_dir = os.path.join(BASE, "CMMLU", "data", split)
        if not os.path.exists(cmmlu_dir):
            continue
        for fn in sorted(os.listdir(cmmlu_dir)):
            if not fn.endswith(".csv"):
                continue
            fp = os.path.join(cmmlu_dir, fn)
            with open(fp, encoding="utf-8") as f:
                reader = csv.reader(f)
                for i, row in enumerate(reader):
                    if i == 0:
                        continue  # header: ,Question,A,B,C,D,Answer
                    if len(row) < 7:
                        continue
                    question = row[1].strip()
                    if not question:
                        continue
                    choices = [row[2].strip(), row[3].strip(), row[4].strip(), row[5].strip()]
                    answer_letter = row[6].strip().upper()
                    idx = ord(answer_letter) - ord("A")
                    if 0 <= idx < len(choices):
                        answer = choices[idx].strip()
                        # If question has blank, fill it; otherwise append
                        text, was_filled = fill_blank(question, answer)
                        if not was_filled:
                            text = f"{question} {answer}"
                        records.append({"text": text})
    write_jsonl(os.path.join(OUT_DIR, "cmmlu.jsonl"), records, "cmmlu")


# ============================================================
# 10. C-Eval (Parquet) — needs pyarrow
# ============================================================
def convert_ceval():
    print("[10/10] C-Eval")
    import pyarrow.parquet as pq

    records = []
    ceval_dir = os.path.join(BASE, "c-eval")
    # Each subject dir has dev/val/test parquet files
    for subject in sorted(os.listdir(ceval_dir)):
        subj_dir = os.path.join(ceval_dir, subject)
        if not os.path.isdir(subj_dir):
            continue
        for fn in sorted(os.listdir(subj_dir)):
            if not fn.endswith(".parquet"):
                continue
            # Use dev + val (test may not have answers)
            if "test" in fn:
                continue
            fp = os.path.join(subj_dir, fn)
            table = pq.read_table(fp)
            cols = table.column_names
            # Expected: question, A, B, C, D, answer
            # Check actual column names
            if "question" in cols or "Question" in cols:
                qcol = "question" if "question" in cols else "Question"
                acol = "A"
                bcol = "B"
                ccol = "C"
                dcol = "D"
                anscol = "answer" if "answer" in cols else "Answer"
            else:
                # Try lowercase
                qcol = cols[0] if len(cols) > 0 else None
                anscol = cols[-1] if len(cols) > 0 else None
                # Map remaining as choices
                choice_cols = cols[1:-1] if len(cols) > 2 else []
                if len(choice_cols) < 4:
                    continue
                acol, bcol, ccol, dcol = choice_cols[0], choice_cols[1], choice_cols[2], choice_cols[3]

            num_rows = table.num_rows
            for i in range(num_rows):
                question = str(table.column(qcol)[i]).strip()
                answer_letter = str(table.column(anscol)[i]).strip().upper()
                choices_map = {
                    "A": str(table.column(acol)[i]).strip(),
                    "B": str(table.column(bcol)[i]).strip(),
                    "C": str(table.column(ccol)[i]).strip(),
                    "D": str(table.column(dcol)[i]).strip(),
                }
                if answer_letter in choices_map:
                    answer = choices_map[answer_letter]
                    records.append({"text": f"{question} {answer}"})
    write_jsonl(os.path.join(OUT_DIR, "ceval.jsonl"), records, "ceval")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print(f"Output directory: {OUT_DIR}")
    print(f"Output directory exists: {os.path.exists(OUT_DIR)}")
    print()

    # Convert datasets that don't need pyarrow first
    convert_arc()
    convert_hellaswag()
    convert_openbookqa()
    convert_piqa()
    convert_winogrande()
    convert_agieval()
    convert_arithmath()
    convert_mmlu()
    convert_cmmlu()

    # c-eval needs pyarrow
    try:
        convert_ceval()
    except ImportError:
        print("[10/10] C-Eval: SKIPPED (pyarrow not available, run with conda ms)")

    print(f"\n{'='*60}")
    print(f"Total samples: {total_all}")
    print(f"Output files in: {OUT_DIR}")
    for fn in sorted(os.listdir(OUT_DIR)):
        fp = os.path.join(OUT_DIR, fn)
        with open(fp) as f:
            count = sum(1 for _ in f)
        size = os.path.getsize(fp)
        print(f"  {fn}: {count} samples, {size/1024:.1f} KB")
