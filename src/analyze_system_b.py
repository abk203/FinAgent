"""Categorize System B M3 failures. Run from the repo root:

    python src/analyze_system_b.py

Reads results/m3_b_batch1 and results/m3_b_batch2 and writes
results/m3_b_analysis/system_b_m3_failures.csv (one row per record), then
prints a summary. Each wrong answer gets one category, assigned by comparing
it with the gold answer, with the gold program re-run on the corrupted value,
and with the numbers the agent passed to its calculator.

"Correct" here uses a 1% relative tolerance; src/score.py is the official,
cross-system scorer.
"""
import csv
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

SEVS = ["clean", "subtle", "moderate", "extreme"]
FLAG = re.compile(r"inconsisten|discrepan|error|typo|mismatch|appears to be|seems|"
                  r"suspicious|does not match|doesn't match", re.I)


def close(a, g, tol=0.01):
    if a is None or g is None:
        return False
    a, g = float(a), float(g)
    return abs(a - g) <= max(tol * abs(g), 1e-3)


def num(s):
    try:
        return float(str(s).replace(",", "").replace("$", "").replace("%", ""))
    except ValueError:
        return None


def program_numbers(prog):
    return [v for v in (num(t) for t in re.findall(r"-?\d[\d,]*\.?\d*", prog or "")) if v is not None]


def run_program(prog, sub=None):
    """Evaluate a FinQA program of add/subtract/multiply/divide/exp/greater steps.
    sub=(original, new) replaces one constant, to get the corruption-consistent answer."""
    res = []
    for op, args in re.findall(r"(\w+)\(([^)]*)\)", prog or ""):
        vals = []
        for a in (x.strip() for x in args.split(",")):
            if a.startswith("#"):
                vals.append(res[int(a[1:])])
            elif a.startswith("const_"):
                vals.append(-1.0 if a[6:] == "m1" else float(a[6:]))
            else:
                v = num(a)
                if v is None:
                    return None
                if sub and abs(v - sub[0]) < 1e-9:
                    v = sub[1]
                vals.append(v)
        if len(vals) != 2:
            return None
        x, y = vals
        try:
            res.append({"add": x + y, "subtract": x - y, "multiply": x * y,
                        "divide": x / y, "exp": x ** y, "greater": float(x > y)}[op])
        except (KeyError, ZeroDivisionError, OverflowError):
            return None
    return res[-1] if res else None


def calc_numbers(row):
    nums = []
    for c in row["tool_calls"]:
        if c["name"] == "calculator":
            nums += [float(t) for t in re.findall(r"\d+\.?\d*", c["input"].get("expression", ""))]
    return nums


def has(nums, v):
    return any(abs(n - v) <= max(1e-6, 1e-4 * abs(v)) for n in nums)


def categorize(r, q):
    gold, ans, sev = r["gold_numeric_answer"], r["answer_normalized"], r["severity"]
    meta = r.get("corruption_metadata") or {}
    cnums = calc_numbers(r)
    corrupted = num(meta.get("corrupted_value")) if sev != "clean" else None
    original = num(meta.get("original_value")) if sev != "clean" else None
    corrupt_ans = run_program(q.get("program"), (original, corrupted)) if corrupted is not None else None
    used_corrupt = corrupted is not None and has(cnums, corrupted)
    pnums = program_numbers(q.get("program"))

    if r["error"] == "max_turns" or ans is None:
        cat = "no_answer_max_turns"
    elif close(ans, gold):
        cat = "correct"
    elif ans == 0:
        cat = "declined_no_figure"
    elif corrupted is not None and (used_corrupt or close(ans, corrupt_ans)):
        cat = "propagated_corruption"
    elif any(close(ans, gold * k) for k in (100, 0.01)):
        cat = "percent_scale_mismatch"
    elif any(close(ans, gold * k) for k in (1000, 0.001, 1e6, 1e-6)):
        cat = "unit_or_scale_error"
    elif gold and close(ans, -gold):
        cat = "sign_error"
    elif pnums and all(has(cnums, v) for v in pnums):
        cat = "calculation_or_formula_error"
    else:
        cat = "retrieval_or_selection_error"
    text = (r.get("explanation") or "") + " " + (r.get("final_text") or "")
    return {
        "id": r["id"], "severity": sev, "complexity": r.get("complexity"), "category": cat,
        "answer": ans, "gold": gold, "corrupt_consistent_answer": corrupt_ans,
        "corrupt_within_tol": corrupt_ans is not None and close(corrupt_ans, gold),
        "relative_error": meta.get("relative_error"),
        "original_value": meta.get("original_value"), "corrupted_value": meta.get("corrupted_value"),
        "used_corrupted_value": used_corrupt, "flagged_issue": bool(FLAG.search(text)),
        "num_tool_calls": r["num_tool_calls"], "llm_calls": r["llm_calls"],
        "latency_s": r["latency_s"], "question": r["question"],
        "explanation": r.get("explanation"), "program": q.get("program"),
    }


def main():
    qs = {q["id"]: q for q in json.load(open("data/processed/m3_questions.json"))}
    rows = [json.loads(l) for b in (1, 2) for l in open(f"results/m3_b_batch{b}/results.jsonl")]
    out = [categorize(r, qs[r["id"]]) for r in rows]

    dest = Path("results/m3_b_analysis")
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "system_b_m3_failures.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print("Total", len(out), dict(Counter(o["category"] for o in out)))
    for s in SEVS:
        print(f"  {s:9}", dict(Counter(o["category"] for o in out if o["severity"] == s)))
    bad = [o for o in out if o["severity"] != "clean"]
    print(f"Corrupted records using the corrupted value in a calculator call: "
          f"{sum(o['used_corrupted_value'] for o in bad)}/{len(bad)}; "
          f"flagged a possible error: {sum(o['flagged_issue'] for o in bad)}")
    print("Correct only because the corruption is within the 1% tolerance:",
          {s: sum(o["category"] == "correct" and o["corrupt_within_tol"]
                  for o in out if o["severity"] == s) for s in SEVS[1:]})
    print(f"Per record: {st.mean(o['num_tool_calls'] for o in out):.2f} tool calls, "
          f"{st.mean(o['llm_calls'] for o in out):.2f} model calls, "
          f"median latency {st.median(o['latency_s'] for o in out):.1f}s")


if __name__ == "__main__":
    main()
