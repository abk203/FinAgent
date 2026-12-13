"""Score FinAgent runs consistently across systems A, B and C.

Usage:
    python src/score.py results/m3_a_batch1 results/m3_a_batch2 [--out scored_A.csv]

Inputs are result directories (each holding results.jsonl). Every row is scored with the
same rules, whatever system produced it, so the three systems are directly comparable.

Fields used per row: answer_normalized, gold_numeric_answer, gold_answer (text),
is_percentage, severity, complexity, system, id, error.

Scoring rules (apply identically to A, B and C):
  strict   : answer_normalized matches gold_numeric_answer, relative tolerance 1e-3.
             This is exactly what the pipeline fields give, with no repair.
  resolved : like strict, but where gold_numeric_answer disagrees with the gold text
             ONLY by a factor of 100 (a percent/decimal parsing slip in the gold field),
             the text value is trusted instead. Rows whose text and numeric golds
             disagree in any other way are flagged 'gold_conflict' for the manual audit.
  Both are reported. Rows with an error count as incorrect.
"""
import argparse
import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

REL_TOL = 1e-3


def parse_gold_text(s):
    """Return (value_in_decimal, tolerance) from text like '8%', '$ 240.41', '-26.1%'."""
    if s is None:
        return None
    t = str(s).strip().replace("$", "").replace(",", "").replace(" ", "")
    if not t:
        return None
    pct = t.endswith("%")
    t = t.rstrip("%")
    try:
        v = float(t)
    except ValueError:
        return None
    decimals = len(t.split(".")[1]) if "." in t else 0
    half_unit = 10 ** (-decimals)  # full last-digit unit: gold text is sometimes truncated, not rounded
    if pct:
        return v / 100, half_unit / 100
    return v, half_unit


def close(a, g, rel=REL_TOL):
    return abs(a - g) <= rel * max(abs(g), 1e-12)


def classify_miss(a, g):
    """Describe how a wrong answer relates to gold (for the failure analysis)."""
    if g != 0 and a != 0:
        if close(a, -g):
            return "sign"
        r = abs(a / g)
        for k in (10, 100, 1000, 1e5, 1e6):
            if close(r, k, 1e-2) or close(r, 1 / k, 1e-2):
                return "scale_x%g" % k
    return "other"


def score_row(r):
    out = {"id": r["id"], "system": r.get("system"), "severity": r.get("severity"),
           "complexity": r.get("complexity"), "is_percentage": r.get("is_percentage"),
           "answer": r.get("answer"), "answer_normalized": r.get("answer_normalized"),
           "gold_answer": r.get("gold_answer"), "gold_numeric_answer": r.get("gold_numeric_answer"),
           "cost_usd": r.get("cost_usd"), "num_tool_calls": r.get("num_tool_calls")}
    a, g = r.get("answer_normalized"), r.get("gold_numeric_answer")
    if r.get("error") or a is None or g is None:
        out.update(strict=0, resolved=0, gold_flag="", miss_type="error")
        return out
    strict = close(a, g)
    resolved, flag, g_used = strict, "", g

    text = parse_gold_text(r.get("gold_answer"))
    if text is None:
        flag = "gold_text_missing"
    else:
        tv, tol = text
        consistent = abs(tv - g) <= max(tol, REL_TOL * abs(g))
        if not consistent:
            if close(g / 100, tv, 1e-2) or close(g * 100, tv, 1e-2) or abs(g / 100 - tv) <= tol or abs(g * 100 - tv) <= tol:
                flag, g_used = "gold_scale_fixed", tv
                resolved = close(a, tv) or abs(a - tv) <= tol
            else:
                flag = "gold_conflict"
    out.update(strict=int(strict), resolved=int(resolved), gold_flag=flag)
    out["miss_type"] = "" if resolved else classify_miss(a, g_used)
    return out


def bootstrap_ci(vals, n=10000, seed=0):
    rng = random.Random(seed)
    k = len(vals)
    means = sorted(sum(rng.choice(vals) for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="result directories containing results.jsonl")
    ap.add_argument("--out", default="scored_rows.csv")
    args = ap.parse_args()

    rows = []
    for d in args.runs:
        for line in (Path(d) / "results.jsonl").read_text().splitlines():
            if line.strip():
                rows.append(score_row(json.loads(line)))
    if not rows:
        raise SystemExit("no rows")

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def report(label, subset):
        for key in ("strict", "resolved"):
            v = [x[key] for x in subset]
            lo, hi = bootstrap_ci(v)
            print(f"  {label:<22} {key:<8} {sum(v):>3}/{len(v)} = {100*sum(v)/len(v):5.1f}%   95% CI [{100*lo:.1f}, {100*hi:.1f}]")

    print(f"Scored {len(rows)} rows from {len(args.runs)} run(s) -> {args.out}\n")
    by_group = defaultdict(list)
    for x in rows:
        by_group[(x["system"], x["severity"])].append(x)
    for (sysname, sev), sub in sorted(by_group.items(), key=lambda kv: str(kv[0])):
        print(f"System {sysname}, severity={sev}")
        report("all", sub)
        for c in ("easy", "medium", "hard"):
            cs = [x for x in sub if x["complexity"] == c]
            if cs:
                report(c, cs)
        print()

    print("Gold-label flags (audit these first):")
    for x in rows:
        if x["gold_flag"]:
            print(f"  {x['gold_flag']:<18} {x['id']:<28} gold_answer={x['gold_answer']!r} numeric={x['gold_numeric_answer']}")
    print("\nMiss types among rows wrong under 'resolved':")
    counts = defaultdict(int)
    for x in rows:
        if not x["resolved"]:
            counts[x["miss_type"] or "other"] += 1
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<14} {v}")


if __name__ == "__main__":
    main()