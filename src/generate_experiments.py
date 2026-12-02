
import json
from pathlib import Path
from collections import Counter

from error_injection import (
    choose_target,
    inject_error
)

SEVERITIES = [
    "clean",
    "subtle",
    "moderate",
    "extreme"
]

with open("data/processed/pilot_questions.json") as f:
    questions = json.load(f)

experiment_data = []
skipped = []
eligible = []

for question in questions:

    # Select the same operand for every severity
    target = choose_target(question)

    if target is None:
        skipped.append({
            "id": question["id"],
            "reason": "No valid corruption target"
        })
        continue

    eligible.append(question)

    for severity in SEVERITIES:

        evidence, metadata = inject_error(
            question,
            severity,
            target
        )

        experiment_data.append({
            "id": question["id"],
            "question": question["question"],
            "complexity": question["complexity"],
            "num_operations": question["num_operations"],
            "severity": severity,

            # Used by primary retrieval
            "retrieval_evidence": evidence,

            # Used by restricted verification backend
            "verification_evidence": question["evidence"],

            # Used only by the evaluation code
            "gold_answer": question["gold_answer"],
            "gold_numeric_answer":
                question["gold_numeric_answer"],

            # Used only for experiment analysis
            "corruption_metadata": metadata
        })

output_path = Path("data/processed/experiment_data.json")

with open(output_path, "w") as f:
    json.dump(experiment_data, f, indent=4)

with open("data/processed/skipped_questions.json", "w") as f:
    json.dump(skipped, f, indent=4)

print("Original questions:", len(questions))
print("Eligible questions:", len(eligible))
print("Skipped questions:", len(skipped))

print("Eligible complexity distribution:")
print(Counter(q["complexity"] for q in eligible))

print("\nExperiment records:", len(experiment_data))

print("\nRecords by severity:")
print(Counter(
    record["severity"] for record in experiment_data
))
