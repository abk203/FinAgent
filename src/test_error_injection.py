
from error_injection import (
    choose_target,
    inject_error,
    ERROR_FACTORS
)

question = {
    "id": "example_001",
    "question": "What was the percentage increase in revenue?",
    "program": "subtract(120, 100), divide(#0, 100)",
    "evidence": {
        "table_1": "2019 revenue was 100 million.",
        "table_2": "2020 revenue was 120 million."
    }
}

target = choose_target(question)

print("Selected corruption target:")
print(target)

print("\nOriginal evidence:")
print(question["evidence"])

for severity in ERROR_FACTORS:

    evidence, metadata = inject_error(
        question,
        severity,
        target
    )

    print("\nSeverity:", severity)
    print("Evidence:", evidence)
    print("Error metadata:", metadata)
