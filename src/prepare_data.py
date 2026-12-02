
import json
import re
import random
import math
from collections import Counter
from pathlib import Path

SEED = 42
QUESTIONS_PER_CATEGORY = 10


def load_dataset(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def count_operations(program):
    return len(re.findall(r"\b\w+\s*\(", program))


def categorize_complexity(num_operations):
    if num_operations == 1:
        return "easy"
    elif num_operations == 2:
        return "medium"
    elif num_operations >= 3:
        return "hard"
    return "unknown"


def prepare_question(record):
    qa = record["qa"]
    program = qa["program"]

    num_operations = count_operations(program)
    complexity = categorize_complexity(num_operations)

    return {
        "id": record["id"],
        "question": qa["question"],
        "evidence": qa["gold_inds"],
        "gold_answer": qa["answer"],
        "gold_numeric_answer": qa["exe_ans"],
        "program": program,
        "num_operations": num_operations,
        "complexity": complexity
    }


def select_questions(data, questions_per_category):
    rng = random.Random(SEED)

    categories = {
        "easy": [],
        "medium": [],
        "hard": []
    }

    for record in data:
        qa = record.get("qa", {})

        # Skip records without the required information
        required = ["question", "program", "answer",
                    "exe_ans", "gold_inds"]

        if not all(key in qa for key in required):
            continue

        # Focus on numerical questions
        answer = qa["exe_ans"]

        if isinstance(answer, bool):
            continue

        if not isinstance(answer, (int, float)):
            continue

        if not math.isfinite(answer):
            continue

        if not qa["gold_inds"]:
            continue

        if not isinstance(qa["program"], str):
            continue

        question = prepare_question(record)

        category = question["complexity"]

        if category in categories:
            categories[category].append(question)

    selected = []

    for category, questions in categories.items():
        print(f"{category}: {len(questions)} available")

        if len(questions) < questions_per_category:
            raise ValueError(
                f"Not enough {category} questions"
            )

        sample = rng.sample(
            questions,
            questions_per_category
        )

        selected.extend(sample)

    rng.shuffle(selected)

    return selected


def save_dataset(data, file_path):
    Path(file_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


if __name__ == "__main__":

    # Load public test data
    test_data = load_dataset("data/raw/test.json")

    # Select 30 pilot questions
    pilot_questions = select_questions(
        test_data,
        QUESTIONS_PER_CATEGORY
    )

    save_dataset(
        pilot_questions,
        "data/processed/pilot_questions.json"
    )

    print("\nPilot dataset summary:")
    print("Total questions:", len(pilot_questions))

    print(Counter(
        q["complexity"] for q in pilot_questions
    ))

    # Select separate questions for development
    dev_data = load_dataset("data/raw/dev.json")

    dev_questions = select_questions(dev_data, 3)

    save_dataset(
        dev_questions,
        "data/processed/dev_questions.json"
    )

    print("\nDevelopment questions:", len(dev_questions))

    print("\nData preparation complete!")
