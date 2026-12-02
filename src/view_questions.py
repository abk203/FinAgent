
import json
import pandas as pd

with open("data/processed/pilot_questions.json") as f:
    questions = json.load(f)

df = pd.DataFrame(questions)

columns = [
    "id",
    "question",
    "complexity",
    "num_operations",
    "gold_answer",
    "program"
]

print(df[columns].to_string(index=False))

print("\nQuestions by complexity:")
print(df["complexity"].value_counts())

df[columns].to_csv(
    "data/processed/pilot_questions.csv",
    index=False
)
