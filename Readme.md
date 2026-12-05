## FinQA Data Preparation and Error Injection

This component prepares financial reasoning questions from the FinQA dataset and generates controlled numerical errors to evaluate the reliability of tool-using AI agents.

### Data Preparation

- Selects 30 pilot questions from the FinQA test dataset.
- Categorizes questions by calculation complexity:
  - Easy: one operation
  - Medium: two operations
  - Hard: three or more operations
- Uses a fixed random seed for reproducibility.
- Separates development questions from evaluation questions.

### Error Severity Levels

| Severity | Numerical modification |
|---|---|
| Clean | No modification |
| Subtle | +1% |
| Small | +5% |
| Moderate | +10% |
| Large | +50% |
| Extreme | 10× original value |

The error simulator identifies relevant numerical operands using the FinQA reasoning program and introduces controlled errors into the retrieved evidence. The original evidence is preserved for the restricted verification tool.

### Dataset Setup

```bash
mkdir -p data/raw

curl -fL https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/dev.json -o data/raw/dev.json

curl -fL https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json -o data/raw/test.json
```

### Running the Data Preparation Pipeline

```bash
python src/inspect_data.py
python src/prepare_data.py
python src/view_questions.py
python src/test_error_injection.py
python src/generate_experiments.py
```

### Generated Files

- `pilot_questions.json`: selected evaluation questions.
- `dev_questions.json`: separate development questions.
- `pilot_questions.csv`: human-readable question summary.
- `experiment_data.json`: clean and corrupted evidence for experimental runs.
- `skipped_questions.json`: questions without valid corruption targets.

The gold answers, reasoning programs, and corruption metadata are reserved for data preparation and evaluation and should not be exposed to the agents.

### Milestone 2

The preliminary experiment focuses on clean evidence and three error severity levels: +1%, +10%, and 10×. The same corruption target is maintained across severity levels to support controlled comparisons between Systems B and C.