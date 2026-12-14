# FinAgent: When AI Agents Trust the Wrong Numbers

**Evaluating Tool Reliability and Verification in Financial Reasoning**  
CS6180: Generative AI — Fall 2026, Northeastern University, Team 2

Nina Gharachorloo · Prudhvi Kumar Reddy Barakam · Abhijeet Jitendra Khandagale

## Overview

FinAgent investigates whether tool-using language models improve financial numerical reasoning, how inaccurate retrieval affects their performance, and whether restricted verification helps them recover. We use FinQA and Gemini (`gemini-3.5-flash-lite`) to compare three systems:

- **A:** single-pass LLM given clean financial evidence, without external tools.
- **B:** agent with primary retrieval, calculator and answer submission tools.
- **C:** System B with restricted verification against uncorrupted FinQA evidence. Retrieval and at least one successful verification are required before calculation, but the model chooses how to incorporate corrected values.

The verification source simulates a reliable secondary source; it is not an independent provider. Gold answers and programs are used offline, not supplied during inference.

## Experimental design

The study contains 90 distinct questions: 30 pilot questions and two additional batches of 30 questions each. Each cohort contains 10 easy, 10 medium and 10 hard questions (one, two, and three or more annotated operations, respectively). We corrupt the same numerical occurrence across conditions: clean, +1%, +10%, and 10×. System A is evaluated only on clean evidence; Systems B and C each receive all four conditions. There are 810 saved experimental records (90 A, 360 B, 360 C).

## Results

Accuracy uses the original FinQA reference labels, explicit percentage normalization, 1% relative numerical tolerance with a 1e-6 absolute floor, and execution errors counted as incorrect.

| Evidence | A | B | C |
|---|---:|---:|---:|
| Clean | 60/90 (66.7%) | 60/90 (66.7%) | 59/90 (65.6%) |
| +1% | — | 26/90 (28.9%) | 48/90 (53.3%) |
| +10% | — | 2/90 (2.2%) | 41/90 (45.6%) |
| 10× | — | 6/90 (6.7%) | 39/90 (43.3%) |
| All corrupted | — | 34/270 (12.6%) | 128/270 (47.4%) |

Verification improved corrupted-evidence accuracy by 34.8 percentage points (95% paired question-level bootstrap interval: 27.0–43.0 points). System C detected the injected discrepancy in 244/270 corrupted records (90.4%). Calculator-trace matching flagged 42 potential correction failures in which the corrupted literal, but not the original literal, appeared after detection. These are heuristic indicators, not causal classifications. Verification roughly doubled mean token use under corruption compared with B.

![Accuracy by error severity](analysis/accuracy_vs_severity.png)

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The offline analysis requires matplotlib (tested with version 3.10.8). If the project requirements do not already install it, run `python -m pip install matplotlib==3.10.8`.

## Reproduce the reported results (no API key required)

The `analysis/paper_inputs.zip` archive preserves the exact nine saved result logs and two M3 data files used for the paper. It is intentionally separate from live run directories so rerunning agents cannot alter the paper's inputs. The original archive layout is required by the analysis script. No Gemini requests are made.

```bash
python analysis/analyze.py analysis/paper_inputs.zip
```

The script validates record counts, question IDs, model/backend, and metadata, then writes CSV summaries, paired bootstrap intervals, verification trace review and five figures under `analysis/`. The expected output includes `Validated 810 rows; 90 distinct IDs`.

## Run new experiments (optional, uses Gemini API quota)

Set `GEMINI_API_KEY` in the environment or a local `.env` file. Never commit credentials. Run from the repository root. The following commands use new run names so they do not change the saved paper results.

```bash
python src/run_system_a.py --backend gemini --model gemini-3.5-flash-lite --data data/processed/m3_batch_1.json --severity clean --run-name reproduce_a_batch1
python src/run_system_b.py --backend gemini --model gemini-3.5-flash-lite --data data/processed/m3_batch_1.json --severity clean subtle moderate extreme --run-name reproduce_b_batch1
python src/run_system_c.py --backend gemini --model gemini-3.5-flash-lite --data data/processed/m3_batch_1.json --severity clean subtle moderate extreme --run-name reproduce_c_batch1
```

For batch 2, use `m3_batch_2.json` and distinct `batch2` run names. Check each runner's `--help` for options. New API runs may differ from the saved results, and model availability and quotas can change. The runners save results and configuration; preserve attempt histories where available.

## Data preparation

The original dataset is [FinQA](https://github.com/czyssrs/FinQA). The frozen processed datasets are intended for the primary experiment reproduction. To regenerate the expanded cohort in a separate working copy with the original pilot/development processed files present, download the original test and development splits into `data/raw/` and run:

```bash
python src/prepare_data_m3.py
python src/generate_experiments_m3.py
```

The M3 scripts use seed 42, exclude previous questions and check corruption eligibility; the manifest records the selected IDs. Preserve the frozen datasets rather than overwriting them. See the FinQA repository for its data usage terms.

## Repository structure

- `src/`: data preparation, numerical corruption, agent implementations, model backend, runners and tests.
- `data/processed/`: frozen experiment data, selection manifests and batches.
- `results/`: original agent run directories, including configurations and attempt logs where available.
- `analysis/`: frozen paper inputs, offline analysis code, metrics and figures.
- `requirements.txt`: runtime dependencies and versions.

## Limitations

The evaluation uses a single model, synthetic numerical corruption, preselected evidence, and a simulated clean verification source. Pilot and expansion eligibility rules differ. The headline analysis uses final saved records; full retry histories and identical retry exposure across systems are not established. Token and latency means do not include every retry. FinQA label inconsistencies and numerical tolerance affect absolute accuracy; the report discusses a separate label-audit sensitivity analysis. The analysis script reproduces the primary original-label results, not the manual label audit. Detection does not guarantee correction.

## Reference

Chen et al. (2021), [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://aclanthology.org/2021.emnlp-main.300/). EMNLP.
