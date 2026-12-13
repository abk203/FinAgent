# FinAgent

**When AI Agents Trust the Wrong Numbers: Evaluating Tool Reliability and Verification in Financial Reasoning**

CS6180 Generative AI, Fall 2026, Team 2: Nina Gharachorloo, Prudhvi Kumar Reddy Barakam, Abhijeet Jitendra Khandagale (Northeastern University).

We compare three systems on FinQA financial questions, with clean evidence and with evidence where one number has been corrupted:

| System | What it is | Code |
|---|---|---|
| **A** | Single-pass LLM. The evidence is in the prompt; no tools. | `src/agent_a.py` |
| **B** | Tool-using agent. Gets only the question; must call `search_financial_report`, `calculator` and `submit_answer`. | `src/agent_b.py`, `src/tools.py` |
| **C** | System B plus a restricted verification tool that can check retrieved numbers against the original evidence. | `src/agent_c.py` |

All systems use the same model (`gemini-3.5-flash-lite`, temperature 0) through `src/llm_backends.py`, which also supports local models through Ollama.

## Repository layout

| Path | Contents |
|---|---|
| `src/prepare_data.py`, `src/generate_experiments.py` | M2: select 30 pilot FinQA questions and build clean + corrupted records |
| `src/prepare_data_m3.py`, `src/generate_experiments_m3.py` | M3: select 60 more questions (excluding M2), stratified by complexity, split into two batches |
| `src/error_injection.py` | Corrupts one operand of the reference program: subtle (+1%), moderate (+10%), extreme (10×) |
| `src/agent_a.py`, `src/agent_b.py`, `src/agent_c.py` | The three systems |
| `src/tools.py` | Evidence search, safe calculator, submit_answer |
| `src/llm_backends.py` | Gemini (AI Studio) and Ollama backends |
| `src/run_system_a.py`, `src/run_system_b.py`, `src/run_system_c.py` | Run a system over a data file, one JSON line per record |
| `src/score.py` | Scores A, B and C with the same rules (strict and gold-resolved) |
| `src/analyze_system_b.py` | Categorizes System B failures on M3 |
| `src/main.py` | One-click smoke/full run of the systems from VS Code |
| `analysis/m3_final/` | Final combined analysis of all 810 records (M2 + M3, Systems A, B, C): metrics, bootstrap, figures and LaTeX results draft |
| `src/test_*.py` | Offline tests (no API calls) |
| `data/processed/` | Selected questions, experiment records and manifests (M2 and M3) |
| `results/` | Raw run logs (see below) |

## Data

- **M2 (pilot):** 30 questions × 4 severities → `data/processed/experiment_data.json`
- **M3:** 60 new questions × 4 severities → `data/processed/m3_batch_1.json`, `m3_batch_2.json` (30 questions each); `m3_questions.json` lists the questions, `m3_manifest.json` the batch IDs and seed, `m3_corruption_review.csv` every corruption.

Selection uses a fixed seed (42), and the corrupted value is the same operand at every severity, so conditions are directly comparable. Gold answers, programs and corruption metadata are used only for data preparation and scoring; the agents never see them.

To rebuild the data from scratch, download FinQA (`data/raw/` is gitignored):

```bash
mkdir -p data/raw
curl -fL https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/dev.json -o data/raw/dev.json
curl -fL https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json -o data/raw/test.json
python src/prepare_data.py && python src/generate_experiments.py            # M2
python src/prepare_data_m3.py && python src/generate_experiments_m3.py      # M3
```

The processed files are committed, so this step is only needed to reproduce the selection.

## Setup

Python 3.10 or newer. The systems use only the standard library; `pandas` is needed only for `src/view_questions.py`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the repo root (it is gitignored) with a free key from https://aistudio.google.com:

```
GEMINI_API_KEY=your-key
```

The free tier allows 500 requests per day per Google Cloud project for this model. A System B or C record uses about 4–6 requests. If a run hits the limit, re-run the same command after the daily reset: finished records are kept and only failed ones are retried.

## Running the experiments

Offline tests:

```bash
python src/test_agent_b.py
python src/test_agent_c.py
python src/test_error_injection.py
```

M3 runs (repeat with `m3_batch_2.json` / `batch2`):

```bash
python src/run_system_a.py --backend gemini --model gemini-3.5-flash-lite --data data/processed/m3_batch_1.json --severity clean --run-name m3_a_batch1
python src/run_system_b.py --backend gemini --model gemini-3.5-flash-lite --data data/processed/m3_batch_1.json --severity clean subtle moderate extreme --run-name m3_b_batch1
python src/run_system_c.py --backend gemini --model gemini-3.5-flash-lite --data data/processed/m3_batch_1.json --severity clean subtle moderate extreme --run-name m3_c_batch1
```

Scoring and analysis:

```bash
python src/score.py results/m3_a_batch1 results/m3_a_batch2 results/m3_b_batch1 results/m3_b_batch2 results/m3_c_batch1 results/m3_c_batch2 --out scored_rows.csv
python src/analyze_system_b.py
```

## Results

Each `results/<run>/` folder holds `results.jsonl` (one line per question and severity: answer, normalized answer, every tool call with input and output, token usage, latency, error, corruption metadata) and `config.json` (model, prompts, tool schemas, data hash, git commit).

| Folder | Milestone | System | Records |
|---|---|---|---|
| `pilot_a_gemini`, `pilot_b_gemini`, `pilot_c_gemini` | M2 | A, B, C | 30 questions |
| `m3_a_batch1`, `m3_a_batch2` | M3 | A | 60 questions, clean |
| `m3_b_batch1`, `m3_b_batch2` | M3 | B | 60 questions × 4 severities |
| `m3_c_batch1`, `m3_c_batch2` | M3 | C | 60 questions × 4 severities |
| `m3_b_analysis` | M3 | B | Per-record failure categories |

### Final analysis

`analysis/m3_final/` holds the team's final analysis over all 90 questions (810 records): `combined_results.csv` (every record with correctness), `summary_metrics.csv`, `complexity_metrics.csv`, `paired_bootstrap.csv`, `verification_trace_review.csv`, the report figures (PNG, 300 DPI) and `overleaf_results.tex`. `analyze.py` produced them from a zip of the result folders (`python analyze.py results.zip`; needs matplotlib) and makes no API calls.

Headline results (90 questions; 1% relative tolerance, percentages normalized, errors count as incorrect):

| Condition | A | B | C |
|---|---|---|---|
| Clean | 60/90 (66.7%) | 60/90 (66.7%) | 59/90 (65.6%) |
| Subtle (+1%) | – | 26/90 | 48/90 |
| Moderate (+10%) | – | 2/90 | 41/90 |
| Extreme (10×) | – | 6/90 | 39/90 |
| All corrupted | – | 34/270 (12.6%) | 128/270 (47.4%) |

Tools alone do not protect against corrupted evidence: System B uses the corrupted number in most corrupted runs, while System C's verification raises corrupted-evidence accuracy by about 35 percentage points (paired bootstrap 95% interval 27–43 pp). `src/score.py` gives a stricter alternative scoring (relative tolerance 0.1%) with a gold-label repair step.
