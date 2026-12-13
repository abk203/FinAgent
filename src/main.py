"""One-click entry point for Systems A and B.

Open this file in VS Code and press Run (or F5). It will:
  1. check the model is reachable (Gemini API key, or the local Ollama server),
  2. run the offline tests,
  3. run each system in SYSTEMS on the questions (same model for all),
  4. print a short summary per system and a side-by-side comparison.

"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


MODE = "smoke"          # "smoke" = 3 clean questions
                        # "full"  = all 120 records (resumes if stopped)
SYSTEMS = ["A", "B", "C"]    # which systems to run, in order. A = single-pass LLM, B = tool agent
BACKEND = "gemini"      # "gemini" = Google AI Studio free tier: fast, needs GEMINI_API_KEY in .env
                        # "ollama" = free local model, no key: minutes per question
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_MIN_INTERVAL = 4.0          # seconds between requests, to stay under free-tier limits
OLLAMA_MODEL = "qwen3:4b"
OLLAMA_URL = "http://localhost:11434"
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
MODE_ARGS = {
    "smoke": ["--severity", "clean", "--limit", "3"],
    "full": [],
}
RUN_PREFIX = {"smoke": "smoke", "full": "pilot"}


def ollama_up():
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as resp:
            return json.loads(resp.read())
    except Exception:
        return None


def ensure_ollama():
    tags = ollama_up()
    if tags is None:
        if shutil.which("ollama") is None:
            sys.exit("Ollama is not installed. Install it from https://ollama.com and run again.")
        print("Starting Ollama server in the background...")
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(30):
            time.sleep(1)
            tags = ollama_up()
            if tags is not None:
                break
        else:
            sys.exit("Ollama did not start. Run `ollama serve` in a terminal and try again.")
    print("Ollama is running.")

    names = {m.get("name") for m in tags.get("models", [])}
    if OLLAMA_MODEL not in names:
        sys.exit(f"Model {OLLAMA_MODEL} is not downloaded. Run this once in a terminal:\n"
                 f"    ollama pull {OLLAMA_MODEL}")
    print(f"Model {OLLAMA_MODEL} is available.")


def ensure_gemini():
    from llm_backends import BackendError, GeminiBackend
    from run_system_b import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        sys.exit("No Gemini API key found.\n"
                 f"Create {REPO_ROOT / '.env'} containing:\n"
                 "    GEMINI_API_KEY=your-key-from-aistudio.google.com")
    try:
        models = GeminiBackend(api_key=key, model=GEMINI_MODEL, max_retries=1).list_models()
    except BackendError as e:
        sys.exit(f"Could not use the Gemini key: {e}")
    if GEMINI_MODEL not in models:
        flash = [m for m in models if "flash" in m]
        sys.exit(f"Model {GEMINI_MODEL} is not available to this key.\n"
                 f"Set GEMINI_MODEL in main.py to one of: {', '.join(flash or models)}")
    print(f"Gemini key works. Model: {GEMINI_MODEL}.")



def run_tests():
    print("\n=== Step 1: offline tests ===")

    for filename in [
        "test_agent_b.py",
        "test_agent_c.py"
    ]:

        print(f"\nRunning {filename}")

        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "src" / filename)
            ],
            cwd=REPO_ROOT
        )

        if result.returncode != 0:
            sys.exit(
                "Tests failed. Fix them before running experiments."
            )

# def run_tests():
#     print("\n=== Step 1: offline tests ===")
#     # Add src/test_agent_a.py here once it exists.
#     result = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "test_agent_b.py")],
#                             cwd=REPO_ROOT)
#     if result.returncode != 0:
#         sys.exit("Tests failed; fix them before running the experiment.")


def matches(answer, gold):
    """Rough check only (within 1%). Official scoring is in the scoring code.

    FinQA stores most percentages as fractions (0.34) but some in percent
    units (16.94), so a match on either scale counts here.
    """
    if answer is None or gold is None:
        return False
    if any(abs(answer * scale - gold) <= max(0.01 * abs(gold), 1e-4) for scale in (100, 0.01)):
        return True
    return abs(answer - gold) <= max(0.01 * abs(gold), 1e-4)


def summarize(system, run_name):
    """Print per-question results; return {severity: [correct, total]}."""
    path = REPO_ROOT / "results" / run_name / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    print(f"\n=== Summary, System {system}: {path.relative_to(REPO_ROOT)} ===")
    by_severity = {}
    for row in rows:
        ok = matches(row["answer_normalized"], row["gold_numeric_answer"])
        mark = "OK " if ok else "BAD"
        print(f"  [{mark}] {row['severity']:<8} answer={row['answer_normalized']} "
              f"gold={row['gold_numeric_answer']}  {row['question'][:60]}")
        stats = by_severity.setdefault(row["severity"], [0, 0])
        stats[0] += ok
        stats[1] += 1
    print("\n  Rough accuracy (within 1% of gold):")
    for severity, (ok, total) in by_severity.items():
        print(f"    {severity:<8} {ok}/{total}")
    return by_severity


def compare(results):
    """Side-by-side rough accuracy for every system that ran."""
    if len(results) < 2:
        return
    severities = []
    for by_severity in results.values():
        severities += [s for s in by_severity if s not in severities]
    print("\n=== Comparison (rough accuracy, within 1% of gold) ===")
    print(f"  {'severity':<10}" + "".join(f"System {s:<8}" for s in results))
    for severity in severities:
        cells = []
        for by_severity in results.values():
            ok, total = by_severity.get(severity, (0, 0))
            cells.append(f"{ok}/{total}".ljust(15))
        print(f"  {severity:<10}" + "".join(cells))


def main():
    os.chdir(REPO_ROOT)
    sys.path.insert(0, str(REPO_ROOT / "src"))
    print(f"FinAgent Systems {'+'.join(SYSTEMS)} | mode={MODE} | backend={BACKEND}\n")
    if BACKEND == "gemini":
        ensure_gemini()
        model_args = ["--backend", "gemini", "--model", GEMINI_MODEL,
                      "--min-interval", str(GEMINI_MIN_INTERVAL)]
    else:
        ensure_ollama()
        model_args = ["--backend", "ollama", "--model", OLLAMA_MODEL, "--ollama-url", OLLAMA_URL]
    run_tests()

    import run_system_a
    import run_system_b
    import run_system_c
    runners = {"A": run_system_a, "B": run_system_b, "C": run_system_c}

    results = {}
    for n, system in enumerate(SYSTEMS, 1):
        print(f"\n=== Step {n + 1}: running System {system} ({MODE}, {BACKEND}) ===")
        if BACKEND == "ollama":
            print("Each question takes a few minutes on a laptop; steps print as they happen.")
        run_name = f"{RUN_PREFIX[MODE]}_{system.lower()}" + ("_gemini" if BACKEND == "gemini" else "")
        # args = MODE_ARGS[MODE] + ["--run-name", run_name]
        # runners[system].main(args + model_args)
        args = MODE_ARGS[MODE] + ["--run-name", run_name]

        if system == "A" and MODE == "full":
            args += ["--severity", "clean"]

        runners[system].main(args + model_args)
        results[system] = summarize(system, run_name)

    compare(results)


if __name__ == "__main__":
    main()