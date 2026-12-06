"""Run System A (single-pass LLM baseline) on FinAgent records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

from agent_a import AgentA
from llm_backends import DEFAULT_OLLAMA_URL, GeminiBackend, OllamaBackend
from run_system_b import DEFAULT_MODELS, git_commit, load_dotenv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/experiment_data.json")
    parser.add_argument("--run-name", default="system_a")
    parser.add_argument("--backend", choices=["gemini", "ollama"], default="gemini")
    parser.add_argument("--model")
    parser.add_argument("--min-interval", type=float, default=4.0)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--severity", nargs="+", default=["clean"],
                        choices=["clean", "subtle", "small", "moderate", "large", "extreme"],
                        help="Default: clean only, as required by the proposed baseline.")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    raw = Path(args.data).read_bytes()
    records = json.loads(raw)
    if args.severity:
        records = [r for r in records if r["severity"] in args.severity]
    if args.ids:
        records = [r for r in records if r["id"] in args.ids]
        missing = set(args.ids) - {r["id"] for r in records}
        if missing:
            parser.error(f"Question IDs not found: {sorted(missing)}")
    if args.limit:
        records = records[:args.limit]
    if not records:
        parser.error("No matching experiment records")
    if any(not r.get("retrieval_evidence") for r in records):
        parser.error("Selected records must include retrieval_evidence")

    model = args.model or DEFAULT_MODELS[args.backend]
    if args.backend == "gemini":
        load_dotenv()
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            parser.error("Set GEMINI_API_KEY in your local .env file")
        backend = GeminiBackend(api_key=key, model=model, min_interval=args.min_interval)
    else:
        backend = OllamaBackend(model=model, think=not args.no_think, base_url=args.ollama_url)
    agent = AgentA(backend=backend,
                   log=None if args.quiet else lambda msg: print(msg, flush=True))

    out = Path("results") / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    results_path, config_path = out / "results.jsonl", out / "config.json"
    config = agent.config() | {
        "data": args.data, "data_sha256": hashlib.sha256(raw).hexdigest(),
        "git_commit": git_commit(), "started_at": datetime.now(timezone.utc).isoformat(),
    }
    # Refuse to mix models, settings or datasets in the same result directory.
    if config_path.exists():
        old = json.loads(config_path.read_text())
        if any(old.get(k) != v for k, v in config.items() if k not in {"started_at", "git_commit"}):
            parser.error("Settings changed; choose a new --run-name")
    elif results_path.exists() and results_path.stat().st_size:
        parser.error("Existing results have no config; choose a new --run-name")
    else:
        config_path.write_text(json.dumps(config, indent=2))
    # Retry failed rows on resume, but retain every attempt in attempts.jsonl.
    previous = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            row = json.loads(line)
            previous[(row["id"], row["severity"])] = row
    todo = [r for r in records if previous.get((r["id"], r["severity"]), {}).get("error", "not_run") is not None]
    print(f"Running {len(todo)} of {len(records)} selected records -> {results_path}")
    with results_path.open("a") as f, (out / "attempts.jsonl").open("a") as attempts:
        for i, record in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {record['id']} ({record['severity']})", flush=True)
            row = agent.answer(record)
            attempts.write(json.dumps(row) + "\n")
            attempts.flush()
            f.write(json.dumps(row) + "\n")
            f.flush()
            previous[(row["id"], row["severity"])] = row
            print(f"  answer={row['answer_normalized']} gold={row['gold_numeric_answer']} error={row['error']}", flush=True)
            error = str(row.get("error") or "").lower()
            if any(term in error for term in ("429", "resource_exhausted", "quota", "rate limit")):
                print("Quota/rate limit error; stopping to preserve credits. Resume using the same command.", flush=True)
                break
    # Keep a single latest result per question/condition for the scorer.
    tmp = results_path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in previous.values()))
    tmp.replace(results_path)


if __name__ == "__main__":
    main()
