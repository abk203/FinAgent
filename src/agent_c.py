"""System C: System B's tools and backend, plus restricted numeric verification."""
import json
import math
import re
import time
from decimal import Decimal, InvalidOperation

from agent_b import ToolAgent, SYSTEM_PROMPT_B, extract_json_answer, parse_number, to_bool, to_float
from llm_backends import BackendError
from tools import SEARCH_TOOL, CALCULATOR_TOOL, SUBMIT_TOOL

VERIFY_TOOL = {
    "name": "verify_value",
    "description": "Check exactly one numeric occurrence from an earlier search result. Use its source ID, 1-based number index, and the retrieved numeric token. Returns only that number's reference value.",
    "parameters": {
        "type": "object",
        "properties": {
            "source_id": {"type": "string"},
            "number_index": {"type": "integer", "description": "1-based index shown in search output"},
            "claimed_value": {"type": "string", "description": "Retrieved numeric token, without currency or percent symbols"},
        },
        "required": ["source_id", "number_index", "claimed_value"],
        "additionalProperties": False,
    },
}

SYSTEM_PROMPT_C = SYSTEM_PROMPT_B + """
Before calculating, search the primary report, then verify each retrieved financial
figure you intend to use with verify_value. The search lists numeric occurrences
by source and 1-based index; select the relevant financial figures, not dates or
unrelated numbers. Verify the value as retrieved, not a value you guessed.
Use the reference value if a mismatch is reported; preserve the units in the
original passage. Wait for the search response before verifying and for the
verification response before calculating. Wait for the calculator response before
submitting. The verification tool cannot fetch whole passages or unseen figures.
"""

# Match numeric tokens including decimals, thousands separators and signs.
# Units and accounting parentheses remain in the surrounding source text.
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?!\w|\.\d)")
SOURCE = re.compile(r"(?m)^\[([^\]\n]+)\] ")


def numeric_tokens(text):
    return [m.group() for m in NUMBER.finditer(text)]


def number(value):
    try:
        d = Decimal(str(value).replace(",", ""))
        return d if d.is_finite() else None
    except (InvalidOperation, ValueError):
        return None


def failure(message):
    return "Error: " + message, True


class VerificationState:
    """Created separately for each question; never shared between threads."""

    def __init__(self, record):
        self.primary = record["retrieval_evidence"]
        self.reference = record["verification_evidence"]
        self.seen = {}
        self.checked = {}

    def register_search(self, output):
        """Register only passages actually returned by B's existing search tool."""
        lines = []
        for match in SOURCE.finditer(output):
            sid = match.group(1)
            passage = self.primary.get(sid)
            if not isinstance(passage, str):
                continue
            end = match.end() + len(passage)
            if output[match.end():end] != passage:
                continue
            if end != len(output) and not output[end:].startswith("\n\n"):
                continue
            tokens = numeric_tokens(passage)
            self.seen[sid] = tokens
            if tokens:
                index = ", ".join(f"{i}={v}" for i, v in enumerate(tokens, 1))
                lines.append(f"[{sid}] {index}")
        if lines:
            output += "\n\nNumeric occurrence index (for verification only):\n" + "\n".join(lines)
        return output

    def verify(self, args, eligible_sources):
        sid = args.get("source_id")
        idx = args.get("number_index")
        claim = number(args.get("claimed_value"))
        if not isinstance(sid, str) or sid not in eligible_sources:
            return failure("Search for this source in a previous turn first.")
        if type(idx) is not int or not 1 <= idx <= len(self.seen[sid]):
            return failure("Use a valid 1-based number index from the search result.")
        retrieved = self.seen[sid][idx - 1]
        if claim is None or claim != number(retrieved):
            return failure("Claimed value must match that retrieved numeric occurrence.")
        clean = self.reference.get(sid)
        primary = self.primary[sid]
        if not isinstance(clean, str):
            return failure("Reference value unavailable.")
        clean_tokens = numeric_tokens(clean)
        # Fail closed when passages do not align: never guess which number matches.
        if (len(clean_tokens) != len(self.seen[sid]) or
                NUMBER.sub("<NUM>", clean) != NUMBER.sub("<NUM>", primary)):
            return failure("Reference and retrieved passages cannot be safely aligned.")
        reference = clean_tokens[idx - 1]
        result = {
            "source_id": sid,
            "number_index": idx,
            "claimed_value": retrieved,
            "verified_value": reference,
            "match": number(retrieved) == number(reference),
        }
        self.checked[(sid, idx)] = result
        return json.dumps(result), False


class AgentC(ToolAgent):
    system_name = "C"
    system_prompt = SYSTEM_PROMPT_C
    tools = [SEARCH_TOOL, VERIFY_TOOL, CALCULATOR_TOOL, SUBMIT_TOOL]

    def answer(self, record):
        """Reuse B's backend and tool dispatch; enforce C's ordered workflow."""
        state = VerificationState(record)
        conv = self.backend.start(self.system_prompt, record["question"])
        usage, trace, stops = {}, [], []
        submitted = None
        answer = is_pct = source = None
        error = None
        final_text = ""
        llm_calls = 0
        nudged = False
        successful_calculation = False
        start = time.perf_counter()

        def accept(args, via):
            nonlocal submitted, answer, is_pct, source
            val = to_float(args.get("answer"))
            if val is None or not math.isfinite(val):
                return False
            submitted = args
            answer, is_pct, source = val, to_bool(args.get("is_percentage")), via
            return True

        try:
            for turn in range(self.max_turns):
                # Snapshot state before the model call. Tools in a single batch
                # cannot depend on results that the model has not yet seen.
                eligible_sources = set(state.seen)
                can_calculate = bool(state.checked)
                can_submit = can_calculate and successful_calculation
                self.log(f"    C step {turn + 1}: waiting for the model...")
                step = self.backend.step(conv, self.tools)
                llm_calls += 1
                stops.append(step.stop)
                for key, value in step.usage.items():
                    usage[key] = usage.get(key, 0) + value
                if step.text:
                    final_text = step.text
                if step.stop in ("length", "refusal"):
                    error = "max_tokens" if step.stop == "length" else "refusal"
                    break

                if not step.calls:
                    parsed = extract_json_answer(step.text)
                    if can_submit and parsed is not None and accept(parsed, "text_json"):
                        trace.append({"name": "submit_answer", "input": parsed, "via": "text_json"})
                        break
                    # Same free-text fallback idea as B, but only after the gates.
                    if nudged:
                        val = parse_number(step.text) if can_submit else None
                        if val is not None and math.isfinite(val):
                            answer, is_pct, source = val, "%" in step.text, "parsed_text"
                        else:
                            error = "incomplete_verification_workflow" if not can_submit else "no_valid_answer"
                        break
                    nudged = True
                    self.backend.add_user(conv, "Finish the required search, verification and calculator steps in order, then call submit_answer.")
                    continue

                results = []
                for call in step.calls:
                    name, args = call.name, call.args
                    if name == "submit_answer":
                        if (can_submit and len(step.calls) == 1
                                and accept(args, "submit_answer")):
                            trace.append({"name": name, "input": args, "is_error": False})
                            continue
                        out, bad = failure("Complete retrieval, verification and a successful calculator call in earlier turns; submit a finite numeric answer.")
                    elif name == "search_financial_report":
                        out, bad = super().execute_tool(name, args, record)
                        if not bad:
                            out = state.register_search(out)
                    elif name == "verify_value":
                        out, bad = state.verify(args, eligible_sources)
                        if not bad:
                            # A new verification requires a subsequent calculation.
                            successful_calculation = False
                    elif name == "calculator":
                        if not can_calculate:
                            out, bad = failure("Verify a retrieved figure in an earlier turn before calculating.")
                        else:
                            out, bad = super().execute_tool(name, args, record)
                            if not bad:
                                successful_calculation = True
                    else:
                        out, bad = failure("Unknown tool.")
                    trace.append({"name": name, "input": args, "output": out, "is_error": bad})
                    self.log(f"    {name} -> {out[:140]}")
                    results.append((call, out, bad))
                if submitted is not None:
                    break
                # If search/verification and calculation were batched, require
                # another calculation after the newly obtained evidence.
                if any(c.name in ("search_financial_report", "verify_value") and not bad
                       for c, _, bad in results):
                    successful_calculation = False
                self.backend.add_tool_results(conv, results)
            else:
                error = "max_turns"
        except BackendError as exc:
            error = str(exc)

        if answer is None and error is None:
            error = "no_valid_answer"
        checks = list(state.checked.values())
        mismatches = [item for item in checks if not item["match"]]
        # Ground-truth metadata is used only after inference, for evaluation.
        meta = record.get("corruption_metadata")
        detected = None if not meta else any(
            item["source_id"] == meta.get("evidence_id")
            and number(item["claimed_value"]) == number(meta.get("corrupted_value"))
            and number(item["verified_value"]) == number(meta.get("original_value"))
            for item in mismatches
        )
        return {
            "id": record["id"], "system": self.system_name,
            "severity": record.get("severity"), "complexity": record.get("complexity"),
            "num_operations": record.get("num_operations"), "question": record["question"],
            "answer": answer, "is_percentage": is_pct,
            "answer_normalized": answer / 100 if answer is not None and is_pct else answer,
            "answer_source": source, "explanation": (submitted or {}).get("explanation"),
            "final_text": final_text, "gold_answer": record.get("gold_answer"),
            "gold_numeric_answer": record.get("gold_numeric_answer"),
            "corruption_metadata": meta, "tool_calls": trace,
            "num_tool_calls": sum(c["name"] != "submit_answer" for c in trace),
            "num_searches": sum(c["name"] == "search_financial_report" for c in trace),
            "num_calculations": sum(c["name"] == "calculator" for c in trace),
            "num_verifications": sum(c["name"] == "verify_value" for c in trace),
            "num_verified_figures": len(checks), "num_mismatches": len(mismatches),
            "verification_results": checks, "injected_error_detected": detected,
            "llm_calls": llm_calls, "nudged": nudged, "stop_reasons": stops,
            "usage": usage, "cost_usd": self.backend.cost(usage),
            "latency_s": round(time.perf_counter() - start, 3), "error": error,
            "backend": self.backend.name, "model": self.backend.model,
        }
