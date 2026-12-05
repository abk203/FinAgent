"""System A: a plain single-pass LLM baseline for FinQA questions.

No tools, no retrieval loop, no calculator, no verification. The model gets the
same evidence System B can retrieve (record["retrieval_evidence"], including any
injected errors) directly in the prompt, together with the question, and answers
in one pass. It reuses System B's backend, answer parsing and log schema, so
results from A, B and C can be scored by the same code.

Interface matches AgentB: AgentA(backend=..., log=...).config() / .answer(record).
"""

import json
import time

from agent_b import (
    extract_json_answer,
    parse_number,
    to_bool,
    to_float,
)
from llm_backends import BackendError, OllamaBackend

SYSTEM_PROMPT_A = """You are a financial analyst answering a question about one company's annual financial report.

The report excerpts are given below the question's context. They are short, and table rows are written as sentences (for example "the total of 2002 is $ 22258 ;" means the 2002 column of the total row is 22258). Base your answer only on figures from these excerpts.

Work through the question step by step and do the arithmetic carefully, keeping full precision in intermediate steps. You have no tools.

Finish with a single JSON object on its own line, and nothing after it:
{"answer": <number>, "is_percentage": <true|false>, "explanation": "<one short sentence>"}
- If the question asks for a percentage, percent change, growth rate or share, give the answer in percent units (e.g. 37.81 for 37.81%) and set is_percentage to true.
- Otherwise give the number in the units the question implies (e.g. millions if the report states figures in millions) and set is_percentage to false.
- Do not round more than the calculation requires."""

NUDGE_A = ("You have not given a final answer in the required format. Reply now with "
           'only the JSON object: {"answer": <number>, "is_percentage": <true|false>, '
           '"explanation": "<one short sentence>"}')


# def format_evidence(evidence):
#     """Render record["retrieval_evidence"] as text. Adjust to its actual shape."""
#     if isinstance(evidence, str):
#         return evidence
#     parts = []
#     for item in evidence or []:
#         if isinstance(item, str):
#             parts.append(item)
#         elif isinstance(item, dict):
#             parts.append(str(item.get("text") or item.get("content") or json.dumps(item)))
#         else:
#             parts.append(str(item))
#     return "\n".join(parts)


def format_evidence(evidence):
    """Render financial evidence as text."""

    if isinstance(evidence, str):
        return evidence

    if isinstance(evidence, dict):
        return "\n".join(
            f"[{key}] {value}"
            for key, value in evidence.items()
        )

    parts = []

    for item in evidence or []:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            parts.append(
                str(
                    item.get("text")
                    or item.get("content")
                    or json.dumps(item)
                )
            )
        else:
            parts.append(str(item))

    return "\n".join(parts)


class SinglePassAgent:
    """System A. Same answer()/config() interface as ToolAgent."""

    system_name = "A"
    system_prompt = SYSTEM_PROMPT_A
    tools = []

    def __init__(self, backend=None, log=None):
        self.backend = backend or OllamaBackend()
        self.log = log or (lambda message: None)

    def config(self):
        return {
            "system": self.system_name,
            **self.backend.config(),
            "evidence_in_context": True,
            "system_prompt": self.system_prompt,
            "tools": self.tools,
        }

    def build_user_message(self, record):
        return (f"Report excerpts:\n{format_evidence(record['retrieval_evidence'])}"
                f"\n\nQuestion: {record['question']}")

    def answer(self, record):
        conv = self.backend.start(self.system_prompt, self.build_user_message(record))
        usage = {}
        stops = []
        submitted = None
        nudged = False
        error = None
        final_text = ""
        llm_calls = 0

        start = time.perf_counter()
        try:
            for _ in range(2):                     # one pass, plus one format nudge
                self.log("    waiting for the model...")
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
                submitted = extract_json_answer(step.text)
                if submitted is not None or nudged:
                    break
                nudged = True
                self.backend.add_user(conv, NUDGE_A)
        except BackendError as e:
            error = str(e)
        latency = time.perf_counter() - start

        answer, is_pct, source = None, None, None
        if submitted is not None:
            answer = to_float(submitted.get("answer"))
            is_pct = to_bool(submitted.get("is_percentage"))
            source = "text_json"
        if answer is None:
            answer = parse_number(final_text)
            if answer is not None:
                is_pct, source = "%" in final_text, "parsed_text"
        if answer is not None and error == "max_tokens":
            error = None                           # keep truncated-but-parsed answers, as B does

        return {
            "id": record["id"],
            "system": self.system_name,
            "severity": record.get("severity"),
            "complexity": record.get("complexity"),
            "num_operations": record.get("num_operations"),
            "question": record["question"],
            "answer": answer,
            "is_percentage": is_pct,
            "answer_normalized": (answer / 100 if (answer is not None and is_pct) else answer),
            "answer_source": source,
            "explanation": (submitted or {}).get("explanation"),
            "final_text": final_text,
            "gold_answer": record.get("gold_answer"),
            "gold_numeric_answer": record.get("gold_numeric_answer"),
            "corruption_metadata": record.get("corruption_metadata"),
            "tool_calls": [],
            "num_tool_calls": 0,
            "num_searches": 0,
            "num_calculations": 0,
            "llm_calls": llm_calls,
            "nudged": nudged,
            "stop_reasons": stops,
            "usage": usage,
            "cost_usd": self.backend.cost(usage),
            "latency_s": round(latency, 3),
            "error": error,
            "backend": self.backend.name,
            "model": self.backend.model,
        }


AgentA = SinglePassAgent