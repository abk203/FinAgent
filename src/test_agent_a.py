"""Offline tests for System A (single-pass LLM). No model or network needed.

Run from the repo root:
    python3 src/test_agent_a.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent_a import NUDGE_A, SinglePassAgent, format_evidence  # noqa: E402
from llm_backends import BackendError  # noqa: E402


class Step:
    """Stands in for what backend.step() returns."""

    def __init__(self, text="", stop="end", usage=None):
        self.text = text
        self.stop = stop
        self.calls = []
        self.usage = usage or {"input_tokens": 100, "output_tokens": 20}


class FakeBackend:
    """Replays scripted steps; records what the agent sent."""

    name = "fake"
    model = "fake-model"

    def __init__(self, steps):
        self.steps = list(steps)
        self.started_with = None
        self.user_messages = []
        self.tools_seen = []

    def config(self):
        return {"backend": self.name, "model": self.model}

    def cost(self, usage):
        return 0.0

    def start(self, system_prompt, user_text):
        self.started_with = (system_prompt, user_text)
        return object()

    def step(self, conv, tools):
        self.tools_seen.append(tools)
        item = self.steps.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def add_user(self, conv, text):
        self.user_messages.append(text)


RECORD = {
    "id": "TEST/2020/page_1.pdf-1",
    "severity": "clean",
    "complexity": "easy",
    "num_operations": 1,
    "question": "what percentage of the total is x?",
    "retrieval_evidence": {
        "text_1": "the total was $ 200 million .",
        "table_2": "the x of 2020 is $ 50 ;",
    },
    "gold_answer": "25%",
    "gold_numeric_answer": 0.25,
    "corruption_metadata": None,
}

PCT_REPLY = ('50 / 200 = 0.25, so 25%.\n'
             '{"answer": 25, "is_percentage": true, "explanation": "x over total."}')
NUM_REPLY = ('Sum is 30.\n'
             '{"answer": 30.5, "is_percentage": false, "explanation": "sum."}')


def run(steps, record=RECORD):
    backend = FakeBackend(steps)
    return SinglePassAgent(backend=backend).answer(record), backend


class FormatEvidenceTests(unittest.TestCase):
    def test_dict_keeps_labels_and_text(self):
        out = format_evidence({"text_1": "alpha", "table_2": "beta"})
        self.assertIn("[text_1] alpha", out)
        self.assertIn("[table_2] beta", out)

    def test_dict_is_not_reduced_to_keys(self):
        # Regression: iterating a dict gave only "table_5 table_6".
        out = format_evidence({"table_5": "the total is 7 ;"})
        self.assertIn("the total is 7", out)

    def test_list_of_strings(self):
        self.assertEqual(format_evidence(["a", "b"]), "a\nb")

    def test_list_of_dicts(self):
        out = format_evidence([{"text": "alpha"}, {"content": "beta"}])
        self.assertEqual(out, "alpha\nbeta")

    def test_string_passthrough(self):
        self.assertEqual(format_evidence("already text"), "already text")

    def test_empty(self):
        self.assertEqual(format_evidence({}), "")
        self.assertEqual(format_evidence(None), "")


class PromptTests(unittest.TestCase):
    def test_prompt_contains_evidence_and_question(self):
        _, backend = run([Step(PCT_REPLY)])
        system_prompt, user_text = backend.started_with
        self.assertIn("the total was $ 200 million", user_text)
        self.assertIn("the x of 2020 is $ 50", user_text)
        self.assertIn(RECORD["question"], user_text)
        self.assertIn("You have no tools", system_prompt)

    def test_no_tools_are_offered(self):
        _, backend = run([Step(PCT_REPLY)])
        self.assertEqual(backend.tools_seen, [[]])

    def test_config_marks_system_a(self):
        cfg = SinglePassAgent(backend=FakeBackend([])).config()
        self.assertEqual(cfg["system"], "A")
        self.assertEqual(cfg["tools"], [])
        self.assertTrue(cfg["evidence_in_context"])


class AnswerParsingTests(unittest.TestCase):
    def test_percentage_is_normalized_to_fraction(self):
        row, _ = run([Step(PCT_REPLY)])
        self.assertEqual(row["answer"], 25.0)
        self.assertTrue(row["is_percentage"])
        self.assertAlmostEqual(row["answer_normalized"], 0.25)
        self.assertEqual(row["answer_source"], "text_json")
        self.assertIsNone(row["error"])

    def test_plain_number_is_not_scaled(self):
        row, _ = run([Step(NUM_REPLY)])
        self.assertEqual(row["answer_normalized"], 30.5)
        self.assertFalse(row["is_percentage"])

    def test_string_booleans_and_numbers_are_accepted(self):
        reply = '{"answer": "1,250", "is_percentage": "false", "explanation": "x"}'
        row, _ = run([Step(reply)])
        self.assertEqual(row["answer"], 1250.0)
        self.assertFalse(row["is_percentage"])

    def test_json_inside_code_fence(self):
        reply = 'Work.\n```json\n{"answer": 7, "is_percentage": false}\n```'
        row, _ = run([Step(reply)])
        self.assertEqual(row["answer"], 7.0)
        self.assertEqual(row["answer_source"], "text_json")

    def test_single_call_no_nudge_on_good_answer(self):
        row, backend = run([Step(PCT_REPLY)])
        self.assertEqual(row["llm_calls"], 1)
        self.assertFalse(row["nudged"])
        self.assertEqual(backend.user_messages, [])


class NudgeTests(unittest.TestCase):
    def test_nudge_then_json(self):
        row, backend = run([Step("The answer is about 25 percent."), Step(PCT_REPLY)])
        self.assertTrue(row["nudged"])
        self.assertEqual(row["llm_calls"], 2)
        self.assertEqual(backend.user_messages, [NUDGE_A])
        self.assertEqual(row["answer_source"], "text_json")
        self.assertAlmostEqual(row["answer_normalized"], 0.25)

    def test_nudge_only_once_then_text_fallback(self):
        row, backend = run([Step("It is roughly 12."), Step("Still about 13.5 I think.")])
        self.assertEqual(row["llm_calls"], 2)
        self.assertEqual(len(backend.user_messages), 1)
        self.assertEqual(row["answer_source"], "parsed_text")
        self.assertEqual(row["answer"], 13.5)

    def test_no_number_anywhere_gives_none(self):
        row, _ = run([Step("I cannot tell."), Step("Still cannot tell.")])
        self.assertIsNone(row["answer"])
        self.assertIsNone(row["answer_normalized"])
        self.assertIsNone(row["answer_source"])


class ErrorPathTests(unittest.TestCase):
    def test_backend_error_is_recorded(self):
        row, _ = run([BackendError("rate limited")])
        self.assertEqual(row["error"], "rate limited")
        self.assertIsNone(row["answer"])

    def test_length_stop_without_answer_is_an_error(self):
        row, _ = run([Step("partial reasoning with no number", stop="length")])
        self.assertEqual(row["error"], "max_tokens")
        self.assertEqual(row["llm_calls"], 1)

    def test_length_stop_with_parseable_answer_is_kept(self):
        row, _ = run([Step(PCT_REPLY, stop="length")])
        self.assertIsNone(row["error"])
        self.assertAlmostEqual(row["answer_normalized"], 0.25)

    def test_refusal_is_an_error(self):
        row, _ = run([Step("", stop="refusal")])
        self.assertEqual(row["error"], "refusal")

    def test_failed_rows_have_error_set_so_runner_retries_them(self):
        row, _ = run([BackendError("boom")])
        self.assertIsNotNone(row["error"])


class LogSchemaTests(unittest.TestCase):
    EXPECTED = {
        "id", "system", "severity", "complexity", "num_operations", "question",
        "answer", "is_percentage", "answer_normalized", "answer_source",
        "explanation", "final_text", "gold_answer", "gold_numeric_answer",
        "corruption_metadata", "tool_calls", "num_tool_calls", "num_searches",
        "num_calculations", "llm_calls", "nudged", "stop_reasons", "usage",
        "cost_usd", "latency_s", "error", "backend", "model",
    }

    def test_row_has_system_b_schema(self):
        row, _ = run([Step(PCT_REPLY)])
        self.assertEqual(set(row), self.EXPECTED)

    def test_tool_counts_are_zero(self):
        row, _ = run([Step(PCT_REPLY)])
        self.assertEqual(row["tool_calls"], [])
        self.assertEqual(row["num_tool_calls"], 0)
        self.assertEqual(row["num_searches"], 0)
        self.assertEqual(row["num_calculations"], 0)

    def test_gold_and_metadata_are_copied_through(self):
        row, _ = run([Step(PCT_REPLY)])
        self.assertEqual(row["gold_numeric_answer"], 0.25)
        self.assertEqual(row["id"], RECORD["id"])
        self.assertEqual(row["system"], "A")

    def test_usage_is_summed_across_calls(self):
        row, _ = run([Step("no number here"), Step(PCT_REPLY)])
        self.assertEqual(row["usage"], {"input_tokens": 200, "output_tokens": 40})


if __name__ == "__main__":
    unittest.main(verbosity=2)