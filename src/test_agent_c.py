"""Offline tests: python src/test_agent_c.py (no API or Ollama required)."""
import json
import unittest
from copy import deepcopy

from agent_c import AgentC, VerificationState, numeric_tokens
from llm_backends import Step, ToolCall

RECORD = {
    "id": "synthetic-test", "severity": "moderate", "complexity": "medium",
    "num_operations": 2, "question": "What was the percentage increase in revenue?",
    "retrieval_evidence": {"table_1": "2019 revenue was 100 million; 2020 revenue was 132 million."},
    "verification_evidence": {"table_1": "2019 revenue was 100 million; 2020 revenue was 120 million."},
    "gold_answer": "20%", "gold_numeric_answer": 0.2,
    "corruption_metadata": {"evidence_id": "table_1", "original_value": "120", "corrupted_value": "132"},
}


def call(name, **args):
    return ToolCall(id=name, name=name, args=args)


def step(*calls, text=""):
    return Step(text=text, calls=list(calls), stop="tool_use" if calls else "end", usage={"input_tokens": 10, "output_tokens": 2})


class FakeBackend:
    name = "fake"
    model = "offline-test"

    def __init__(self, script):
        self.script = iter(script)
        self.messages = []

    def start(self, system_prompt, question):
        self.messages = [system_prompt, question]
        return self.messages

    def step(self, conv, tools):
        return next(self.script)

    def add_tool_results(self, conv, results):
        conv.extend(output for _, output, _ in results)

    def add_user(self, conv, text):
        conv.append(text)

    def cost(self, usage):
        return 0


def search():
    return call("search_financial_report", query="revenue")


def verify(idx=4, value="132", sid="table_1"):
    return call("verify_value", source_id=sid, number_index=idx, claimed_value=value)


def calc():
    return call("calculator", expression="(120-100)/100*100")


def submit():
    return call("submit_answer", answer=20, is_percentage=True, explanation="Used verified revenue.")


class AgentCTests(unittest.TestCase):
    def test_numeric_tokens(self):
        self.assertEqual(numeric_tokens("$1,200.5, -10.25 and 20% at end 5."), ["1,200.5", "-10.25", "20", "5"])

    def test_each_severity(self):
        for value in ["120", "121.2", "132", "1200"]:
            record = deepcopy(RECORD)
            record["retrieval_evidence"]["table_1"] = record["retrieval_evidence"]["table_1"].replace("132", value)
            state = VerificationState(record)
            state.register_search("[table_1] " + record["retrieval_evidence"]["table_1"])
            out, bad = state.verify(verify(value=value).args, {"table_1"})
            self.assertFalse(bad)
            result = json.loads(out)
            self.assertEqual(result["verified_value"], "120")
            self.assertEqual(result["match"], value == "120")

    def test_invalid_requests(self):
        state = VerificationState(RECORD)
        self.assertTrue(state.verify(verify().args, set())[1])
        state.register_search("[table_1] " + RECORD["retrieval_evidence"]["table_1"])
        self.assertTrue(state.verify(verify(sid="table_2").args, {"table_1"})[1])
        self.assertTrue(state.verify(verify(idx=99).args, {"table_1"})[1])
        self.assertTrue(state.verify(verify(value="120").args, {"table_1"})[1])

    def test_unreturned_passage(self):
        record = deepcopy(RECORD)
        record["retrieval_evidence"]["table_2"] = "Other figure 900."
        record["verification_evidence"]["table_2"] = "Other figure 800."
        state = VerificationState(record)
        state.register_search("[table_1] " + record["retrieval_evidence"]["table_1"])
        self.assertNotIn("table_2", state.seen)
        self.assertTrue(state.verify(verify(idx=1, value="900", sid="table_2").args, set(state.seen))[1])

    def test_unaligned_reference(self):
        record = deepcopy(RECORD)
        record["verification_evidence"]["table_1"] = "Different metric 120."
        state = VerificationState(record)
        state.register_search("[table_1] " + record["retrieval_evidence"]["table_1"])
        self.assertTrue(state.verify(verify().args, {"table_1"})[1])

    def test_full_workflow(self):
        backend = FakeBackend([step(search()), step(verify(2, "100"), verify()), step(calc()), step(submit())])
        original = deepcopy(RECORD)
        result = AgentC(backend=backend).answer(RECORD)
        self.assertIsNone(result["error"])
        self.assertAlmostEqual(result["answer_normalized"], 0.2)
        self.assertEqual(result["num_verified_figures"], 2)
        self.assertEqual(result["num_mismatches"], 1)
        self.assertTrue(result["injected_error_detected"])
        self.assertEqual(RECORD, original)
        self.assertNotIn("gold_numeric_answer", " ".join(backend.messages))
        self.assertNotIn(RECORD["verification_evidence"]["table_1"], " ".join(backend.messages))

    def test_bypass_attempts_and_recovery(self):
        backend = FakeBackend([step(verify()), step(search(), verify()), step(calc(), submit()), step(verify()), step(calc()), step(submit())])
        result = AgentC(backend=backend).answer(RECORD)
        self.assertIsNone(result["error"])
        self.assertEqual(sum(c.get("is_error", False) for c in result["tool_calls"]), 4)
        self.assertAlmostEqual(result["answer_normalized"], 0.2)

    def test_early_text_answer_not_accepted(self):
        backend = FakeBackend([step(text='{"answer":20,"is_percentage":true}'), step(text="20%")])
        result = AgentC(backend=backend).answer(RECORD)
        self.assertIsNone(result["answer_normalized"])
        self.assertIsNotNone(result["error"])

    def test_same_batch_cannot_calculate(self):
        backend = FakeBackend([step(search()), step(verify(), calc(), submit()), step(calc()), step(submit())])
        result = AgentC(backend=backend).answer(RECORD)
        self.assertIsNone(result["error"])
        self.assertEqual(sum(c.get("is_error", False) for c in result["tool_calls"]), 2)

    def test_state_is_reset(self):
        backend = FakeBackend([step(search()), step(verify()), step(calc()), step(submit()), step(verify()), step(text="20%"), step(text="20%")])
        agent = AgentC(backend=backend)
        self.assertIsNone(agent.answer(RECORD)["error"])
        second = agent.answer(RECORD)
        self.assertIsNotNone(second["error"])
        self.assertEqual(second["num_verified_figures"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
