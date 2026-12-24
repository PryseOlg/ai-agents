"""Проверки переходов и изоляции состояния без серверов моделей."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from langchain_core.runnables import RunnableLambda

from lab02.memory import FileFactMemory
from lab04.agent import NO_CONTEXT
from lab04.retrieval import Fragment, Hit
from lab05.graph import TonGraphAgent


class StubIndex:
    def search(self, query):
        if "океан" in query:
            return []
        return [Hit(Fragment("Адреса", "Считать один раз.", "knowledge/metrics.md"), 0.8)]


class StubModel(RunnableLambda):
    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda _: schema(changes=[]))


class GraphTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.memory_path = Path(directory.name) / "memory.json"
        self.inputs = []
        model = StubModel(self.complete)
        self.graph = TonGraphAgent(model, StubIndex(), self.memory_path).graph

    def complete(self, prompt, *, max_tokens=None):
        self.inputs.append(prompt.to_string())
        return "Ответ или резюме."

    def turn(self, text, thread="main"):
        config = {"configurable": {"thread_id": thread}}
        steps = [
            name for update in self.graph.stream({"text": text}, config, stream_mode="updates")
            for name in update
        ]
        return self.graph.get_state(config).values, steps

    def test_followup_reuses_topic_only_in_same_thread(self):
        question = "Как считать активные адреса?"
        followup = "А если адрес повторяется?"
        self.turn(question)
        state, steps = self.turn(followup)
        self.assertEqual(steps, ["prepare", "retrieve", "rag_answer", "remember"])
        self.assertEqual(state["query"], f"{question}\nУточнение: {followup}")
        self.assertIn("Считать один раз.", self.inputs[-1])
        self.assertIn("../lab04/knowledge/metrics.md#адреса", state["answer"])

        other, _ = self.turn(f"/rag {followup}", "other")
        self.assertEqual(other["query"], followup)
        self.assertEqual(len(other["recent"]), 1)

    def test_no_sources_skips_generator(self):
        state, steps = self.turn("Что такое океан?")
        self.assertEqual(steps, ["prepare", "retrieve", "no_sources", "remember"])
        self.assertEqual(state["answer"], NO_CONTEXT)
        self.assertEqual(state["sources"], [])
        self.assertEqual(self.inputs, [])

    def test_commands_and_dialogue_share_memory_node(self):
        self.turn("Как считать активные адреса?")
        state, steps = self.turn("/window 30 минут")
        self.assertEqual(steps, ["prepare", "window", "remember"])
        self.assertEqual(state["sources"], [])
        self.assertEqual(state["topic"], "")
        self.assertEqual(FileFactMemory(self.memory_path, "main").load().window_minutes, 30)
        self.assertIsNone(FileFactMemory(self.memory_path, "other").load().window_minutes)

        state, steps = self.turn("/period 2026-12-01T00:00:00Z 2026-12-01T00:15:00Z")
        self.assertEqual(steps, ["prepare", "tool", "remember"])
        self.assertIn("Транзакций: 2.", state["answer"])
        self.assertEqual(len(state["recent"]), 2)
        self.assertTrue(state["summary"])

        state, steps = self.turn("А если адрес повторяется?")
        self.assertEqual(steps, ["prepare", "dialogue", "remember"])
        self.assertFalse(state["sources"])


if __name__ == "__main__":
    unittest.main()
