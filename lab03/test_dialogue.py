import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.runnables import RunnableLambda
from langchain_core.tools import ToolException

from lab02.memory import FileFactMemory, Profile
from lab03.dialogue import DialogueMemory
from lab03.window_tool import SaveAggregationWindow


class DialogueTests(unittest.TestCase):
    def test_eviction_summarizes_only_old_exchange_and_keeps_recent(self):
        events = []
        def summarize(payload):
            events.append(payload)
            return f"Резюме: {payload['user']}"

        memory = DialogueMemory(RunnableLambda(summarize), size=1)
        memory.append("первый", "ответ один")
        self.assertEqual(events, [])
        memory.append("второй", "ответ два")
        memory.append("третий", "ответ три")
        self.assertEqual([e["user"] for e in events], ["первый", "второй"])
        self.assertEqual(events[1]["summary"], "Резюме: первый")
        self.assertEqual(memory.summary, "Резюме: второй")
        self.assertEqual([turn.user for turn in memory.recent], ["третий"])

    def test_empty_summary_preserves_previous_state(self):
        memory = DialogueMemory(RunnableLambda(lambda _: " "), size=1)
        memory.append("старый", "ответ")
        with self.assertRaisesRegex(RuntimeError, "пустое резюме"):
            memory.append("новый", "ответ")
        self.assertEqual(memory.summary, "")
        self.assertEqual([turn.user for turn in memory.recent], ["старый"])

    def test_window_tool_validates_units_and_updates_only_window(self):
        with TemporaryDirectory() as tmp:
            store = FileFactMemory(Path(tmp) / "memory.json", "demo")
            store.save(Profile(level="начальный"))
            tool = SaveAggregationWindow(store)
            self.assertIn("120 мин", tool.invoke({"request": "/window 2 часа"}))
            self.assertEqual(store.load(), Profile(level="начальный", window_minutes=120))
            for invalid in ("/window 0 минут", "/window 30 часов", "/window завтра"):
                with self.subTest(invalid=invalid), self.assertRaises(ToolException):
                    tool.invoke({"request": invalid})
            self.assertEqual(store.load().window_minutes, 120)
