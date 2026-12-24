import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lab02.agent import FactChanges, confirmed_facts
from lab02.memory import FileFactMemory, Profile


class FileFactMemoryTests(unittest.TestCase):
    def test_empty_profile_is_read_without_creating_a_file(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "memory.json"
            memory = FileFactMemory(path, "demo")
            self.assertEqual(memory.load(), Profile())
            self.assertEqual(memory.save(Profile()), Profile())
            self.assertFalse(path.exists())

    def test_updates_preserve_other_facts_and_other_profiles(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "memory.json"
            first = FileFactMemory(path, "first")
            second = FileFactMemory(path, "second")
            first.save(Profile(name="Марина", stack="Python", window_minutes=15))
            self.assertEqual(second.load(), Profile())
            second.save(Profile(name="Илья"))
            reopened = FileFactMemory(path, "first")
            reopened.save(Profile(window_minutes=30))
            self.assertEqual(
                first.load(), Profile(name="Марина", stack="Python", window_minutes=30)
            )
            self.assertEqual(second.load(), Profile(name="Илья"))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {
                "version": 1,
                "profiles": {
                    "first": {"name": "Марина", "stack": "Python", "window_minutes": 30},
                    "second": {"name": "Илья"},
                },
            })

    def test_malformed_file_is_reported_and_not_overwritten(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "memory.json"
            path.write_text('{"profiles": [', encoding="utf-8")
            memory = FileFactMemory(path, "demo")
            with self.assertRaisesRegex(ValueError, "неверный формат"):
                memory.load()
            with self.assertRaisesRegex(ValueError, "неверный формат"):
                memory.save(Profile(name="Олег"))
            self.assertEqual(path.read_text(encoding="utf-8"), '{"profiles": [')


class FactValidationTests(unittest.TestCase):
    def test_only_supported_values_with_evidence_are_saved(self):
        text = "Меня зовут Марина. Окно 15 минут. Я эксперт?"
        result = FactChanges.model_validate({"changes": [
            {"field": "name", "value": "Марина", "evidence": "Меня зовут Марина"},
            {"field": "timezone", "value": "UTC", "evidence": "Мой часовой пояс UTC"},
            {"field": "window_minutes", "value": "15", "evidence": "Окно 15 минут"},
            {"field": "window_minutes", "value": "5", "evidence": "Окно 15 минут"},
            {"field": "level", "value": "эксперт", "evidence": "Я эксперт?"},
        ]})
        self.assertEqual(confirmed_facts(result, text), Profile(name="Марина", window_minutes=15))
