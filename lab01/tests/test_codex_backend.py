import json
import subprocess
import unittest
from unittest.mock import patch

from codex_backend import CodexCLI


def jsonl(*events):
    return "\n".join(map(json.dumps, events))


class CodexCLITests(unittest.TestCase):
    @patch("codex_backend.subprocess.run")
    def test_uses_named_model_and_returns_final_message_only(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, jsonl(
            {"type": "item.completed", "item": {"type": "reasoning", "text": "ignored"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "final"}},
            {"type": "turn.completed"},
        ), "")
        dialog = [{"role": "user", "content": "Привет!"}]
        self.assertEqual(list(CodexCLI("gpt-6.2-sol").stream(dialog)), ["final"])
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--model") + 1], "gpt-6.2-sol")
        self.assertIn("--ephemeral", command)
        self.assertIn("--no-subagents", command)
        self.assertIn("shell_tool", command)
        self.assertIn(json.dumps(dialog, ensure_ascii=False), run.call_args.kwargs["input"])

    @patch("codex_backend.subprocess.run")
    def test_rejects_answers_after_tool_use(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, jsonl(
            {"type": "item.completed", "item": {"type": "command_execution"}},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "final"}},
            {"type": "turn.completed"},
        ), "")
        with self.assertRaisesRegex(RuntimeError, "постороннее действие"):
            list(CodexCLI("gpt-6.2-sol").stream([]))

    @patch("codex_backend.subprocess.run")
    def test_failed_cli_does_not_expose_stderr(self, run):
        run.return_value = subprocess.CompletedProcess([], 1, "", "private diagnostic")
        with self.assertRaisesRegex(RuntimeError, "^Codex CLI завершился с кодом 1\\."):
            list(CodexCLI("gpt-6.2-sol").stream([]))


if __name__ == "__main__":
    unittest.main()
