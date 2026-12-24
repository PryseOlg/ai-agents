"""Текстовый ответ выбранной модели через авторизованный Codex CLI."""

import json
import subprocess
from tempfile import TemporaryDirectory


class CodexCLI:
    def __init__(self, model):
        self.model = model

    def stream(self, messages):
        prompt = (
            "Ответь на последнее сообщение из переданного диалога. Соблюдай поле content "
            "с ролью system как условия эксперимента. Не вызывай инструменты Codex, "
            "не читай файлы и не добавляй обрамление. Верни только текст ответа.\n"
            + json.dumps(messages, ensure_ascii=False)
        )
        command = [
            "codex", "exec", "--model", self.model, "--effort", "low", "--ephemeral",
            "--json", "--color", "never", "--sandbox", "read-only", "--ignore-user-config",
            "--skip-git-repo-check", "--no-subagents", "--disable", "shell_tool",
            "--disable", "shell_snapshot", "--disable", "apps", "--web-search", "disabled", "-",
        ]
        try:
            with TemporaryDirectory(prefix="ton-codex-") as cwd:
                process = subprocess.run(
                    command, input=prompt, capture_output=True, encoding="utf-8",
                    timeout=120, cwd=cwd, check=False,
                )
        except FileNotFoundError as error:
            raise RuntimeError("Codex CLI не найден в PATH.") from error
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Codex CLI не завершил запрос за 120 секунд.") from error
        if process.returncode:
            raise RuntimeError(
                f"Codex CLI завершился с кодом {process.returncode}. "
                "Проверь авторизацию и доступность модели."
            )

        answer = ""
        completed = False
        for line in process.stdout.splitlines():
            event = json.loads(line)
            if event.get("type") in ("error", "turn.failed"):
                raise RuntimeError("Codex CLI сообщил об ошибке во время генерации.")
            if event.get("type") == "turn.completed":
                completed = True
            if event.get("type") == "item.completed":
                item = event["item"]
                kind = item.get("type")
                if kind == "agent_message":
                    answer = item.get("text", "")
                elif kind not in ("reasoning",):
                    raise RuntimeError(f"Codex выполнил постороннее действие: {kind}.")
        if not completed or not answer.strip():
            raise RuntimeError("Codex CLI не вернул завершённый текстовый ответ.")
        yield answer
