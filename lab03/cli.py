"""Интерактивный запуск TON-ассистента ЛР 3."""

import argparse
import os
import sys
from pathlib import Path

from langchain_core.tools import ToolException
from openai import OpenAIError

from lab02.agent import local_chat_model
from lab02.memory import FileFactMemory
from lab03.agent import TonDialogueAgent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, default=Path(__file__).with_name("memory.local.json"))
    parser.add_argument("--session-id", default="default")
    parser.add_argument("--window-size", type=int, default=2, choices=range(1, 11))
    parser.add_argument("--base-url", default=os.getenv("TON_LLM_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--model", default=os.getenv("TON_LLM_MODEL", "qwen2.5-3b"))
    args = parser.parse_args()
    try:
        with local_chat_model(args.base_url, args.model) as model:
            agent = TonDialogueAgent(model, FileFactMemory(args.memory, args.session_id), args.window_size)
            print("TON-ассистент. Команды /sample, /period, /window и /exit.")
            while True:
                text = input("Вы> ").strip()
                if text == "/exit":
                    return 0
                if text:
                    try:
                        print("Агент>", agent.ask(text))
                    except (ToolException, OpenAIError, RuntimeError, OSError, ValueError) as error:
                        print(f"Ошибка: {error}", file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        print()
    except (OpenAIError, RuntimeError, OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
