"""Консольный чат и однократный запуск для ноутбука."""

import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from lab02.agent import TonMemoryAgent
from lab02.memory import FileFactMemory

DEFAULT_MEMORY = Path(__file__).resolve().with_name("memory.local.json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, default=DEFAULT_MEMORY)
    parser.add_argument("--session-id", default="default")
    parser.add_argument("--base-url", default=os.getenv("TON_LLM_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument("--model", default=os.getenv("TON_LLM_MODEL", "qwen2.5-3b"))
    parser.add_argument("--message")
    parser.add_argument("--json", action="store_true", help="вывести ответ и PID для ноутбука")
    args = parser.parse_args()
    if args.json and args.message is None:
        parser.error("--json требует --message.")

    try:
        memory = FileFactMemory(args.memory, args.session_id)
        with httpx.Client(trust_env=False) as http_client:
            model = ChatOpenAI(
                model=args.model, base_url=args.base_url, api_key="local",
                temperature=0, max_tokens=700, timeout=60, max_retries=0,
                use_responses_api=False, http_client=http_client, http_socket_options=(),
            )
            agent = TonMemoryAgent(model, memory)
            if args.message is not None:
                answer = agent.ask(args.message)
                print(json.dumps({"pid": os.getpid(), "answer": answer}, ensure_ascii=False)
                      if args.json else answer)
                return 0
            print("TON-ассистент. Команды /sample, /period НАЧАЛО_UTC КОНЕЦ_UTC и /exit.")
            while True:
                message = input("Вы> ").strip()
                if message == "/exit":
                    break
                if message:
                    try:
                        print("Агент>", agent.ask(message))
                    except (OpenAIError, RuntimeError, OSError, ValueError) as error:
                        print(f"Ошибка: {error}", file=sys.stderr)
    except (KeyboardInterrupt, EOFError):
        print()
    except (OpenAIError, RuntimeError, OSError, ValueError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
