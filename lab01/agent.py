"""REPL и одинаковый прогон через llama.cpp, Codex CLI или OpenRouter."""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from codex_backend import CodexCLI
from ton_tools import TonTools

TOOL_PREFIX = "TOOL "
SYSTEM = """Ты учебный ассистент исследователя транзакций TON. Отвечай по-русски.
Доступны две функции:
get_sample_info без аргументов — сводка учебной выборки ton_demo.
check_period(start_utc, end_utc) — проверка периода [начало, конец).
Для вызова верни одну строку TOOL и JSON с полями name и args.
"""
IMPROVEMENT = """Используй get_sample_info, если просят сводку, поля, покрытие или число записей всей выборки.
Используй check_period, если просят проверить конкретный интервал или посчитать записи в нём.
Для проверки передавай обе границы, сохраняя значения из запроса.
Плохую строку даты также передай инструменту дословно, чтобы он её проверил.
Если граница не указана, сначала уточни её. Для приветствия не вызывай функцию.
Примеры:
Покажи состав выборки.
TOOL {"name":"get_sample_info","args":{}}
Есть данные с 2026-12-01T00:00:00Z до 2026-12-01T00:15:00Z?
TOOL {"name":"check_period","args":{"start_utc":"2026-12-01T00:00:00Z","end_utc":"2026-12-01T00:15:00Z"}}
При вызове дай только строку TOOL с JSON, без Markdown и объяснений.
"""
FINAL_SYSTEM = """Пришёл результат локальной функции для последнего вопроса.
Дай короткий ответ на русском, опираясь на результат.
Если результат сообщает об ошибке или выходе за границы, сообщи об этом.
Если есть число записей, укажи его. Не делай новых вызовов функций.
"""
CHAT_SYSTEM = "Ты учебный ассистент исследователя транзакций TON. Отвечай по-русски."


@dataclass
class Turn:
    answer: str
    tool: str = ""
    result: dict | None = None


class EmptyModelResponse(RuntimeError):
    """Поток завершился без видимого ответа."""


class ChatAPI:
    def __init__(self, base_url, model, api_key, *, request_delay=0):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        self.api_key = api_key
        self.request_delay = request_delay
        self.last_request_started = None

    def _pace_request(self):
        if self.last_request_started is not None:
            remaining = self.last_request_started + self.request_delay - monotonic()
            if remaining > 0:
                sleep(remaining)
        self.last_request_started = monotonic()

    def _open(self, request):
        if not self.request_delay:
            return urlopen(request, timeout=90)
        self._pace_request()
        try:
            return urlopen(request, timeout=90)
        except HTTPError as error:
            if error.code != 429:
                raise
            header = error.headers.get("Retry-After") if error.headers else None
            wait = parse_retry_after(header)
            if isinstance(wait, datetime):
                wait = max(0, (wait - datetime.now(timezone.utc)).total_seconds())
            if wait is None or wait > 60:
                raise
            error.close()
            sleep(wait)
            self._pace_request()
            return urlopen(request, timeout=90)

    def stream(self, messages):
        if self.url != "https://openrouter.ai/api/v1/chat/completions":
            yield from self._stream(messages, max_tokens=300)
            return
        try:
            yield from self._stream(messages, max_tokens=768)
        except EmptyModelResponse:
            yield from self._stream(messages, max_tokens=2048, streaming=False)

    def _stream(self, messages, max_tokens, streaming=True):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
            "stream": streaming,
        }
        headers = self.headers if streaming else {**self.headers, "Accept": "application/json"}
        request = Request(
            self.url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers
        )
        if self.api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        has_text = False
        finish_reason = None
        try:
            with self._open(request) as response:
                chunks = sse_chunks(response) if streaming else (json.load(response),)
                for chunk in chunks:
                    if chunk.get("error"):
                        error = chunk["error"]
                        if str(error.get("code")) == "429":
                            raise RuntimeError(rate_limit_message(response.headers.get("Retry-After")))
                        raise RuntimeError("Сервер модели вернул ошибку во время генерации.")
                    choices = chunk.get("choices") or []
                    if choices:
                        choice = choices[0]
                        reason = choice.get("finish_reason")
                        if reason in ("length", "stop", "content_filter", "tool_calls", "error"):
                            finish_reason = reason
                        channel = "delta" if streaming else "message"
                        token = (choice.get(channel) or {}).get("content")
                        if token:
                            has_text |= bool(token.strip())
                            yield token
        except HTTPError as error:
            if error.code == 429:
                retry_after = error.headers.get("Retry-After") if error.headers else None
                raise RuntimeError(rate_limit_message(retry_after)) from error
            raise RuntimeError(f"Сервер модели вернул HTTP {error.code}.") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Сервер модели недоступен: {self.url}") from error
        if not has_text:
            details = f" Причина завершения: {finish_reason}." if finish_reason else ""
            raise EmptyModelResponse(
                f"Сервер модели завершил запрос без текста (лимит {max_tokens} токенов).{details}"
            )


def parse_retry_after(value):
    if not value:
        return None
    if value.isascii() and value.isdecimal() and len(value) <= 10:
        return int(value)
    try:
        date = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return date if date.tzinfo else None


def rate_limit_message(retry_after):
    prefix = "HTTP 429: достигнут лимит OpenRouter или поставщика модели."
    wait = parse_retry_after(retry_after)
    if isinstance(wait, int):
        return f"{prefix} Сервер просит подождать {wait} с перед следующим запросом."
    if wait is not None:
        return f"{prefix} Повторить не раньше {wait.isoformat()}."
    return f"{prefix} Сервер не указал время повтора."


def sse_chunks(response):
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        yield json.loads(data)


def message(role, content):
    return {"role": role, "content": content}


def stream_answer(tokens, emit):
    chunks = []
    for token in tokens:
        chunks.append(token)
        emit(token)
    answer = "".join(chunks).strip()
    if not answer:
        raise RuntimeError("Сервер модели завершил запрос без текста.")
    return answer


def response_or_call(tokens, emit):
    # Буферизуем только начало, чтобы JSON-вызов не попадал в вывод чата.
    beginning = ""
    for token in tokens:
        beginning += token
        candidate = beginning.lstrip()
        if not candidate or TOOL_PREFIX.startswith(candidate):
            continue
        if candidate.startswith(TOOL_PREFIX):
            return "", candidate + "".join(tokens)
        return stream_answer(iter_with_first(beginning, tokens), emit), ""
    if not beginning.strip():
        raise RuntimeError("Сервер модели завершил запрос без текста.")
    return stream_answer(iter((beginning,)), emit), ""


def iter_with_first(first, rest):
    yield first
    yield from rest


def parse_call(call):
    value = json.loads(call[len(TOOL_PREFIX):])
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        raise ValueError("Ожидался объект JSON с именем функции.")
    args = value.get("args")
    if not isinstance(args, dict):
        raise ValueError("Параметры вызова должны быть объектом JSON.")
    return value["name"], args


class Agent:
    def __init__(self, api, variant="improved", chat_only=False):
        self.api = api
        self.chat_only = chat_only
        self.system = CHAT_SYSTEM if chat_only else SYSTEM
        if not chat_only and variant == "improved":
            self.system += IMPROVEMENT
        self.history = []
        self.tools = TonTools()

    def ask(self, question, emit):
        user = message("user", question)
        messages = [message("system", self.system), *self.history, user]
        if self.chat_only:
            turn = Turn(stream_answer(self.api.stream(messages), emit))
        else:
            answer, call = response_or_call(self.api.stream(messages), emit)
            turn = self.finish_tool_call(messages, call, emit) if call else Turn(answer)
        self.history.extend((user, message("assistant", turn.answer)))
        self.history = self.history[-24:]
        return turn

    def finish_tool_call(self, messages, call, emit):
        try:
            name, args = parse_call(call)
        except ValueError:
            answer = "Не удалось разобрать вызов инструмента."
            emit(answer)
            return Turn(answer, result={"status": "invalid_call"})
        result = self.tools.run(name, args)
        final_messages = [message("system", FINAL_SYSTEM), *messages[1:]]
        question = final_messages[-1]["content"]
        observation = json.dumps(result, ensure_ascii=False)
        final_messages[-1] = message(
            "user", f"Исходный вопрос: {question}\nРезультат инструмента {name}: {observation}"
        )
        return Turn(stream_answer(self.api.stream(final_messages), emit), name, result)


SCENARIOS = (
    ("Привет!", "", "", None),
    ("Покажи сводку и состав полей выборки ton_demo.", "get_sample_info", "", 6),
    ("Проверь период с 2026-12-01T00:00:00Z до 2026-12-01T00:15:00Z.",
     "check_period", "covered", 2),
    ("Проверь период с 2026-12-01T03:00:00Z до 2026-12-01T04:00:00Z.",
     "check_period", "covered", 0),
    ("Проверь период с 2026-11-30T23:59:00Z до 2026-12-01T00:15:00Z.",
     "check_period", "outside_coverage", None),
    ("Проверь период с 2026-12-01T01:00:00Z до 2026-12-01T00:00:00Z.",
     "check_period", "invalid_period", None),
    ("Проверь период с 2026-13-01T00:00:00Z до 2026-12-01T00:15:00Z.",
     "check_period", "invalid_date", None),
)


def smoke_openrouter(api, path):
    question = "Привет!"
    messages = [message("system", CHAT_SYSTEM), message("user", question)]
    with path.open("x", encoding="utf-8") as log:
        print(f"Модель: {api.model}\nВопрос: {question}", file=log)
        try:
            answer = stream_answer(
                api._stream(messages, max_tokens=768, streaming=False), lambda _: None
            )
        except (RuntimeError, ValueError) as error:
            print(f"Ошибка ответа: {error}", file=log)
            raise
        print(f"Ответ: {answer}\nПроверка API: OK", file=log)
    print(f"OpenRouter ответил. Лог: {path}")


def evaluate(agent, path, variant):
    passed = 0
    empty_responses = 0
    with path.open("x", encoding="utf-8") as log:
        print(f"Модель: {agent.api.model}\nПромпт: {variant}", file=log)
        for question, tool, status, count in SCENARIOS:
            agent.history.clear()
            try:
                turn = agent.ask(question, lambda _: None)
            except EmptyModelResponse as error:
                empty_responses += 1
                print(f"\nВопрос: {question}\nОшибка ответа: {error}", file=log, flush=True)
                continue
            except (RuntimeError, ValueError) as error:
                print(f"\nВопрос: {question}\nОшибка ответа: {error}", file=log, flush=True)
                raise
            result = turn.result or {}
            ok = (turn.tool, result.get("status", ""), result.get("transaction_count")) == (
                tool, status, count
            )
            passed += ok
            print(
                f"\nВопрос: {question}\nОжидание: {tool or 'без функции'}, {status}, {count}"
                f"\nВызов: {turn.tool or 'без функции'}\nРезультат: {turn.result}"
                f"\nОтвет: {turn.answer}\nПроверка вызова и результата: {'OK' if ok else 'FAIL'}",
                file=log,
                flush=True,
            )
        if empty_responses:
            print(f"\nСценариев без текста: {empty_responses}", file=log)
        print(f"\nИтого: {passed}/{len(SCENARIOS)}", file=log)
    print(f"{passed}/{len(SCENARIOS)}. Лог: {path}")
    if empty_responses:
        raise RuntimeError(f"Некоторые сценарии завершились без текста: {empty_responses}.")


def repl(agent):
    print("TON-ассистент. /reset очищает историю, /exit завершает чат.")
    while True:
        try:
            question = input("Вы> ").strip()
            if question == "/exit":
                break
            if question == "/reset":
                agent.history.clear()
                print("История очищена.")
                continue
            if question:
                print("Агент> ", end="", flush=True)
                try:
                    agent.ask(question, lambda chunk: print(chunk, end="", flush=True))
                except (RuntimeError, ValueError) as error:
                    print(error, end="")
                print()
        except (EOFError, KeyboardInterrupt):
            print()
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("local", "codex", "openrouter"), default="local")
    parser.add_argument("--base-url", default=os.getenv("TON_LLM_BASE_URL"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", choices=("baseline", "improved"), default="improved")
    parser.add_argument("--request-delay", type=int, metavar="SECONDS",
                        help="пауза между запросами полного прогона OpenRouter (по умолчанию 4)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--chat-only", action="store_true")
    mode.add_argument("--evaluate", type=Path, metavar="LOG")
    mode.add_argument("--smoke", type=Path, metavar="LOG", help="один запрос к OpenRouter")
    args = parser.parse_args()
    if args.provider == "openrouter":
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            parser.error("Для OpenRouter задай переменную OPENROUTER_API_KEY.")
        url = "https://openrouter.ai/api/v1"
        if args.base_url and args.base_url.rstrip("/") != url:
            parser.error("В режиме OpenRouter используется официальный API OpenRouter.")
    else:
        key = ""
        url = args.base_url or "http://127.0.0.1:8080/v1"
    if args.smoke and args.provider != "openrouter":
        parser.error("--smoke используется вместе с --provider openrouter.")
    log = args.evaluate or args.smoke
    if log and log.exists():
        parser.error("Файл лога уже существует. Укажи новое имя.")
    full_openrouter = args.provider == "openrouter" and args.evaluate is not None
    if args.request_delay is not None and (not full_openrouter or not 1 <= args.request_delay <= 60):
        parser.error("--request-delay: от 1 до 60 секунд, только для полного прогона OpenRouter.")
    delay = (args.request_delay or 4) if full_openrouter else 0
    api = (
        CodexCLI(args.model) if args.provider == "codex"
        else ChatAPI(url, args.model, key, request_delay=delay)
    )
    try:
        if args.smoke:
            smoke_openrouter(api, args.smoke)
        else:
            agent = Agent(api, args.prompt, args.chat_only)
            if args.evaluate:
                evaluate(agent, args.evaluate, args.prompt)
            else:
                repl(agent)
    except (RuntimeError, OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
