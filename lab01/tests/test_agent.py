import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler

from agent import (
    Agent, ChatAPI, EmptyModelResponse, SCENARIOS, Turn, evaluate, main, parse_call, repl,
    smoke_openrouter,
)


def sse(*tokens):
    rows = [
        "data: " + json.dumps({"choices": [{"delta": {"content": token}}]})
        for token in tokens
    ]
    return io.BytesIO(("\n\n".join([": keepalive", *rows, "data: [DONE]"]) + "\n").encode())


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = Agent(ChatAPI("http://127.0.0.1:8080/v1", "test-model", ""))
        self.output = []

    def test_manual_tool_cycle_with_split_prefix(self):
        with patch(
            "agent.urlopen",
            side_effect=[
                sse("T", "OOL ", '{"name":"get_sample_info","args":{}}'),
                sse("В выборке ", "шесть записей."),
            ],
        ) as http:
            turn = self.agent.ask("Покажи выборку.", self.output.append)

        self.assertEqual(turn.tool, "get_sample_info")
        self.assertEqual(turn.result["transaction_count"], 6)
        self.assertEqual(self.output, ["В выборке ", "шесть записей."])
        first, second = (json.loads(call.args[0].data) for call in http.call_args_list)
        self.assertNotIn("tools", first)
        self.assertNotIn("tool_choice", first)
        self.assertTrue(first["stream"])
        self.assertIn('"transaction_count": 6', second["messages"][-1]["content"])
        self.assertEqual([role["role"] for role in self.agent.history], ["user", "assistant"])

    @patch("agent.urlopen")
    def test_plain_response_is_streamed_and_retained_in_history(self, http):
        http.side_effect = [sse("Привет", "!"), sse("Помню.")]
        self.agent.ask("Привет!", self.output.append)
        self.assertEqual(self.output, ["Привет", "!"])
        self.agent.ask("Помнишь приветствие?", self.output.append)
        payload = json.loads(http.call_args.args[0].data)
        self.assertEqual(payload["messages"][2], {"role": "assistant", "content": "Привет!"})

    @patch("agent.TonTools.run")
    @patch("agent.urlopen", side_effect=lambda *args, **kwargs: sse("TOOL {"))
    def test_invalid_tool_json_is_not_executed(self, http, run):
        turn = self.agent.ask("Проверь выборку.", self.output.append)
        self.assertEqual(turn.result["status"], "invalid_call")
        self.assertEqual(http.call_count, 1)
        run.assert_not_called()

    def test_parser_requires_one_object_with_object_arguments(self):
        self.assertEqual(parse_call('TOOL {"name":"get_sample_info","args":{}}'),
                         ("get_sample_info", {}))
        for payload in (
            "[]", '{"name": "get_sample_info"}', '{"name": [], "args": {}}',
            '{"name": "get_sample_info", "args": []}',
            '{"name": "get_sample_info", "args": {}}\nTOOL {}',
        ):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_call("TOOL " + payload)

    @patch("agent.TonTools.run")
    @patch("agent.urlopen", side_effect=lambda *args, **kwargs: sse("TOOL {}"))
    def test_chat_only_treats_tool_like_text_as_plain_text(self, http, run):
        chat = Agent(self.agent.api, chat_only=True)
        self.assertEqual(chat.ask("Привет!", self.output.append), Turn("TOOL {}"))
        self.assertEqual(http.call_count, 1)
        run.assert_not_called()

    @patch("agent.urlopen", side_effect=lambda *args, **kwargs: sse())
    def test_empty_stream_reports_error_without_adding_incomplete_turn(self, _http):
        with self.assertRaisesRegex(RuntimeError, "без текста"):
            self.agent.ask("Привет!", self.output.append)
        self.assertEqual(self.agent.history, [])

    @patch("agent.urlopen")
    def test_repl_resets_history_and_exits(self, http):
        http.side_effect = [sse("Первый ответ."), sse("Второй ответ.")]
        output = io.StringIO()
        with patch("builtins.input", side_effect=["Первый вопрос", "/reset", "Второй", "/exit"]):
            with redirect_stdout(output):
                repl(self.agent)
        first_turn_after_reset = json.loads(http.call_args.args[0].data)["messages"]
        self.assertEqual([item["role"] for item in first_turn_after_reset], ["system", "user"])
        self.assertIn("История очищена.", output.getvalue())

    def test_evaluation_log_records_scores_without_overwriting(self):
        answers = []
        for _, tool, status, count in SCENARIOS:
            result = {}
            if status:
                result["status"] = status
            if count is not None:
                result["transaction_count"] = count
            answers.append(Turn("Учебный ответ.", tool, result or None))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            with patch.object(self.agent, "ask", side_effect=answers), redirect_stdout(io.StringIO()):
                evaluate(self.agent, path, "improved")
            content = path.read_text(encoding="utf-8")
            self.assertIn(f"Итого: {len(SCENARIOS)}/{len(SCENARIOS)}", content)
            self.assertIn("Учебный ответ.", content)
            with self.assertRaises(FileExistsError):
                evaluate(self.agent, path, "baseline")
            self.assertEqual(path.read_text(encoding="utf-8"), content)


    def test_evaluation_continues_and_marks_incomplete_run(self):
        outcomes = [
            EmptyModelResponse("Сервер модели завершил запрос без текста."),
            *[Turn("Ответ.", name, {
                **({"status": status} if status else {}),
                **({"transaction_count": count} if count is not None else {}),
            }) for _, name, status, count in SCENARIOS[1:]],
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            with patch.object(self.agent, "ask", side_effect=outcomes), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "завершились без текста: 1"):
                    evaluate(self.agent, path, "improved")
            content = path.read_text(encoding="utf-8")
            self.assertIn(f"Итого: {len(SCENARIOS) - 1}/{len(SCENARIOS)}", content)
            self.assertIn("Вопрос: Привет!\nОшибка ответа:", content)
            self.assertIn("Сценариев без текста: 1", content)


class OpenRouterTests(unittest.TestCase):
    def test_full_run_waits_between_tool_call_and_observation(self):
        api = ChatAPI("https://openrouter.ai/api/v1", "test/free", "unit-test-token", request_delay=4)
        agent = Agent(api)
        with patch("agent.monotonic", return_value=100), patch("agent.sleep") as pause, patch(
            "agent.urlopen",
            side_effect=[sse('TOOL {"name":"get_sample_info","args":{}}'), sse("Шесть записей.")],
        ) as http:
            turn = agent.ask("Покажи выборку.", lambda _: None)
        self.assertEqual(turn.result["transaction_count"], 6)
        self.assertEqual(http.call_count, 2)
        pause.assert_called_once_with(4)

    def test_full_run_retries_http_429_only_once_after_server_delay(self):
        url = "https://openrouter.ai/api/v1/chat/completions"
        api = ChatAPI("https://openrouter.ai/api/v1", "test/free", "unit-test-token", request_delay=4)
        first = HTTPError(url, 429, "limited", {"Retry-After": "12"}, None)
        second = HTTPError(url, 429, "limited", {"Retry-After": "25"}, None)
        with patch("agent.monotonic", side_effect=[100, 112, 112]), patch("agent.sleep") as pause, patch(
            "agent.urlopen", side_effect=[first, second]
        ) as http:
            with self.assertRaisesRegex(RuntimeError, "подождать 25 с"):
                list(api.stream([]))
        pause.assert_called_once_with(12)
        self.assertEqual(http.call_count, 2)

    def test_full_run_does_not_retry_without_a_short_retry_after(self):
        url = "https://openrouter.ai/api/v1/chat/completions"
        for headers in ({}, {"Retry-After": "3600"}):
            with self.subTest(headers=headers):
                api = ChatAPI(
                    "https://openrouter.ai/api/v1", "test/free", "unit-test-token", request_delay=4
                )
                error = HTTPError(url, 429, "limited", headers, None)
                with patch("agent.sleep") as pause, patch("agent.urlopen", side_effect=error) as http:
                    with self.assertRaisesRegex(RuntimeError, "HTTP 429"):
                        list(api.stream([]))
                pause.assert_not_called()
                http.assert_called_once()

    @patch("agent.urlopen")
    def test_smoke_sends_exactly_one_request(self, http):
        payload = {"choices": [{"message": {"content": "Привет!"}, "finish_reason": "stop"}]}
        http.return_value = io.BytesIO(json.dumps(payload).encode())
        api = ChatAPI("https://openrouter.ai/api/v1", "test/free", "unit-test-token")
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory) / "smoke.log"
            smoke_openrouter(api, path)
            self.assertIn("Проверка API: OK", path.read_text(encoding="utf-8"))
        http.assert_called_once()
        self.assertFalse(json.loads(http.call_args.args[0].data)["stream"])

    @patch("agent.urlopen")
    def test_smoke_records_rate_limit_without_retrying(self, http):
        url = "https://openrouter.ai/api/v1/chat/completions"
        http.side_effect = HTTPError(url, 429, "private payload", {"Retry-After": "62"}, None)
        api = ChatAPI("https://openrouter.ai/api/v1", "test/free", "unit-test-token")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "smoke.log"
            with self.assertRaisesRegex(RuntimeError, "подождать 62 с"):
                smoke_openrouter(api, path)
            observed = path.read_text(encoding="utf-8")
            self.assertIn("Ошибка ответа: HTTP 429", observed)
            self.assertNotIn("private payload", observed)
        http.assert_called_once()

    @patch("agent.urlopen")
    def test_stream_rate_limit_does_not_trigger_the_empty_response_retry(self, http):
        payload = {"error": {"code": 429, "message": "private payload"}}
        stream = io.BytesIO(("data: " + json.dumps(payload) + "\n\n").encode())
        stream.headers = {"Retry-After": "Thu, 24 Dec 2026 12:12:00 GMT"}
        http.return_value = stream
        api = ChatAPI("https://openrouter.ai/api/v1", "test/free", "unit-test-token")
        with self.assertRaisesRegex(RuntimeError, "2026-12-24T12:12:00"):
            list(api.stream([]))
        http.assert_called_once()

    @patch("agent.urlopen")
    def test_retries_reasoning_only_stream_with_more_tokens_and_buffered_json(self, http):
        reasoning_only = {
            "choices": [{"delta": {"reasoning": "private reasoning"}, "finish_reason": "length"}],
        }
        stream = io.BytesIO(("data: " + json.dumps(reasoning_only) + "\n\ndata: [DONE]\n").encode())
        full_response = {"choices": [{"message": {"content": "Готово."}, "finish_reason": "stop"}]}
        http.side_effect = [stream, io.BytesIO(json.dumps(full_response).encode())]
        api = ChatAPI("https://openrouter.ai/api/v1", "test/free", "unit-test-token")
        self.assertEqual(list(api.stream([])), ["Готово."])
        first, second = (json.loads(call.args[0].data) for call in http.call_args_list)
        self.assertTrue(first["stream"])
        self.assertFalse(second["stream"])
        self.assertGreater(second["max_tokens"], first["max_tokens"])

    @patch("agent.urlopen")
    def test_keeps_finish_reason_when_retry_is_also_empty(self, http):
        full_response = {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
        http.side_effect = [sse(), io.BytesIO(json.dumps(full_response).encode())]
        api = ChatAPI("https://openrouter.ai/api/v1", "test/free", "unit-test-token")
        with self.assertRaisesRegex(EmptyModelResponse, "Причина завершения: length"):
            list(api.stream([]))
        self.assertEqual(http.call_count, 2)

    @patch("agent.urlopen", side_effect=lambda *args, **kwargs: sse("Ответ"))
    def test_cli_sends_token_in_header_to_official_endpoint(self, http):
        # Синтетический токен — тест изолирован от окружения и сети.
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "unit-test-token"}, clear=True):
            with patch("sys.argv", ["agent.py", "--provider", "openrouter", "--model", "test/free"]):
                with patch("builtins.input", side_effect=["Привет!", "/exit"]):
                    with redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(main(), 0)
        request = http.call_args.args[0]
        self.assertEqual(request.full_url, "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer unit-test-token")
        self.assertNotIn("unit-test-token", output.getvalue())
        self.assertNotIn(b"unit-test-token", request.data)
        redirect = HTTPRedirectHandler().redirect_request(
            request, None, 302, "Found", {}, "https://example.com/redirect"
        )
        self.assertIsNone(redirect.get_header("Authorization"))

    @patch("agent.urlopen")
    def test_missing_token_never_calls_the_network(self, http):
        with patch.dict("os.environ", {}, clear=True):
            with patch("sys.argv", ["agent.py", "--provider", "openrouter", "--model", "test/free"]):
                with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
                    main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("OPENROUTER_API_KEY", output.getvalue())
        http.assert_not_called()

    @patch("agent.urlopen")
    def test_custom_provider_url_is_rejected_before_network_request(self, http):
        args = ["agent.py", "--provider", "openrouter", "--model", "test/free",
                "--base-url", "https://example.com/v1"]
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "unit-test-token"}, clear=True):
            with patch("sys.argv", args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main()
        http.assert_not_called()

    @patch("agent.urlopen")
    def test_http_error_does_not_echo_authorization_or_response(self, http):
        url = "https://openrouter.ai/api/v1/chat/completions"
        http.side_effect = HTTPError(url, 401, "unit-test-token", None, None)
        api = ChatAPI("https://openrouter.ai/api/v1", "test-model", "unit-test-token")
        with self.assertRaisesRegex(RuntimeError, "^Сервер модели вернул HTTP 401\\.$"):
            list(api.stream([{"role": "user", "content": "Привет!"}]))


if __name__ == "__main__":
    unittest.main()
