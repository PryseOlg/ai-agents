"""Сценарий локального прогона через API Langflow."""

import argparse
import json
from pathlib import Path

import httpx

from lab06.setup_flow import ENDPOINT, call


BATCH = (
    "/batch 2026-12-01T00:00:00Z 2026-12-01T00:15:00Z; "
    "2026-12-01T00:15:00Z 2026-12-01T00:30:00Z; "
    "2026-12-03T00:00:00Z 2026-12-03T00:15:00Z"
)


def run(client, text, session_id, expected_output, *, diagnostics=None):
    payload = call(client, "POST", f"/api/v1/run/{ENDPOINT}", json={
        "input_value": text, "input_type": "chat",
        "output_type": "debug" if diagnostics is not None else "chat",
        "session_id": session_id,
    })
    nodes = {node["component_id"]: node for turn in payload["outputs"] for node in turn["outputs"]}
    chat = {name: node.get("results", {}).get("message", {}).get("text")
            for name, node in nodes.items() if name.startswith("ChatOutput-")}
    assert [name for name, message in chat.items() if message] == [expected_output], chat
    if diagnostics is not None:
        diagnostics.update(nodes)
        router = nodes["ConditionalRouter-route"]["outputs"]
        chosen = "true_result" if expected_output == "ChatOutput-batch-chat" else "false_result"
        assert [branch for branch, output in router.items() if output["message"]] == [chosen], router
    return chat[expected_output]


def show_search(diagnostics, topic, question):
    logs = diagnostics["TonConversation-dialogue"]["logs"]["response"]
    search = json.loads(next(log["message"] for log in logs if log["name"] == "RAG"))
    expected_query = f"{topic}\nУточнение: {question}" if topic else question
    assert search["topic"] == topic and search["query"] == expected_query, search
    query = "\n".join("> " + line for line in search["query"].splitlines())
    sources = "\n".join(
        f"- [{source['title']}]({source['target']}) · {source['score']:.4f}"
        for source in search["sources"]
    )
    return f"Маршрут If-Else: False. Запрос, переданный в поиск\n\n{query}\n\n{sources}"


def show_batch(diagnostics):
    mcp_rows = diagnostics["MCPTools-mcp"]["outputs"]["response"]["message"]
    batch_rows = diagnostics["BatchRunComponent-batch"]["outputs"]["batch_results"]["message"]
    assert len(mcp_rows) == len(batch_rows) == 3
    assert [(row["status"], row["transaction_count"]) for row in mcp_rows] == [
        ("covered", 2), ("covered", 1), ("outside_coverage", None),
    ]
    lines = [
        "Маршрут If-Else: True. Строки из выходов MCP Tools и Batch Run.",
        "",
        "| Строка | Статус MCP | Число MCP | Комментарий Batch Run |",
        "| ---: | --- | ---: | --- |",
    ]
    for original, processed in zip(mcp_rows, batch_rows, strict=True):
        assert all(processed[key] == original[key] for key in original)
        assert "review" not in original and processed["review"].strip()
        count = "—" if original["transaction_count"] is None else str(int(original["transaction_count"]))
        review = " ".join(processed["review"].splitlines()).replace("|", "\\|")
        lines.append(f"| {original['number']} | {original['status']} | {count} | {review} |")
    return "\n".join(lines)


def record(blocks, title, question, answer):
    quote = "\n".join("> " + line if line else ">" for line in answer.strip().splitlines())
    blocks.append(f"### {title}\n\n`{question}`\n\n{quote}")


def before_restart(client, session):
    blocks = [
        "# Локальный прогон TON Assistant",
        "Запросы выполнил API Langflow 1.14.1. Для диалога и Batch Run использовалась Qwen2.5-3B, "
        "для поиска — Qwen3-Embedding-0.6B.",
        "## До перезапуска\n\nОбычные реплики завершились узлом «Ответ диалога». "
        "Команда `/batch` завершилась узлом «Пакетный ответ».",
    ]
    direct = "Как считать активные адреса в ton_demo?"
    for title, text, expected in (
        ("Начало анкеты", "/profile", "Как вас зовут?"),
        ("Имя и следующий вопрос", "Меня зовут Марина.", "Какой у вас уровень работы с данными?"),
        ("Уровень и следующий вопрос", "Мой уровень начальный.", "Какая у вас цель в исследовании TON?"),
        ("Цель", "Моя цель — изучить активные адреса TON.", ""),
        ("Справочный вопрос", direct, "#активные-адреса"),
        ("Уточнение по той же теме", "А если он был отправителем в одной транзакции и получателем в другой за тот же интервал, считать его дважды?", "один раз"),
    ):
        diagnostics = {}
        answer = run(client, text, session, "ChatOutput-chat", diagnostics=diagnostics)
        assert expected in answer, (text, answer)
        if title.startswith("Уточнение"):
            assert "#адрес-в-двух-ролях" in answer
        record(blocks, title, text, answer)
        if text == direct or title.startswith("Уточнение"):
            blocks.append(show_search(diagnostics, "" if text == direct else direct, text))
    diagnostics = {}
    answer = run(client, BATCH, session, "ChatOutput-batch-chat", diagnostics=diagnostics)
    for expected in ("транзакций: 2.", "транзакций: 1.", "outside_coverage"):
        assert expected in answer, answer
    record(blocks, "Три периода через FastMCP и Batch Run", BATCH, answer)
    blocks.append(show_batch(diagnostics))
    partial_reply = "Меня зовут Ирина."
    partial = run(client, partial_reply, session + "-partial", "ChatOutput-chat")
    assert "Какой у вас уровень работы с данными?" in partial
    record(blocks, "Незавершённая анкета в отдельном потоке", partial_reply, partial)
    return blocks


def after_restart(client, session):
    answer = run(client, "/profile", session, "ChatOutput-chat")
    for value in ("Марина", "начальный", "изучить активные адреса TON"):
        assert value in answer, answer
    assert "?" not in answer, answer
    isolated = run(client, "/profile", session + "-new", "ChatOutput-chat")
    assert "Профиль пока пуст" in isolated and "Марина" not in isolated, isolated
    blocks = ["## После перезапуска\n\nLangflow запущен заново с прежним каталогом состояния."]
    record(blocks, "Тот же поток", "/profile", answer)
    partial = run(client, "/profile", session + "-partial", "ChatOutput-chat")
    assert "Ирина" in partial and "Какой у вас уровень работы с данными?" in partial
    assert "Как вас зовут?" not in partial
    record(blocks, "Продолжение незавершённой анкеты", "/profile", partial)
    record(blocks, "Новый поток", "/profile", isolated)
    return blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("before", "after"))
    parser.add_argument("--session", required=True, help="Новый ID для before, тот же ID для after.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with httpx.Client(base_url="http://127.0.0.1:7860", trust_env=False, timeout=180) as client:
        blocks = (before_restart if args.phase == "before" else after_restart)(client, args.session)
    result = "\n\n".join(blocks) + "\n"
    if args.output:
        with args.output.open("a" if args.phase == "after" else "w", encoding="utf-8", newline="\n") as file:
            if args.phase == "after":
                file.write("\n")
            file.write(result)
    print(result, end="")


if __name__ == "__main__":
    main()
