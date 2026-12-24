"""Сценарий локального прогона через API Langflow."""

import argparse
from pathlib import Path

import httpx

from lab06.setup_flow import ENDPOINT, call


BATCH = (
    "/batch 2026-12-01T00:00:00Z 2026-12-01T00:15:00Z; "
    "2026-12-01T00:15:00Z 2026-12-01T00:30:00Z; "
    "2026-12-03T00:00:00Z 2026-12-03T00:15:00Z"
)


def run(client, text, session_id, expected_output):
    payload = call(client, "POST", f"/api/v1/run/{ENDPOINT}", json={
        "input_value": text, "input_type": "chat", "output_type": "chat", "session_id": session_id,
    })
    outputs = [(output["component_id"], output.get("results", {}).get("message", {}).get("text"))
               for turn in payload["outputs"] for output in turn["outputs"]]
    active = [(name, message) for name, message in outputs if message]
    assert [name for name, _ in active] == [expected_output], outputs
    return active[0][1]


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
    for title, text, expected in (
        ("Начало анкеты", "/profile", "Как вас зовут?"),
        ("Имя и следующий вопрос", "Меня зовут Марина.", "Какой у вас уровень работы с данными?"),
        ("Уровень и следующий вопрос", "Мой уровень начальный.", "Какая у вас цель в исследовании TON?"),
        ("Цель", "Моя цель — изучить активные адреса TON.", ""),
        ("Справочный вопрос", "Как считать активные адреса в ton_demo?", "#активные-адреса"),
        ("Уточнение по той же теме", "А если он был отправителем в одной транзакции и получателем в другой за тот же интервал, считать его дважды?", "один раз"),
    ):
        answer = run(client, text, session, "ChatOutput-chat")
        assert expected in answer, (text, answer)
        if title.startswith("Уточнение"):
            assert "#адрес-в-двух-ролях" in answer
        record(blocks, title, text, answer)
    answer = run(client, BATCH, session, "ChatOutput-batch-chat")
    for expected in ("транзакций: 2.", "транзакций: 1.", "outside_coverage"):
        assert expected in answer, answer
    record(blocks, "Три периода через FastMCP и Batch Run", BATCH, answer)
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
