"""Две цепочки LangChain для извлечения фактов и ответа."""

import json
import re
from contextlib import contextmanager
from typing import Literal

import httpx
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict

from lab01.ton_tools import TonTools
from lab02.memory import FileFactMemory, Profile

EXTRACTION = ChatPromptTemplate.from_messages([
    ("system", """Извлеки новые факты о самом пользователе, явно сказанные в его сообщении.
Поля: name — имя, stack — стек, level — уровень, goal — цель,
dataset — ID выбранной выборки, timezone — часовой пояс, window_minutes — окно агрегации в минутах.
Для каждого факта верни field, value и evidence. value копируй из сообщения.
В поле window_minutes верни только число как строку.
evidence — точная цитата утвердительной части сообщения, которая подтверждает значение.
Разделяй поля: «Мой стек Python. Моя цель — изучить TON» даёт стек Python и цель «изучить TON».
Из вопросов, предположений, отрицаний и сведений о других людях факты не извлекай.
Если пользователь только спрашивает, что о нём сохранено, верни пустой список changes."""),
    ("human", "Что ты запомнил про моё окно?"),
    AIMessage(content='{"changes": []}'),
    ("human", "Меня зовут Ирина. Мой стек C# и SQL. Мой уровень средний. "
              "Моя цель — изучить агрегацию. Моя выборка выборка-B. "
              "Мой часовой пояс Europe/Moscow. Окно агрегации — 30 минут."),
    AIMessage(content=json.dumps({"changes": [
        {"field": "name", "value": "Ирина", "evidence": "Меня зовут Ирина"},
        {"field": "stack", "value": "C# и SQL", "evidence": "Мой стек C# и SQL"},
        {"field": "level", "value": "средний", "evidence": "Мой уровень средний"},
        {"field": "goal", "value": "изучить агрегацию", "evidence": "Моя цель — изучить агрегацию"},
        {"field": "dataset", "value": "выборка-B", "evidence": "Моя выборка выборка-B"},
        {"field": "timezone", "value": "Europe/Moscow", "evidence": "Мой часовой пояс Europe/Moscow"},
        {"field": "window_minutes", "value": "30", "evidence": "Окно агрегации — 30 минут"},
    ]}, ensure_ascii=False)),
    ("human", "{text}"),
])

ANSWER = ChatPromptTemplate.from_messages([
    ("system", """Ты учебный ассистент исследователя транзакций TON. Отвечай кратко и по-русски.
При вопросе о настройках или профиле опирайся на сохранённые факты и не выдумывай значения.
Если факт отсутствует, сообщи об этом. При запросе сводки профиля перечисли запрошенные поля.
Если пользователь сообщил сведения о себе, перечисли значения из блока сохранённых фактов с понятными подписями.
Если профиль пуст, сообщи об этом. Пиши сразу ответ пользователю."""),
    ("human", "Сохранённые факты JSON:\n{facts}\n\nСообщение:\n{text}"),
])


class FactChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: Literal["name", "stack", "level", "goal", "dataset", "timezone", "window_minutes"]
    value: str
    evidence: str


class FactChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")
    changes: list[FactChange]


def confirmed_facts(extracted: FactChanges, text: str) -> Profile:
    facts = {}
    for item in extracted.changes:
        evidence = item.evidence.strip()
        value = item.value.strip()
        if not evidence or not value or evidence not in text or "?" in evidence:
            continue
        if item.field == "window_minutes":
            if re.fullmatch(r"[0-9]{1,5}", value) and re.search(
                rf"(?<!\d){value}\s*мин", evidence, re.IGNORECASE
            ) and int(value) > 0:
                facts[item.field] = int(value)
        elif value.casefold() in evidence.casefold():
            facts[item.field] = value
    return Profile.model_validate(facts)


@contextmanager
def local_chat_model(base_url: str, model: str):
    with httpx.Client(trust_env=False) as client:
        yield ChatOpenAI(
            model=model, base_url=base_url, api_key="local",
            temperature=0, max_tokens=700, timeout=60, max_retries=0,
            use_responses_api=False, http_client=client, http_socket_options=(),
        )


class TonMemoryAgent:
    def __init__(self, model: ChatOpenAI, memory: FileFactMemory):
        self.memory = memory
        self.profile = memory.load()
        self.tools = TonTools()
        self.fact_chain = EXTRACTION | model.with_structured_output(
            FactChanges, method="json_schema", strict=True
        )
        self.answer_chain = ANSWER | model | StrOutputParser()

    def ask(self, text: str) -> str:
        text = text.strip()
        if not text:
            raise ValueError("Введи сообщение.")

        parts = text.split()
        command, args = parts[0], parts[1:]
        if command == "/sample" and not args:
            return json.dumps(self.tools.get_sample_info(), ensure_ascii=False)
        if command == "/period" and len(args) == 2:
            start, end = args
            result = self.tools.run("check_period", {"start_utc": start, "end_utc": end})
            if result["status"] == "covered":
                return (
                    f"Интервал [{start}, {end}) входит в покрытие. "
                    f"Транзакций: {result['transaction_count']}."
                )
            return json.dumps(result, ensure_ascii=False)
        if command.startswith("/"):
            raise ValueError("Команды: /sample, /period НАЧАЛО_UTC КОНЕЦ_UTC или /exit.")

        extracted = self.fact_chain.invoke({"text": text})
        self.profile = self.memory.save(confirmed_facts(extracted, text))
        answer = self.answer_chain.invoke({
            "facts": self.profile.model_dump_json(exclude_none=True),
            "text": text,
        }).strip()
        if not answer:
            raise RuntimeError("Модель не вернула текст ответа.")
        return answer
