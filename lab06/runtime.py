"""Сервисы диалога ЛР 5 для узла Langflow."""

import atexit
from contextlib import ExitStack
from functools import lru_cache
import os
from pathlib import Path

import httpx

from lab02.agent import local_chat_model
from lab02.memory import FileFactMemory
from lab04.retrieval import LocalEmbeddings, ReferenceIndex
from lab05.graph import TonGraphAgent


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "name": "Имя", "stack": "Стек", "level": "Уровень", "goal": "Цель",
    "dataset": "Выборка", "timezone": "Часовой пояс", "window_minutes": "Окно (мин)",
}
QUESTIONS = {
    "name": "Как вас зовут?",
    "level": "Какой у вас уровень работы с данными?",
    "goal": "Какая у вас цель в исследовании TON?",
}


def profile_path() -> Path:
    return Path(os.getenv("TON_PROFILE_PATH", str(ROOT / ".runtime" / "lab06" / "profiles.json")))


@lru_cache(maxsize=1)
def conversation_graph():
    with ExitStack() as stack:
        client = stack.enter_context(httpx.Client(timeout=60, trust_env=False))
        model = stack.enter_context(local_chat_model(
            os.getenv("TON_LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
            os.getenv("TON_LLM_MODEL", "qwen2.5-3b"),
        ))
        index = ReferenceIndex(LocalEmbeddings(
            client, os.getenv("TON_EMBED_BASE_URL", "http://127.0.0.1:8083/v1"),
            os.getenv("TON_EMBED_MODEL", "qwen3-embed"),
        ))
        graph = TonQuestionnaire(model, index, profile_path()).graph
        atexit.register(stack.pop_all().close)
    return graph


def next_question(facts: dict) -> str:
    return next((question for field, question in QUESTIONS.items() if field not in facts), "")


class TonQuestionnaire(TonGraphAgent):
    def _dialogue(self, state, config):
        memory = self._memory(config)
        before = memory.load().model_dump(exclude_none=True)
        result = super()._dialogue(state, config)
        after = memory.load().model_dump(exclude_none=True)
        if after == before:
            return result
        changes = [f"{LABELS[key]}: {value}" for key, value in after.items() if before.get(key) != value]
        response = "Запомнил. " + ". ".join(changes) + "."
        question = next_question(after)
        return {"answer": f"{response}\n\n{question}" if question else response}


def answer(text: str, session: str) -> tuple[str, dict]:
    text = text.strip()
    if text == "/profile":
        facts = FileFactMemory(profile_path(), session).load().model_dump(exclude_none=True)
        profile = "\n".join(f"- {LABELS[field]}: {value}" for field, value in facts.items()) or "Профиль пока пуст."
        followup = next_question(facts)
        return (f"{profile}\n\n{followup}" if followup else profile), {}
    state = conversation_graph().invoke({"text": text}, {"configurable": {"thread_id": session}})
    search = {}
    if state["route"] == "retrieve":
        search = {
            "topic": state["search_topic"],
            "query": state["query"],
            "sources": [
                {"title": source["title"], "target": source["target"], "score": round(source["score"], 4)}
                for source in state["sources"]
            ],
        }
    return state["answer"], search
