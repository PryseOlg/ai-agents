"""Граф одного хода диалога TON-ассистента."""

from dataclasses import asdict
from pathlib import Path
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from lab02.agent import TonMemoryAgent, confirmed_facts
from lab02.memory import FileFactMemory
from lab03.agent import ANSWER, EXPLANATION_REQUEST, SUMMARY
from lab03.dialogue import DialogueMemory, Exchange
from lab03.window_tool import SaveAggregationWindow, WINDOW_REQUEST
from lab04.agent import FOLLOW_UP, MORE_EXPLANATIONS, NO_CONTEXT, RAG_ANSWER, REFERENCE
from lab04.retrieval import ReferenceIndex


class TurnInput(TypedDict):
    text: str


class Source(TypedDict):
    title: str
    text: str
    target: str
    score: float


class ExchangeData(TypedDict):
    user: str
    answer: str


class TurnState(TurnInput, total=False):
    route: Literal["retrieve", "window", "tool", "dialogue"]
    question: str
    topic: str
    search_topic: str
    query: str
    sources: list[Source]
    answer: str
    recent: list[ExchangeData]
    summary: str


class TonGraphAgent:
    def __init__(self, model, index: ReferenceIndex, memory_path: Path, size: int = 2):
        self.model = model
        self.index = index
        self.memory_path = memory_path
        self.summarize = SUMMARY | model.bind(max_tokens=200) | StrOutputParser()
        self.size = DialogueMemory(self.summarize, size).size
        self.dialogue_answer = ANSWER | model | StrOutputParser()
        self.reference_answer = RAG_ANSWER | model | StrOutputParser()

        builder = StateGraph(TurnState, input_schema=TurnInput)
        builder.add_node("prepare", self._prepare)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("rag_answer", self._rag_answer)
        builder.add_node("no_sources", self._no_sources)
        builder.add_node("window", self._window)
        builder.add_node("tool", self._tool)
        builder.add_node("dialogue", self._dialogue)
        builder.add_node("remember", self._remember)

        builder.add_edge(START, "prepare")
        builder.add_conditional_edges("prepare", lambda state: state["route"], {
            "retrieve": "retrieve", "window": "window", "tool": "tool", "dialogue": "dialogue",
        })
        builder.add_conditional_edges(
            "retrieve", lambda state: bool(state["sources"]),
            {True: "rag_answer", False: "no_sources"},
        )
        for terminal in ("rag_answer", "no_sources", "window", "tool", "dialogue"):
            builder.add_edge(terminal, "remember")
        builder.add_edge("remember", END)
        self.graph = builder.compile(checkpointer=InMemorySaver())

    def _memory(self, config: RunnableConfig) -> FileFactMemory:
        return FileFactMemory(self.memory_path, config["configurable"]["thread_id"])

    @staticmethod
    def _prepare(state: TurnState) -> dict:
        text = state["text"].strip()
        if not text:
            raise ValueError("Введи сообщение.")
        question = text
        if REFERENCE.match(text):
            parts = text.split(maxsplit=1)
            if len(parts) == 1:
                raise ValueError("После /rag укажи вопрос.")
            question = parts[1]
            route = "retrieve"
        elif WINDOW_REQUEST.match(text):
            route = "window"
        elif text.startswith("/"):
            route = "tool"
        elif (EXPLANATION_REQUEST.match(text) or MORE_EXPLANATIONS.match(text)
              or (state.get("topic") and FOLLOW_UP.match(text))):
            route = "retrieve"
        else:
            route = "dialogue"
        return {
            "text": text, "question": question, "route": route,
            "query": "", "search_topic": "", "sources": [], "answer": "",
        }

    def _retrieve(self, state: TurnState) -> dict:
        question = state["question"]
        topic = state.get("topic", "") if FOLLOW_UP.match(question) else ""
        query = f"{topic}\nУточнение: {question}" if topic else question
        sources = [
            {"title": hit.fragment.title, "text": hit.fragment.text,
             "target": "../lab04/" + hit.fragment.target, "score": hit.score}
            for hit in self.index.search(query)
        ]
        return {"query": query, "search_topic": topic, "sources": sources}

    def _rag_answer(self, state: TurnState, config: RunnableConfig) -> dict:
        sources = state["sources"]
        context = "\n\n".join(f"{item['title']}\n{item['text']}" for item in sources)
        answer = self.reference_answer.invoke({
            "topic": state["search_topic"] or "Первый вопрос по этой теме.",
            "question": state["question"],
            "level": self._memory(config).load().level or "не указан",
            "context": context,
        }).strip()
        if not answer:
            raise RuntimeError("Модель вернула пустой ответ по справочнику.")
        links = "\n".join(f"- [{source['title']}]({source['target']})" for source in sources)
        return {"answer": f"{answer}\n\nФрагменты справочника\n{links}"}

    @staticmethod
    def _no_sources(state: TurnState) -> dict:
        return {"answer": NO_CONTEXT}

    def _window(self, state: TurnState, config: RunnableConfig) -> dict:
        result = SaveAggregationWindow(self._memory(config)).invoke({"request": state["text"]})
        return {"answer": result}

    def _tool(self, state: TurnState, config: RunnableConfig) -> dict:
        agent = TonMemoryAgent(self.model, self._memory(config))
        return {"answer": agent.ask(state["text"])}

    def _dialogue(self, state: TurnState, config: RunnableConfig) -> dict:
        text = state["text"]
        memory = self._memory(config)
        extracted = TonMemoryAgent(self.model, memory).fact_chain.invoke({"text": text})
        profile = memory.save(confirmed_facts(extracted, text))
        recent = []
        for item in state.get("recent", []):
            recent.extend([("human", item["user"]), ("ai", item["answer"])])
        answer = self.dialogue_answer.invoke({
            "text": text,
            "facts": profile.model_dump_json(exclude_none=True),
            "recent": recent,
            "summary": state.get("summary") or "Пока пусто.",
            "instruction": "Ответь на реплику, используя профиль и ход беседы.",
        }).strip()
        if not answer:
            raise RuntimeError("Модель не вернула ответ.")
        return {"answer": answer}

    def _remember(self, state: TurnState) -> dict:
        dialogue = DialogueMemory(self.summarize, self.size)
        dialogue.recent = [Exchange(**item) for item in state.get("recent", [])]
        dialogue.summary = state.get("summary", "")
        dialogue.append(state["text"], state["answer"])
        return {
            "recent": [asdict(item) for item in dialogue.recent],
            "summary": dialogue.summary,
            "topic": (state["search_topic"] or state["question"]) if state["sources"] else "",
        }
