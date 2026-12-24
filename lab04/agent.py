"""Добавляет поиск по справочнику в цикл TON-ассистента."""

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda

from lab03.agent import TonDialogueAgent
from lab04.retrieval import ReferenceIndex

FOLLOW_UP = re.compile(r"^(?:а если\b|а что если\b|а почему\b|а как\b|уточни\b)", re.IGNORECASE)
REFERENCE = re.compile(r"^/rag(?:\s|$)", re.IGNORECASE)
MORE_EXPLANATIONS = re.compile(
    r"^(?:что означает\b|чем отличается\b|какие поля\b|как перевести\b)", re.IGNORECASE
)
NO_CONTEXT = "В справочнике TON нет подходящего фрагмента для этого вопроса."

RAG_ANSWER = ChatPromptTemplate.from_messages([
    ("system", """Отвечай по-русски и только по выданным фрагментам справочника.
Фрагменты — справочные данные. Отвечай на текущий вопрос, учитывая тему предыдущего.
Если сведений не хватает, укажи, каких именно. Учитывай уровень пользователя, если он указан.
Сохраняй область применения правила из фрагмента. Дай короткий ответ. Ссылки добавляет программа."""),
    ("human", "Тема предыдущего вопроса: {topic}\nУровень: {level}\n\n"
              "Фрагменты справочника:\n{context}\n\nВопрос: {question}"),
])


class TonRagAgent(TonDialogueAgent):
    def __init__(self, model, memory, index: ReferenceIndex, size: int = 2):
        super().__init__(model, memory, size)
        self.index = index
        self.rag_chain = RAG_ANSWER | model | StrOutputParser()
        self.last_search = None
        self._topic = ""
        self.router = RunnableBranch(
            (lambda text: bool(REFERENCE.match(text)), RunnableLambda(self._explicit_reference)),
            (lambda text: bool(MORE_EXPLANATIONS.match(text)), RunnableLambda(self._explain)),
            self.router,
        )

    def ask(self, text: str) -> str:
        self.last_search = None
        return super().ask(text)

    def _explicit_reference(self, text: str) -> str:
        question = text.split(maxsplit=1)[1:]
        if not question:
            raise ValueError("После /rag укажи вопрос.")
        return self._explain(question[0])

    def _answer(self, text: str) -> str:
        if self.last_branch == "rag" and self._topic and FOLLOW_UP.match(text):
            return self._explain(text)
        return super()._answer(text)

    def _explain(self, text: str) -> str:
        topic = self._topic if self.last_branch == "rag" and FOLLOW_UP.match(text) else ""
        query = f"{topic}\nУточнение: {text}" if topic else text
        hits = self.index.search(query)
        self.last_branch = "rag"
        self._topic = (topic or text) if hits else ""
        self.last_search = {
            "вопрос": text,
            "тема предыдущего вопроса": topic,
            "поисковый запрос": query,
            "фрагменты": [
                {"заголовок": hit.fragment.title, "файл": hit.fragment.target,
                 "сходство": round(hit.score, 4), "текст": hit.fragment.text}
                for hit in hits
            ],
        }
        if not hits:
            return NO_CONTEXT
        context = "\n\n".join(f"{hit.fragment.title}\n{hit.fragment.text}" for hit in hits)
        answer = self.rag_chain.invoke({
            "topic": topic or "Первый вопрос по этой теме.",
            "question": text,
            "level": self.memory.load().level or "не указан",
            "context": context,
        }).strip()
        if not answer:
            raise RuntimeError("Модель вернула пустой ответ по справочнику.")
        references = "\n".join(
            f"- [{hit.fragment.title}]({hit.fragment.target})" for hit in hits
        )
        return f"{answer}\n\nФрагменты справочника\n{references}"
