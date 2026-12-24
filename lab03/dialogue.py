"""Краткосрочная память завершённых обменов."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Exchange:
    user: str
    answer: str


class DialogueMemory:
    def __init__(self, summarize, size: int = 2):
        if not 1 <= size <= 10:
            raise ValueError("Размер буфера должен быть от 1 до 10 обменов.")
        self.summarize = summarize
        self.size = size
        self.summary = ""
        self.recent: list[Exchange] = []

    def append(self, user: str, answer: str) -> None:
        if len(self.recent) == self.size:
            evicted = self.recent[0]
            summary = self.summarize.invoke({
                "summary": self.summary or "Пока пусто.",
                "user": evicted.user,
                "answer": evicted.answer,
            }).strip()
            if not summary:
                raise RuntimeError("Модель вернула пустое резюме.")
            self.summary = summary[:1000]
            self.recent.pop(0)
        self.recent.append(Exchange(user, answer))
