"""Поиск разделов справочника по локальным эмбеддингам."""

from dataclasses import dataclass
import math
from pathlib import Path
import re

import httpx

KNOWLEDGE_DIR = Path(__file__).resolve().with_name("knowledge")
QUERY_TASK = "Find passages in a Russian reference guide that answer the question about a sample of TON transactions."
MIN_SCORE = 0.45


@dataclass(frozen=True)
class Fragment:
    title: str
    text: str
    path: str

    @property
    def target(self) -> str:
        anchor = re.sub(r"[^\w -]", "", self.title.casefold()).replace(" ", "-")
        return f"{self.path}#{anchor}"


@dataclass(frozen=True)
class Hit:
    fragment: Fragment
    score: float


def read_fragments(directory: Path = KNOWLEDGE_DIR) -> list[Fragment]:
    fragments = []
    for path in sorted(directory.glob("*.md")):
        sections = re.split(r"^## (.+)$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
        for title, body in zip(sections[1::2], sections[2::2], strict=True):
            if body.strip():
                fragments.append(Fragment(title.strip(), body.strip(), f"knowledge/{path.name}"))
    if not fragments:
        raise ValueError("В справочнике не найдено разделов второго уровня.")
    return fragments


class LocalEmbeddings:
    def __init__(self, client: httpx.Client, base_url: str, model: str):
        self.client = client
        self.url = base_url.rstrip("/") + "/embeddings"
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.post(self.url, json={"model": self.model, "input": texts})
        response.raise_for_status()
        rows = sorted(response.json()["data"], key=lambda row: row["index"])
        if [row["index"] for row in rows] != list(range(len(texts))):
            raise ValueError("Сервер эмбеддингов вернул неверный набор индексов.")
        return [row["embedding"] for row in rows]


def unit_vector(vector):
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError("Модель вернула нулевой или некорректный эмбеддинг.")
    return [value / length for value in vector]


class ReferenceIndex:
    def __init__(self, encoder: LocalEmbeddings, directory: Path = KNOWLEDGE_DIR):
        self.encoder = encoder
        self.fragments = read_fragments(directory)
        self.vectors = [unit_vector(v) for v in encoder.embed([
            f"{fragment.title}\n{fragment.text}" for fragment in self.fragments
        ])]

    def search(self, query: str) -> list[Hit]:
        text = f"Instruct: {QUERY_TASK}\nQuery: {query}"
        query_vector = unit_vector(self.encoder.embed([text])[0])
        matches = [
            Hit(fragment, sum(a * b for a, b in zip(vector, query_vector, strict=True)))
            for fragment, vector in zip(self.fragments, self.vectors, strict=True)
        ]
        ranked = sorted(matches, key=lambda hit: hit.score, reverse=True)
        return [hit for hit in ranked if hit.score >= MIN_SCORE][:2]
