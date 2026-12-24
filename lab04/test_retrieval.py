import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lab04.retrieval import ReferenceIndex, read_fragments, unit_vector


class FakeEmbeddings:
    def __init__(self):
        self.requests = []

    def embed(self, texts):
        self.requests.append(texts)
        if len(self.requests) == 1:
            return [[2, 0, 0], [0, 3, 0]]
        if "отправитель" in texts[0]:
            return [[5, 1, 0]]
        return [[0, 0, 1]]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        (self.directory / "guide.md").write_text(
            "# Справка\n\n## Активные адреса\n\nНужны отправители.\n\n"
            "## Время UTC\n\nКонец интервала исключён.\n",
            encoding="utf-8",
        )

    def test_sections_link_to_markdown_anchors(self):
        first, second = read_fragments(self.directory)
        self.assertEqual(first.target, "knowledge/guide.md#активные-адреса")
        self.assertEqual(first.text, "Нужны отправители.")
        self.assertEqual(second.target, "knowledge/guide.md#время-utc")

    def test_cosine_search_ranks_and_rejects_weak_hits(self):
        encoder = FakeEmbeddings()
        index = ReferenceIndex(encoder, self.directory)
        hits = index.search("Кто такой отправитель?")
        self.assertEqual([h.fragment.title for h in hits], ["Активные адреса"])
        self.assertGreater(hits[0].score, 0.9)
        self.assertEqual(index.search("Что такое горный ледник?"), [])
        self.assertEqual([len(items) for items in encoder.requests], [2, 1, 1])
        self.assertIn("Query: Кто такой отправитель?", encoder.requests[1][0])

    def test_invalid_vectors_are_rejected(self):
        for vector in ([0, 0], [float("nan"), 1]):
            with self.subTest(vector=vector), self.assertRaisesRegex(ValueError, "эмбеддинг"):
                unit_vector(vector)
