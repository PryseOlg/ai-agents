"""Компонент LangChain для настройки окна агрегации."""

import re

from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, PrivateAttr

from lab02.memory import FileFactMemory, Profile

WINDOW_REQUEST = re.compile(r"^(?:/window\b|используй окно(?: агрегации)?\b)", re.IGNORECASE)
WINDOW_VALUE = re.compile(
    r"(\d{1,4})\s*(мин(?:ут(?:а|ы|у)?)?|min|час(?:а|ов)?|h)\.?",
    re.IGNORECASE,
)


class WindowInput(BaseModel):
    request: str = Field(description="Команда /window или фраза «Используй окно» с числом и единицей.")


class SaveAggregationWindow(BaseTool):
    name: str = "save_aggregation_window"
    description: str = "Разбирает окно агрегации, переводит часы в минуты и сохраняет настройку."
    args_schema: type[BaseModel] = WindowInput
    _memory: FileFactMemory = PrivateAttr()

    def __init__(self, memory: FileFactMemory):
        super().__init__()
        self._memory = memory

    def _run(self, request: str) -> str:
        prefix = WINDOW_REQUEST.match(request)
        match = WINDOW_VALUE.fullmatch(request[prefix.end():].strip()) if prefix else None
        if match is None:
            raise ToolException("Укажи число и единицу времени, например «/window 30 минут».")
        count, unit = match.groups()
        minutes = int(count) * (60 if unit.casefold().startswith(("час", "h")) else 1)
        if not 1 <= minutes <= 1440:
            raise ToolException("Окно агрегации должно быть от 1 минуты до 24 часов.")
        self._memory.save(Profile(window_minutes=minutes))
        return f"Окно агрегации сохранено. Длительность — {minutes} мин."
