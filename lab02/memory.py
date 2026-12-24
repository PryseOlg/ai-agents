"""Хранилище профилей в JSON."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str | None = None
    stack: str | None = None
    level: str | None = None
    goal: str | None = None
    dataset: str | None = None
    timezone: str | None = None
    window_minutes: int | None = Field(default=None, gt=0)


class MemoryFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1] = 1
    profiles: dict[str, Profile] = Field(default_factory=dict)


class FileFactMemory:
    def __init__(self, path: Path, session_id: str):
        if not session_id.strip():
            raise ValueError("ID профиля должен быть непустым.")
        self.path = path
        self.session_id = session_id

    def _read(self) -> MemoryFile:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return MemoryFile()
        try:
            return MemoryFile.model_validate_json(text)
        except ValidationError as error:
            raise ValueError(f"Файл памяти имеет неверный формат: {self.path}") from error

    def load(self) -> Profile:
        return self._read().profiles.get(self.session_id, Profile())

    def save(self, changes: Profile) -> Profile:
        updates = changes.model_dump(exclude_none=True)
        if not updates:
            return self.load()

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.path) + ".lock", timeout=10):
            data = self._read()
            previous = data.profiles.get(self.session_id, Profile())
            current = Profile.model_validate(previous.model_dump() | updates)
            if current == previous:
                return previous

            data.profiles[self.session_id] = current
            text = data.model_dump_json(indent=2, exclude_none=True) + "\n"
            temp_path = None
            try:
                with NamedTemporaryFile(
                    dir=self.path.parent, suffix=".tmp", encoding="utf-8", mode="w", delete=False
                ) as temp:
                    temp_path = Path(temp.name)
                    temp.write(text)
                os.replace(temp_path, self.path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
            return current
