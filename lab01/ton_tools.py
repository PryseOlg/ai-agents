"""Детерминированные инструменты на фиксированной учебной выборке."""

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "ton_demo.json"
TIME_FORMAT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|\+00:00)")


def parse_utc(value):
    if not isinstance(value, str) or not TIME_FORMAT.fullmatch(value):
        raise ValueError("Укажи дату и время в UTC, например 2026-12-01T00:00:00Z.")
    return datetime.fromisoformat(value)


class TonTools:
    def __init__(self):
        with DATA_PATH.open(encoding="utf-8") as source:
            self.dataset = json.load(source)
        self.start = parse_utc(self.dataset["coverage_start_utc"])
        self.end = parse_utc(self.dataset["coverage_end_utc"])

    def get_sample_info(self):
        rows = self.dataset["transactions"]
        return {
            "dataset_id": self.dataset["dataset_id"],
            "synthetic": self.dataset["synthetic"],
            "coverage_start_utc": self.dataset["coverage_start_utc"],
            "coverage_end_utc": self.dataset["coverage_end_utc"],
            "transaction_count": len(rows),
            "fields": list(rows[0]) if rows else [],
        }

    def check_period(self, start_utc, end_utc):
        start, end = parse_utc(start_utc), parse_utc(end_utc)
        if end - start <= timedelta(0):
            return {"status": "invalid_period", "message": "Конец должен быть позже начала."}
        if not self.start <= start < end <= self.end:
            return {
                "status": "outside_coverage",
                "coverage_start_utc": self.dataset["coverage_start_utc"],
                "coverage_end_utc": self.dataset["coverage_end_utc"],
            }
        count = sum(
            start <= parse_utc(row["timestamp_utc"]) < end
            for row in self.dataset["transactions"]
        )
        return {"status": "covered", "transaction_count": count}

    def run(self, name, args):
        if name == "get_sample_info" and not args:
            return self.get_sample_info()
        if name == "check_period" and args.keys() == {"start_utc", "end_utc"}:
            try:
                return self.check_period(**args)
            except ValueError as error:
                return {"status": "invalid_date", "message": str(error)}
        return {"status": "invalid_call", "message": "Недопустимое имя или набор параметров."}
