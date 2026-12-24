"""FastMCP для детерминированных операций над учебной выборкой TON."""

import json
import os

from fastmcp import FastMCP
from mcp.types import TextContent

from lab01.ton_tools import TonTools


mcp = FastMCP("TON Demo")
tools = TonTools()


@mcp.tool
def sample_info() -> dict:
    """Вернуть поля и границы учебной выборки TON."""
    return tools.get_sample_info()


@mcp.tool
def period_rows(text: str) -> list[TextContent]:
    """Проверить 2–8 периодов формата /batch НАЧАЛО КОНЕЦ; НАЧАЛО КОНЕЦ."""
    parts = text.split(maxsplit=1)
    pairs = [item.split() for item in parts[1].split(";")] if len(parts) == 2 else []
    if not 2 <= len(pairs) <= 8 or parts[0].casefold() != "/batch" or any(len(p) != 2 for p in pairs):
        raise ValueError("Формат: /batch НАЧАЛО_UTC КОНЕЦ_UTC; НАЧАЛО_UTC КОНЕЦ_UTC")
    rows = []
    for number, (start, end) in enumerate(pairs, start=1):
        result = tools.run("check_period", {"start_utc": start, "end_utc": end})
        row = {
            "number": number, "start_utc": start, "end_utc": end,
            "status": result["status"], "transaction_count": result.get("transaction_count"),
        }
        row["facts"] = json.dumps({**row, **result}, ensure_ascii=False)
        rows.append(TextContent(type="text", text=json.dumps(row, ensure_ascii=False)))
    return rows


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=int(os.getenv("TON_MCP_PORT", "8090")))
