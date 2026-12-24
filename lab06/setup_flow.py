"""Регистрация FastMCP, сборка и экспорт TON-потока Langflow."""

import argparse
from copy import deepcopy
import json
import time
from pathlib import Path

import httpx


HERE = Path(__file__).resolve().parent
MCP_NAME = "ton-demo"
FLOW_NAME = "TON Assistant"
ENDPOINT = "ton-assistant"
MCP_CONFIG = {"url": "http://127.0.0.1:8090/mcp"}
FLOW_PATH = HERE / "ton_flow.json"


def call(client, method, path, **options):
    response = client.request(method, path, **options)
    if not response.is_success:
        raise RuntimeError(f"{method} {path}: {response.status_code} {response.text[:1200]}")
    return response.json() if response.content else None


class Flow:
    def __init__(self, client):
        self.client = client
        groups = call(client, "GET", "/api/v1/all")
        self.templates = {name: node for group in groups.values() for name, node in group.items()}
        self.nodes = {}
        self.edges = []

    def add(self, key, kind, x, y, *, title=None, node=None, **values):
        template = deepcopy(self.templates[kind] if node is None else node)
        if title:
            template["display_name"] = title
        for field, value in values.items():
            template["template"][field]["value"] = value
        node_id = f"{kind}-{key}"
        self.nodes[key] = {
            "id": node_id, "type": "genericNode", "position": {"x": x, "y": y},
            "data": {"id": node_id, "type": kind, "node": template, "showNode": True},
        }

    def custom(self, key, file, x, y):
        code = (HERE / file).read_text(encoding="utf-8")
        result = call(self.client, "POST", "/api/v1/custom_component", json={"code": code})
        self.add(key, result["type"], x, y, node=result["data"])

    def configure(self, key, field, value):
        node = self.nodes[key]["data"]["node"]
        result = call(self.client, "POST", "/api/v1/custom_component/update", json={
            "code": node["template"]["code"]["value"], "template": node["template"],
            "field": field, "field_value": value, "tool_mode": False,
        })
        result["template"][field]["value"] = value
        self.nodes[key]["data"]["node"] = {**node, **result, "display_name": node["display_name"]}

    def link(self, source, output, target, field):
        src = self.nodes[source]
        dst = self.nodes[target]
        config = next(o for o in src["data"]["node"]["outputs"] if o["name"] == output)
        input_config = dst["data"]["node"]["template"][field]
        source_handle = {
            "dataType": src["data"]["type"], "id": src["id"],
            "name": output, "output_types": config["types"],
        }
        target_handle = {
            "fieldName": field, "id": dst["id"],
            "inputTypes": input_config.get("input_types", []), "type": input_config["type"],
        }
        source_json, target_json = [
            json.dumps(handle, ensure_ascii=False, sort_keys=True).replace('"', "œ")
            for handle in (source_handle, target_handle)
        ]
        self.edges.append({
            "id": f"reactflow__edge-{src['id']}{source_json}-{dst['id']}{target_json}",
            "source": src["id"], "target": dst["id"],
            "sourceHandle": source_json, "targetHandle": target_json,
            "data": {"sourceHandle": source_handle, "targetHandle": target_handle},
        })

    def get_data(self):
        return {"nodes": list(self.nodes.values()), "edges": self.edges,
                "viewport": {"x": 30, "y": 140, "zoom": 0.65}}


def register_mcp(client):
    response = client.get(f"/api/v2/mcp/servers/{MCP_NAME}")
    if not response.is_success or response.json() != MCP_CONFIG:
        method = "PATCH" if response.is_success else "POST"
        call(client, method, f"/api/v2/mcp/servers/{MCP_NAME}", json=MCP_CONFIG)
    return {"name": MCP_NAME, "config": MCP_CONFIG}


def build(client):
    mcp = register_mcp(client)
    flow = Flow(client)
    models = call(client, "GET", "/api/v1/model_options/language")
    local = next((item for item in models if item.get("provider") == "OpenAI Compatible"
                  and item.get("name") == "qwen2.5-3b"), None)
    if local is None:
        local = {"provider": "OpenAI Compatible", "name": "qwen2.5-3b"}

    flow.add("input", "ChatInput", 0, 340, title="Реплика TON")
    flow.add("route", "ConditionalRouter", 330, 330, title="If-Else: команда /batch?",
             operator="regex", match_text=r"(?is)^\s*/batch(?:\s|$).*")
    flow.custom("dialogue", "ton_conversation.py", 680, 80)
    flow.add("chat", "ChatOutput", 1020, 80, title="Ответ диалога")
    flow.add("mcp", "MCPTools", 680, 600, title="FastMCP: period_rows")
    flow.configure("mcp", "mcp_server", mcp)
    flow.configure("mcp", "tool", "period_rows")
    flow.add(
        "batch", "BatchRunComponent", 1020, 600, title="Batch Run: объяснение периодов",
        model=[local], column_name="facts", output_column_name="review", batch_size=2,
        system_message="По JSON напиши ровно одно предложение по-русски. При covered: «Интервал покрыт, "
                       "найдено транзакций: N.» Подставь transaction_count вместо N. При outside_coverage: "
                       "«Интервал вне покрытия выборки.» Для других статусов поясни ошибку без числа.",
    )
    flow.custom("report", "batch_report.py", 1380, 600)
    flow.add("batch-chat", "ChatOutput", 1720, 600, title="Пакетный ответ")

    for connection in (
        ("input", "message", "route", "input_text"),
        ("route", "false_result", "dialogue", "message"),
        ("dialogue", "response", "chat", "input_value"),
        ("route", "true_result", "mcp", "text"),
        ("mcp", "response", "batch", "df"),
        ("batch", "batch_results", "report", "rows"),
        ("report", "report", "batch-chat", "input_value"),
    ):
        flow.link(*connection)
    return {
        "name": FLOW_NAME, "endpoint_name": ENDPOINT,
        "description": "Диалог TON с RAG и профилем; If-Else → FastMCP → Batch Run для периодов.",
        "data": flow.get_data(),
    }


def install_flow(client, flow):
    items = call(client, "GET", "/api/v1/flows/", params={"get_all": "true", "header_flows": "true"})
    existing = next((item for item in items if item.get("endpoint_name") == ENDPOINT), None)
    if existing:
        return call(client, "PATCH", f"/api/v1/flows/{existing['id']}", json=flow)
    return call(client, "POST", "/api/v1/flows/", json=flow)


def wait_for_langflow(client):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if client.get("/health", timeout=2).is_success:
                return
        except httpx.TransportError:
            pass
        time.sleep(1)
    raise RuntimeError("Langflow ещё не готов на порту 7860.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--import", dest="load_export", action="store_true")
    args = parser.parse_args()
    with httpx.Client(base_url="http://127.0.0.1:7860", trust_env=False, timeout=120) as client:
        wait_for_langflow(client)
        if args.load_export:
            register_mcp(client)
            flow = json.loads(FLOW_PATH.read_text(encoding="utf-8"))
        else:
            flow = build(client)
        saved = install_flow(client, flow)
        if not args.load_export:
            FLOW_PATH.write_text(json.dumps(flow, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Поток: http://127.0.0.1:7860/flow/{saved['id']}")
        print(f"Схема: {FLOW_PATH.name}")


if __name__ == "__main__":
    main()
