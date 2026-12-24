"""Делает трассируемую копию потока ЛР 6 в локальном Langflow."""

import json
from pathlib import Path

import httpx

from lab06.setup_flow import FLOW_PATH, call, register_mcp, wait_for_langflow


HERE = Path(__file__).resolve().parent
PROJECT = "TON-Assistant-Phoenix"
ENDPOINT = "ton-assistant-phoenix"


def main():
    with httpx.Client(base_url="http://127.0.0.1:7860", trust_env=False, timeout=120) as client:
        wait_for_langflow(client)
        register_mcp(client)
        flow = json.loads(FLOW_PATH.read_text(encoding="utf-8"))
        flow.update({
            "name": "TON Assistant Phoenix", "endpoint_name": ENDPOINT,
            "description": "Трассируемая копия TON Assistant из ЛР 6 для регрессионного Harness.",
        })
        code = (HERE / "ton_conversation.py").read_text(encoding="utf-8")
        component = call(client, "POST", "/api/v1/custom_component", json={"code": code})
        dialogue = next(n for n in flow["data"]["nodes"] if n["id"] == "TonConversation-dialogue")
        assert component["type"] == dialogue["data"]["type"]
        dialogue["data"]["node"] = component["data"]
        flows = call(client, "GET", "/api/v1/flows/", params={"get_all": "true", "header_flows": "true"})
        existing = next((item for item in flows if item.get("endpoint_name") == ENDPOINT), None)
        if existing:
            saved = call(client, "PATCH", f"/api/v1/flows/{existing['id']}", json=flow)
        else:
            saved = call(client, "POST", "/api/v1/flows/", json=flow)
        print(f"Langflow: http://127.0.0.1:7860/flow/{saved['id']}")
        print(f"Phoenix project: {PROJECT}")


if __name__ == "__main__":
    main()
