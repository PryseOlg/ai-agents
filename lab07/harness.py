"""Прогон эталонных сценариев через Langflow и проверка трасс через Phoenix."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import httpx

from lab06.setup_flow import call
from lab07.setup_flow import ENDPOINT, HERE, PROJECT


SPAN_API = f"/v1/projects/{PROJECT}/spans"


def check(ok, name, checks):
    checks[name] = bool(ok)


def flow_turn(client, question, session):
    data = call(client, "POST", f"/api/v1/run/{ENDPOINT}", json={
        "input_value": question, "input_type": "chat", "output_type": "debug", "session_id": session,
    })
    if data["session_id"] != session:
        raise ValueError("Langflow вернул другой ID сессии.")
    return {node["component_id"]: node for turn in data["outputs"] for node in turn["outputs"]}


def output(nodes, node, port, default):
    return nodes.get(node, {}).get("outputs", {}).get(port, {}).get("message", default)


def evaluate(case, nodes):
    checks = {}
    batch = "batch" in case
    expected = "ChatOutput-batch-chat" if batch else "ChatOutput-chat"
    port = "true_result" if batch else "false_result"
    router = nodes.get("ConditionalRouter-route", {}).get("outputs", {})
    check([key for key, value in router.items() if value["message"]] == [port], "if_else", checks)
    replies = {key: node["results"].get("message", {}).get("text")
               for key, node in nodes.items() if key.startswith("ChatOutput-")}
    check([key for key, value in replies.items() if value] == [expected], "output_node", checks)
    answer = replies.get(expected) or ""
    check(all(term in answer for term in case["contains"]), "required_response", checks)
    check(not any(term in answer for term in case.get("excludes", [])), "forbidden_response", checks)

    data = {"answer": answer}
    if "rag" in case:
        logs = nodes.get("TonConversation-dialogue", {}).get("logs", {}).get("response", [])
        search = next((json.loads(log["message"]) for log in logs if log["name"] == "RAG"), {})
        topic = case["rag"]["topic"]
        query = f"{topic}\nУточнение: {case['input']}" if topic else case["input"]
        check(search.get("query") == query and search.get("topic") == topic, "retrieval_query", checks)
        links = [source["target"] for source in search.get("sources", [])]
        section = case["rag"]["section"]
        check(any(link.endswith(section) for link in links) if section else not links, "retrieved_section", checks)
        check(all(link in answer for link in links), "source_links", checks)
        data["retrieval"] = search
    if batch:
        rows = output(nodes, "MCPTools-mcp", "response", [])
        reviews = output(nodes, "BatchRunComponent-batch", "batch_results", [])
        check([[row["status"], row["transaction_count"]] for row in rows] == case["batch"], "mcp_rows", checks)
        check(len(rows) == len(reviews) == len(case["batch"]), "batch_cardinality", checks)
        check(all(review.get("review", "").strip() and all(review.get(k) == v for k, v in row.items())
                  for row, review in zip(rows, reviews)), "batch_reviews", checks)
        data["mcp_rows"] = [[row["status"], row["transaction_count"]] for row in rows]
        data["batch_reviews"] = [row["review"] for row in reviews]
    return checks, data


def spans(client, params):
    response = client.get(SPAN_API, params=params)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    return response.json()["data"]


def trace_report(client, question, started, expected_children):
    deadline = time.monotonic() + 20
    roots, selected = [], []
    while time.monotonic() < deadline:
        roots = spans(client, {"parent_id": "null", "start_time": started, "limit": 60})
        native = next((span for span in roots if span["name"] == "Langflow"
                       and span["attributes"].get("input.value") == question), None)
        if native:
            selected = [native]
            for span in roots:
                if span["name"] == "TON turn" and span["attributes"].get("input.value") == question:
                    selected.append(span)
                if (span["name"] == "Batch Run" and expected_children
                        and native["start_time"] <= span["start_time"] <= native["end_time"]):
                    selected.append(span)
            batch_count = sum(span["name"] == "Batch Run" for span in selected)
            if len(selected) > 1 and batch_count == expected_children:
                break
        time.sleep(0.5)

    traces = []
    if selected:
        ids = [span["context"]["trace_id"] for span in selected]
        collected = spans(client, {"trace_id": ids, "limit": 100, "sort": "start_time", "order": "asc"})
        for root in selected:
            trace_id = root["context"]["trace_id"]
            trace_spans = [{"name": span["name"], "kind": span.get("span_kind"),
                            "status": span["status_code"], "parent_id": span["parent_id"],
                            "span_id": span["context"]["span_id"]}
                           for span in collected if span["context"]["trace_id"] == trace_id]
            traces.append({
                "trace_id": trace_id, "root": root["name"], "root_span_id": root["context"]["span_id"],
                "spans": trace_spans, "tokens": root["attributes"].get("llm.token_count.total"),
            })
    return traces


def verify_traces(case, traces, checks):
    native = next((trace for trace in traces if trace["root"] == "Langflow"), {})
    native_nodes = {span["name"].rsplit(" (", 1)[-1].removesuffix(")")
                    for span in native.get("spans", [])}
    expected = {"ChatInput-input", "ConditionalRouter-route"}
    if "batch" in case:
        expected.update({"MCPTools-mcp", "BatchRunComponent-batch", "TonBatchReport-report", "ChatOutput-batch-chat"})
    else:
        expected.update({"TonConversation-dialogue", "ChatOutput-chat"})
    check(expected <= native_nodes, "phoenix_flow", checks)
    check(bool(traces) and all(span["status"] != "ERROR" for trace in traces for span in trace["spans"]),
          "phoenix_status", checks)
    if "batch" in case:
        llm_roots = [trace for trace in traces if trace["root"] == "Batch Run"]
        check(len(llm_roots) == len(case["batch"]), "phoenix_batch_llm", checks)
    else:
        turn = next((trace for trace in traces if trace["root"] == "TON turn"), {})
        hooks = {span["name"] for span in turn.get("spans", [])}
        check(bool(turn), "phoenix_turn", checks)
        if "rag" in case:
            terminal = "rag_answer" if case["rag"]["section"] else "no_sources"
            check({"LangGraph", "retrieve", terminal} <= hooks, "phoenix_rag", checks)


def annotate(client, traces, checks, run_id, case_id):
    if not traces:
        return None
    failed = [name for name, ok in checks.items() if not ok]
    data = call(client, "POST", "/v1/span_annotations", params={"sync": "true"}, json={"data": [{
        "span_id": traces[0]["root_span_id"],
        "name": "TON Harness", "identifier": f"{run_id}:{case_id}", "annotator_kind": "CODE",
        "result": {"label": "FAIL" if failed else "PASS", "score": 0 if failed else 1,
                   "explanation": ", ".join(failed) if failed else f"Passed {len(checks)} deterministic checks."},
    }]})
    return data["data"][0]["id"]


def run_case(langflow, phoenix, case, run_id):
    started = datetime.now(timezone.utc).isoformat()
    session = f"ton-harness-{run_id}-{case['thread']}"
    checks, evidence, traces, annotation = {}, {}, [], None
    error = ""
    try:
        checks, evidence = evaluate(case, flow_turn(langflow, case["input"], session))
        traces = trace_report(phoenix, case["input"], started, len(case.get("batch", [])))
        verify_traces(case, traces, checks)
        annotation = annotate(phoenix, traces, checks, run_id, case["id"])
        check(annotation is not None, "phoenix_annotation", checks)
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError, IndexError) as exc:
        error = str(exc)
    return {
        "case": case["id"], "stage": case["stage"], "session": session, "input": case["input"],
        "passed": bool(checks) and all(checks.values()) and not error,
        "checks": checks, "evidence": evidence, "traces": traces, "annotation_id": annotation, "error": error,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("before", "after"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    report = {"run_id": args.run_id, "project": PROJECT, "results": []}
    if args.stage == "before" and args.output.exists():
        parser.error("Укажите новый файл отчёта и новый ID прогона.")
    if args.stage == "after":
        if not args.output.is_file():
            parser.error("Сначала выполните before с этим файлом отчёта.")
        report = json.loads(args.output.read_text(encoding="utf-8"))
        before = {case["id"] for case in cases if case["stage"] == "before"}
        if report["run_id"] != args.run_id or {row["case"] for row in report["results"]} != before:
            parser.error("Укажите тот же ID и отчёт, завершивший только фазу before.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        httpx.Client(base_url="http://127.0.0.1:7860", trust_env=False, timeout=180) as langflow,
        httpx.Client(base_url="http://127.0.0.1:6006", trust_env=False, timeout=25) as phoenix,
    ):
        for case in cases:
            if case["stage"] != args.stage:
                continue
            row = run_case(langflow, phoenix, case, args.run_id)
            report["results"].append(row)
            problems = row["error"] or ", ".join(k for k, ok in row["checks"].items() if not ok)
            print(f"{'PASS' if row['passed'] else 'FAIL'} {row['case']} ({len(row['traces'])} traces) {problems}",
                  flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if all(row["passed"] for row in report["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
