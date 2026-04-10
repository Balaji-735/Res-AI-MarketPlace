import csv
import json
import os
import socket
import threading
import time
from decimal import Decimal, InvalidOperation
from datetime import datetime
from statistics import mean
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

from a2a_client import A2AClient
from a2a_server import create_server
from core_agent import ChinookAgent, run_expected_sql
from trace_utils import is_trace_enabled, trace_event

load_dotenv()

A2A_BEARER_TOKEN = os.getenv("A2A_BEARER_TOKEN", "change-me")
BENCHMARK_AGENT_MODE = os.getenv("BENCHMARK_AGENT_MODE", "react")
BENCHMARK_RUNS = int(os.getenv("BENCHMARK_RUNS", "1"))
TRACE_PROTOCOL = is_trace_enabled(default=True)


def load_cases(path: str = "benchmark_cases.json") -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return Decimal(str(value)).quantize(Decimal("0.0001"))
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        try:
            return Decimal(value).quantize(Decimal("0.0001"))
        except (InvalidOperation, ValueError):
            return value.strip().lower()
    return value


def normalize_rows(rows: List[List[Any]]) -> List[List[Any]]:
    normalized = [[normalize_value(cell) for cell in row] for row in rows]
    return sorted(normalized, key=lambda row: json.dumps([str(cell) for cell in row]))


def is_value_correct(actual_rows: List[List[Any]], expected_sql: str) -> bool:
    _, expected_rows = run_expected_sql(expected_sql)
    return normalize_rows(actual_rows) == normalize_rows(expected_rows)


def find_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def start_local_server(agent_mode: str) -> Tuple[Any, threading.Thread, str]:
    port = find_open_port()
    server = create_server(host="127.0.0.1", port=port, agent_mode=agent_mode)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}"


def run_direct(agent: ChinookAgent, question: str) -> Dict[str, Any]:
    return agent.answer_question(question)


def run_a2a(client: A2AClient, question: str, request_id: str) -> Dict[str, Any]:
    result = client.send_message(question, request_id=request_id)
    for artifact in result.get("artifacts", []):
        if artifact.get("name") == "agent-result":
            return artifact["data"]
    raise RuntimeError("A2A response did not include agent-result artifact.")


def benchmark() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cases = load_cases()
    direct_agent = ChinookAgent(agent_mode=BENCHMARK_AGENT_MODE)
    server, thread, base_url = start_local_server(BENCHMARK_AGENT_MODE)
    client = A2AClient(base_url=base_url, bearer_token=A2A_BEARER_TOKEN, trace_enabled=TRACE_PROTOCOL)

    results: List[Dict[str, Any]] = []

    try:
        print(f"Starting benchmark with agent_mode={BENCHMARK_AGENT_MODE}, runs={BENCHMARK_RUNS}", flush=True)
        print(f"Local A2A server: {base_url}", flush=True)
        trace_event("BENCH", "protocol.discovery_start", TRACE_PROTOCOL, base_url=base_url)
        client.get_agent_card()
        print("AgentCard check passed", flush=True)
        trace_event("BENCH", "protocol.discovery_complete", TRACE_PROTOCOL)
        for case in cases:
            print(f"\nCase {case['id']}: {case['question']}", flush=True)
            for run_number in range(1, BENCHMARK_RUNS + 1):
                print(f"  Run {run_number}/{BENCHMARK_RUNS} direct...", flush=True)
                direct_result = run_direct(direct_agent, case["question"])
                direct_value_accuracy = 1.0 if is_value_correct(
                    direct_result["rows"],
                    case["expected_sql"],
                ) else 0.0
                results.append(
                    build_result_row(
                        case=case,
                        run_number=run_number,
                        mode="direct",
                        result=direct_result,
                        accuracy=direct_value_accuracy,
                    )
                )
                print(
                    f"    direct done | latency={direct_result['latency_ms']} ms | "
                    f"tokens={direct_result['token_usage'].get('total_tokens', 0)} | "
                    f"accuracy={direct_value_accuracy}",
                    flush=True,
                )

                print(f"  Run {run_number}/{BENCHMARK_RUNS} a2a...", flush=True)
                trace_event(
                    "BENCH",
                    "protocol.call_start",
                    TRACE_PROTOCOL,
                    case_id=case["id"],
                    run_number=run_number,
                )
                a2a_started = time.perf_counter()
                a2a_result = run_a2a(client, case["question"], request_id=f"{case['id']}-{run_number}")
                full_latency_ms = round((time.perf_counter() - a2a_started) * 1000, 2)
                a2a_value_accuracy = 1.0 if is_value_correct(
                    a2a_result["rows"],
                    case["expected_sql"],
                ) else 0.0
                results.append(
                    build_result_row(
                        case=case,
                        run_number=run_number,
                        mode="a2a",
                        result=a2a_result,
                        accuracy=a2a_value_accuracy,
                        full_latency_ms=full_latency_ms,
                    )
                )
                trace_event(
                    "BENCH",
                    "protocol.call_complete",
                    TRACE_PROTOCOL,
                    case_id=case["id"],
                    run_number=run_number,
                    total_latency_ms=full_latency_ms,
                    agent_latency_ms=a2a_result["latency_ms"],
                )
                print(
                    f"    a2a done    | latency={full_latency_ms} ms | "
                    f"agent={a2a_result['latency_ms']} ms | "
                    f"tokens={a2a_result['token_usage'].get('total_tokens', 0)} | "
                    f"accuracy={a2a_value_accuracy}",
                    flush=True,
                )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    summary = build_summary(results)
    print("\nWriting benchmark artifacts...", flush=True)
    write_csv(results)
    write_summary_csv(summary)
    write_report(summary)
    write_json(results, summary)
    return results, summary


def build_result_row(
    case: Dict[str, str],
    run_number: int,
    mode: str,
    result: Dict[str, Any],
    accuracy: float,
    full_latency_ms: float = 0.0,
) -> Dict[str, Any]:
    token_usage = result.get("token_usage", {})
    total_latency_ms = full_latency_ms or float(result.get("latency_ms", 0.0))
    protocol_overhead_ms = max(total_latency_ms - float(result.get("latency_ms", 0.0)), 0.0)
    return {
        "case_id": case["id"],
        "question": case["question"],
        "run_number": run_number,
        "mode": mode,
        "agent_mode": result.get("agent_mode", BENCHMARK_AGENT_MODE),
        "accuracy": accuracy,
        "latency_ms": round(total_latency_ms, 2),
        "agent_latency_ms": round(float(result.get("latency_ms", 0.0)), 2),
        "protocol_overhead_ms": round(protocol_overhead_ms, 2),
        "prompt_tokens": int(token_usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(token_usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(token_usage.get("total_tokens", 0) or 0),
        "sql": result.get("sql", ""),
        "answer": result.get("answer", ""),
        "error": result.get("error", ""),
    }


def build_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"runs": len(results), "by_mode": {}}
    for mode in ("direct", "a2a"):
        mode_rows = [row for row in results if row["mode"] == mode]
        summary["by_mode"][mode] = {
            "runs": len(mode_rows),
            "accuracy": round(mean(row["accuracy"] for row in mode_rows), 4),
            "avg_latency_ms": round(mean(row["latency_ms"] for row in mode_rows), 2),
            "avg_agent_latency_ms": round(mean(row["agent_latency_ms"] for row in mode_rows), 2),
            "avg_protocol_overhead_ms": round(mean(row["protocol_overhead_ms"] for row in mode_rows), 2),
            "avg_total_tokens": round(mean(row["total_tokens"] for row in mode_rows), 2),
            "avg_prompt_tokens": round(mean(row["prompt_tokens"] for row in mode_rows), 2),
            "avg_completion_tokens": round(mean(row["completion_tokens"] for row in mode_rows), 2),
        }
    direct = summary["by_mode"]["direct"]
    a2a = summary["by_mode"]["a2a"]
    summary["comparison"] = {
        "latency_delta_ms": round(a2a["avg_latency_ms"] - direct["avg_latency_ms"], 2),
        "accuracy_delta": round(a2a["accuracy"] - direct["accuracy"], 4),
        "token_delta": round(a2a["avg_total_tokens"] - direct["avg_total_tokens"], 2),
    }
    return summary


def write_csv(results: List[Dict[str, Any]], path: str = "a2a_comparison_results.csv") -> None:
    if not results:
        return
    try:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Wrote detailed results to {path}", flush=True)
    except PermissionError:
        fallback_path = build_fallback_filename(path)
        with open(fallback_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"{path} is locked. Wrote detailed results to {fallback_path}", flush=True)


def write_summary_csv(summary: Dict[str, Any], path: str = "a2a_comparison_summary.csv") -> None:
    direct = summary["by_mode"]["direct"]
    a2a = summary["by_mode"]["a2a"]
    comparison = summary["comparison"]
    rows = [
        {
            "mode": "direct",
            "runs": direct["runs"],
            "accuracy": direct["accuracy"],
            "avg_latency_ms": direct["avg_latency_ms"],
            "avg_agent_latency_ms": direct["avg_agent_latency_ms"],
            "avg_protocol_overhead_ms": direct["avg_protocol_overhead_ms"],
            "avg_prompt_tokens": direct["avg_prompt_tokens"],
            "avg_completion_tokens": direct["avg_completion_tokens"],
            "avg_total_tokens": direct["avg_total_tokens"],
        },
        {
            "mode": "a2a",
            "runs": a2a["runs"],
            "accuracy": a2a["accuracy"],
            "avg_latency_ms": a2a["avg_latency_ms"],
            "avg_agent_latency_ms": a2a["avg_agent_latency_ms"],
            "avg_protocol_overhead_ms": a2a["avg_protocol_overhead_ms"],
            "avg_prompt_tokens": a2a["avg_prompt_tokens"],
            "avg_completion_tokens": a2a["avg_completion_tokens"],
            "avg_total_tokens": a2a["avg_total_tokens"],
        },
        {
            "mode": "delta_a2a_minus_direct",
            "runs": "",
            "accuracy": comparison["accuracy_delta"],
            "avg_latency_ms": comparison["latency_delta_ms"],
            "avg_agent_latency_ms": round(a2a["avg_agent_latency_ms"] - direct["avg_agent_latency_ms"], 2),
            "avg_protocol_overhead_ms": round(a2a["avg_protocol_overhead_ms"] - direct["avg_protocol_overhead_ms"], 2),
            "avg_prompt_tokens": round(a2a["avg_prompt_tokens"] - direct["avg_prompt_tokens"], 2),
            "avg_completion_tokens": round(a2a["avg_completion_tokens"] - direct["avg_completion_tokens"], 2),
            "avg_total_tokens": comparison["token_delta"],
        },
    ]

    try:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote summary results to {path}", flush=True)
    except PermissionError:
        fallback_path = build_fallback_filename(path)
        with open(fallback_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path} is locked. Wrote summary results to {fallback_path}", flush=True)


def build_fallback_filename(path: str) -> str:
    stem, ext = os.path.splitext(path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stem}_{timestamp}{ext}"


def write_json(results: List[Dict[str, Any]], summary: Dict[str, Any], path: str = "a2a_comparison_results.json") -> None:
    payload = {"summary": summary, "results": results}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_report(summary: Dict[str, Any], path: str = "A2A_COMPARISON_REPORT.md") -> None:
    direct = summary["by_mode"]["direct"]
    a2a = summary["by_mode"]["a2a"]
    comparison = summary["comparison"]
    lines = [
        "# A2A Comparison Report",
        "",
        "## Setup",
        "",
        f"- Agent mode: `{BENCHMARK_AGENT_MODE}`",
        f"- Runs per question: `{BENCHMARK_RUNS}`",
        "- Authentication: `Bearer token`",
        "- AgentCard: `/.well-known/agent-card.json`",
        "",
        "## Results",
        "",
        "| Mode | Accuracy | Avg Latency (ms) | Avg Agent Latency (ms) | Avg Protocol Overhead (ms) | Avg Total Tokens |",
        "|------|----------|------------------|-------------------------|----------------------------|------------------|",
        f"| Direct | {direct['accuracy']:.4f} | {direct['avg_latency_ms']:.2f} | {direct['avg_agent_latency_ms']:.2f} | {direct['avg_protocol_overhead_ms']:.2f} | {direct['avg_total_tokens']:.2f} |",
        f"| A2A | {a2a['accuracy']:.4f} | {a2a['avg_latency_ms']:.2f} | {a2a['avg_agent_latency_ms']:.2f} | {a2a['avg_protocol_overhead_ms']:.2f} | {a2a['avg_total_tokens']:.2f} |",
        "",
        "## Delta",
        "",
        f"- Latency delta (A2A - Direct): `{comparison['latency_delta_ms']:.2f} ms`",
        f"- Accuracy delta (A2A - Direct): `{comparison['accuracy_delta']:.4f}`",
        f"- Token delta (A2A - Direct): `{comparison['token_delta']:.2f}`",
        "",
        "## Notes",
        "",
        "- Accuracy ignores column aliases and compares normalized result values.",
        "- A2A overhead is measured as total client-observed latency minus the agent's internal latency.",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


if __name__ == "__main__":
    _, summary = benchmark()
    print(json.dumps(summary, indent=2))
