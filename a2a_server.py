import json
import os
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from core_agent import ChinookAgent
from trace_utils import is_trace_enabled, shorten_text, trace_event

load_dotenv()

A2A_HOST = os.getenv("A2A_HOST", "127.0.0.1")
A2A_PORT = int(os.getenv("A2A_PORT", "8011"))
A2A_BEARER_TOKEN = os.getenv("A2A_BEARER_TOKEN", "change-me")
A2A_AGENT_NAME = os.getenv("A2A_AGENT_NAME", "chinook-db-agent")
A2A_PROTOCOL_VERSION = os.getenv("A2A_PROTOCOL_VERSION", "0.3")
A2A_PROTECT_AGENT_CARD = os.getenv("A2A_PROTECT_AGENT_CARD", "true").lower() == "true"
AGENT_MODE = os.getenv("AGENT_MODE", "react")
TRACE_PROTOCOL = is_trace_enabled(default=False)


def build_agent_card(host: str, port: int) -> Dict[str, Any]:
    base_url = f"http://{host}:{port}"
    return {
        "protocolVersion": A2A_PROTOCOL_VERSION,
        "name": A2A_AGENT_NAME,
        "description": "Authenticated Chinook database question-answering agent.",
        "url": base_url,
        "version": "1.0.0",
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "authentication": {
            "schemes": ["bearer"],
            "instructions": "Send Authorization: Bearer <token> with all requests.",
        },
        "skills": [
            {
                "id": "chinook-question-answering",
                "name": "Chinook DB QA",
                "description": "Answers natural-language questions about the Chinook SQLite database.",
                "tags": ["sql", "database", "chinook", "question-answering"],
                "examples": [
                    "How many invoices exist in the database?",
                    "Which customer spent the most money?",
                ],
            }
        ],
    }


class A2ARequestHandler(BaseHTTPRequestHandler):
    server_version = "ChinookA2A/1.0"

    @property
    def agent(self) -> ChinookAgent:
        return self.server.agent  # type: ignore[attr-defined]

    @property
    def agent_card(self) -> Dict[str, Any]:
        return self.server.agent_card  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        if self.path != "/.well-known/agent-card.json":
            trace_event("A2A-SERVER", "http.not_found", TRACE_PROTOCOL, method="GET", path=self.path, status=404)
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        trace_event(
            "A2A-SERVER",
            "agentcard.request",
            TRACE_PROTOCOL,
            method="GET",
            path=self.path,
            auth_required=A2A_PROTECT_AGENT_CARD,
        )
        if A2A_PROTECT_AGENT_CARD and not self._is_authorized():
            trace_event("A2A-SERVER", "agentcard.auth_failed", TRACE_PROTOCOL, status=401)
            self._send_json({"error": "Unauthorized"}, status=HTTPStatus.UNAUTHORIZED)
            return

        trace_event("A2A-SERVER", "agentcard.auth_passed", TRACE_PROTOCOL, status=200)
        self._send_json(self.agent_card)

    def do_POST(self) -> None:
        if self.path != "/a2a":
            trace_event("A2A-SERVER", "http.not_found", TRACE_PROTOCOL, method="POST", path=self.path, status=404)
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        trace_event("A2A-SERVER", "protocol.request_received", TRACE_PROTOCOL, method="POST", path=self.path)
        if not self._is_authorized():
            trace_event("A2A-SERVER", "protocol.auth_failed", TRACE_PROTOCOL, status=401)
            self._send_json({"jsonrpc": "2.0", "error": {"code": 401, "message": "Unauthorized"}}, status=HTTPStatus.UNAUTHORIZED)
            return

        trace_event("A2A-SERVER", "protocol.auth_passed", TRACE_PROTOCOL, status=200)
        request_body = self._read_json()
        if request_body is None:
            trace_event("A2A-SERVER", "protocol.parse_error", TRACE_PROTOCOL, status=400)
            self._send_json({"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}}, status=HTTPStatus.BAD_REQUEST)
            return

        method = request_body.get("method")
        request_id = request_body.get("id")
        trace_event(
            "A2A-SERVER",
            "protocol.dispatch",
            TRACE_PROTOCOL,
            request_id=request_id,
            method=method,
        )

        try:
            if method == "agent.getCard":
                result = self.agent_card
            elif method in {"message/send", "tasks/send"}:
                result = self._handle_message_send(request_body.get("params", {}))
            else:
                trace_event(
                    "A2A-SERVER",
                    "protocol.method_not_found",
                    TRACE_PROTOCOL,
                    request_id=request_id,
                    method=method,
                    status=400,
                )
                self._send_json(
                    {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return
        except Exception as exc:
            traceback.print_exc()
            trace_event(
                "A2A-SERVER",
                "protocol.exception",
                TRACE_PROTOCOL,
                request_id=request_id,
                error=shorten_text(str(exc), 160),
                status=500,
            )
            self._send_json(
                {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32000, "message": str(exc)}},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        trace_event(
            "A2A-SERVER",
            "protocol.response_sent",
            TRACE_PROTOCOL,
            request_id=request_id,
            method=method,
            status=200,
        )
        self._send_json({"jsonrpc": "2.0", "id": request_id, "result": result})

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _handle_message_send(self, params: Dict[str, Any]) -> Dict[str, Any]:
        question = self._extract_question(params)
        trace_event(
            "A2A-SERVER",
            "agent.invoke_start",
            TRACE_PROTOCOL,
            question=shorten_text(question, 70),
        )
        started_at = time.perf_counter()
        result = self.agent.answer_question(question)
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        trace_event(
            "A2A-SERVER",
            "agent.invoke_complete",
            TRACE_PROTOCOL,
            elapsed_ms=elapsed_ms,
            agent_latency_ms=result.get("latency_ms"),
            artifact_type="application/json",
            artifact_count=1,
        )
        return {
            "message": {
                "role": "agent",
                "parts": [{"type": "text", "text": result["answer"]}],
            },
            "artifacts": [
                {
                    "type": "application/json",
                    "name": "agent-result",
                    "data": result,
                }
            ],
            "metadata": {
                "agent_mode": result["agent_mode"],
                "latency_ms": result["latency_ms"],
                "token_usage": result["token_usage"],
            },
        }

    @staticmethod
    def _extract_question(params: Dict[str, Any]) -> str:
        message = params.get("message", {})
        parts = message.get("parts", [])
        for part in parts:
            if part.get("type") == "text" and part.get("text"):
                return str(part["text"])
        if params.get("question"):
            return str(params["question"])
        raise ValueError("No text question found in request payload.")

    def _is_authorized(self) -> bool:
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {A2A_BEARER_TOKEN}"

    def _read_json(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            return None

    def _send_json(self, payload: Dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ChinookA2AServer(ThreadingHTTPServer):
    def __init__(self, host: str, port: int, agent_mode: str) -> None:
        super().__init__((host, port), A2ARequestHandler)
        self.agent = ChinookAgent(agent_mode=agent_mode)
        self.agent_card = build_agent_card(host, port)


def create_server(host: str = A2A_HOST, port: int = A2A_PORT, agent_mode: str = AGENT_MODE) -> ChinookA2AServer:
    return ChinookA2AServer(host, port, agent_mode)


def main() -> None:
    server = create_server()
    print(f"A2A server listening on http://{A2A_HOST}:{A2A_PORT}")
    print("Protected endpoint: /.well-known/agent-card.json")
    print("Protected endpoint: /a2a")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
