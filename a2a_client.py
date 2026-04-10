import json
import time
from typing import Any, Dict

import requests

from trace_utils import shorten_text, trace_event


class A2AClient:
    def __init__(self, base_url: str, bearer_token: str, timeout: int = 60, trace_enabled: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {bearer_token}",
                "Content-Type": "application/json",
            }
        )
        self.timeout = timeout
        self.trace_enabled = trace_enabled

    def get_agent_card(self) -> Dict[str, Any]:
        url = f"{self.base_url}/.well-known/agent-card.json"
        trace_event("A2A-CLIENT", "agentcard.request", self.trace_enabled, url=url)
        started_at = time.perf_counter()
        response = self.session.get(url, timeout=self.timeout)
        response.raise_for_status()
        body = response.json()
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        trace_event(
            "A2A-CLIENT",
            "agentcard.response",
            self.trace_enabled,
            status=response.status_code,
            elapsed_ms=elapsed_ms,
            name=body.get("name"),
            protocol_version=body.get("protocolVersion"),
        )
        return body

    def send_message(self, question: str, request_id: str = "1") -> Dict[str, Any]:
        url = f"{self.base_url}/a2a"
        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": question}],
                }
            },
        }
        trace_event(
            "A2A-CLIENT",
            "protocol.request",
            self.trace_enabled,
            request_id=request_id,
            method=payload["method"],
            url=url,
            question=shorten_text(question, 70),
        )
        started_at = time.perf_counter()
        response = self.session.post(url, data=json.dumps(payload), timeout=self.timeout)
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        if not response.ok:
            trace_event(
                "A2A-CLIENT",
                "protocol.error",
                self.trace_enabled,
                request_id=request_id,
                status=response.status_code,
                elapsed_ms=elapsed_ms,
                body=shorten_text(response.text, 160),
            )
            raise requests.HTTPError(
                f"{response.status_code} {response.reason} for {response.url}: {response.text}",
                response=response,
            )
        body = response.json()
        result = body["result"]
        artifacts = result.get("artifacts", [])
        trace_event(
            "A2A-CLIENT",
            "protocol.response",
            self.trace_enabled,
            request_id=request_id,
            status=response.status_code,
            elapsed_ms=elapsed_ms,
            artifact_count=len(artifacts),
            has_agent_result=any(artifact.get("name") == "agent-result" for artifact in artifacts),
        )
        return result
