import os
from datetime import datetime
from typing import Any


def is_trace_enabled(default: bool = False) -> bool:
    raw = os.getenv("A2A_TRACE_PROTOCOL")
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def shorten_text(value: str, limit: int = 80) -> str:
    cleaned = " ".join(value.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def trace_event(component: str, event: str, enabled: bool, **fields: Any) -> None:
    if not enabled:
        return
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    suffix = " ".join(f"{key}={fields[key]}" for key in fields if fields[key] is not None)
    line = f"{timestamp} [{component}] {event}"
    if suffix:
        line += f" | {suffix}"
    print(line, flush=True)
