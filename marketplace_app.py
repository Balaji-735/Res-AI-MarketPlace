import html
import json
import os
import urllib.parse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from core_agent import ChinookAgent
from marketplace_store import MarketplaceStore
from movie_agent import MemoryStore, MusicAssistantAgent


MARKETPLACE_DB_PATH = os.getenv("MARKETPLACE_DB_PATH", os.path.join(os.path.dirname(__file__), "marketplace.db"))
MARKETPLACE_CATALOG_PATH = os.getenv(
    "MARKETPLACE_CATALOG_PATH",
    os.path.join(os.path.dirname(__file__), "marketplace_catalog.json"),
)
MARKETPLACE_SECRET_KEY = os.getenv("MARKETPLACE_SECRET_KEY", "replace-with-marketplace-secret")
MARKETPLACE_BASE_URL = os.getenv("MARKETPLACE_BASE_URL", "")
MARKETPLACE_NAME = os.getenv("MARKETPLACE_NAME", "Agent Marketplace")
INTERNAL_AGENT_TIMEOUT = int(os.getenv("INTERNAL_AGENT_TIMEOUT", "60"))
MARKETPLACE_SESSION_COOKIE = "marketplace_session"


@dataclass
class LocalAgentBackend:
    agent_mode: str


@dataclass
class HttpAgentBackend:
    base_url: str
    bearer_token: str


class AgentRuntime:
    def get_a2a_result(
        self,
        listing: Dict[str, Any],
        question: str,
        auth_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError


class LocalAgentRuntime(AgentRuntime):
    def get_a2a_result(
        self,
        listing: Dict[str, Any],
        question: str,
        auth_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        agent = ChinookAgent(agent_mode=listing["backend_mode"])
        result = agent.answer_question(question)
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


class MusicAgentRuntime(AgentRuntime):
    def __init__(self) -> None:
        self.memory_by_purchase_id: Dict[int, MemoryStore] = {}

    def get_a2a_result(
        self,
        listing: Dict[str, Any],
        question: str,
        auth_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        purchase_id: Optional[int] = None
        if auth_context:
            try:
                purchase_id = int(auth_context.get("purchase_id")) if auth_context.get("purchase_id") is not None else None
            except (TypeError, ValueError):
                purchase_id = None

        memory = None
        if purchase_id is not None:
            memory = self.memory_by_purchase_id.get(purchase_id)
            if memory is None:
                memory = MemoryStore()
                self.memory_by_purchase_id[purchase_id] = memory

        agent = MusicAssistantAgent(memory=memory)
        mode = str(listing.get("backend_mode", "music"))
        result = agent.answer_question(question)

        if mode in {"music", "music_full"}:
            pass
        elif mode in {"music_sql", "music_sql_qa"}:
            if result.get("intent") != "sql_query":
                result = {
                    **result,
                    "answer": "This agent only supports music catalog SQL lookup questions (artists, albums, tracks, genres, playlists, customers, invoices, sales). Please ask a factual Chinook lookup question.",
                }
        elif mode in {"music_recommender", "music_recommendation"}:
            if result.get("intent") != "recommendation":
                result = {
                    **result,
                    "answer": "This agent only supports music recommendations. Ask for suggestions like: “Recommend sci-fi-like tracks” or “Suggest songs like AC/DC” or “Playlist for a relaxing mood”.",
                }
        elif mode in {"music_chat", "music_general_chat"}:
            if result.get("intent") != "general_chat":
                result = {
                    **result,
                    "answer": "This agent is for general chat about what it can do and how to use it. For database lookup or recommendations, buy the corresponding agent.",
                }
        else:
            raise HTTPException(status_code=500, detail=f"Unsupported music backend_mode: {mode}")

        return {
            "message": {
                "role": "agent",
                "parts": [{"type": "text", "text": result["answer"]}],
            },
            "artifacts": [
                {
                    "type": "application/json",
                    "name": "agent-result",
                    "data": {
                        **result,
                        "agent_mode": listing.get("backend_mode", "music"),
                    },
                }
            ],
            "metadata": {
                "agent_mode": listing.get("backend_mode", "music"),
                "latency_ms": result["latency_ms"],
                "token_usage": result["token_usage"],
            },
        }


class HttpAgentRuntime(AgentRuntime):
    def __init__(self, timeout: int = INTERNAL_AGENT_TIMEOUT) -> None:
        self.timeout = timeout

    def get_a2a_result(
        self,
        listing: Dict[str, Any],
        question: str,
        auth_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base_url = str(listing["internal_base_url"]).rstrip("/")
        bearer_token = str(listing["internal_bearer_token"])
        payload = {
            "jsonrpc": "2.0",
            "id": "1",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": question}],
                }
            },
        }
        response = requests.post(
            f"{base_url}/a2a",
            headers={
                "Authorization": f"Bearer {bearer_token}",
                "Content-Type": "application/json",
            },
            data=json.dumps(payload),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["result"]


def load_catalog(catalog_path: str = MARKETPLACE_CATALOG_PATH) -> List[Dict[str, Any]]:
    with open(catalog_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_base_url(request: Request) -> str:
    if MARKETPLACE_BASE_URL:
        return MARKETPLACE_BASE_URL.rstrip("/")
    return str(request.base_url).rstrip("/")


def build_agent_card(listing: Dict[str, Any], request: Request) -> Dict[str, Any]:
    base_url = resolve_base_url(request)
    agent_id = listing["agent_id"]
    return {
        "protocolVersion": listing.get("protocol_version", "0.3"),
        "name": listing["name"],
        "description": listing["description"],
        "url": f"{base_url}/agents/{agent_id}/a2a",
        "version": listing["version"],
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "authentication": {
            "schemes": ["bearer"],
            "instructions": "Send Authorization: Bearer <purchase-token> with all requests.",
        },
        "skills": [
            {
                "id": agent_id,
                "name": listing["name"],
                "description": listing["description"],
                "tags": listing.get("tags", []),
                "examples": listing.get("examples", []),
            }
        ],
    }


def require_session_user(request: Request, store: MarketplaceStore) -> Dict[str, Any]:
    session_token = request.cookies.get(MARKETPLACE_SESSION_COOKIE)
    if not session_token:
        raise HTTPException(status_code=401, detail="Log in to access marketplace purchases.")
    user = store.get_user_by_session(str(session_token))
    if not user:
        raise HTTPException(status_code=401, detail="Session user was not found.")
    return user


def require_owned_agent_access(agent_id: str, request: Request, store: MarketplaceStore) -> Dict[str, Any]:
    user = require_session_user(request, store)
    if not store.user_has_active_purchase(int(user["id"]), agent_id):
        raise HTTPException(status_code=403, detail="You have not purchased this agent.")
    return user


def extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Bearer token required.")
    token = auth_header.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="Bearer token required.")
    return token


def _marketplace_styles() -> str:
    return """
:root {
  --bg0: #0b1020;
  --bg1: #121a30;
  --surface: rgba(255, 255, 255, 0.06);
  --surface2: rgba(255, 255, 255, 0.09);
  --border: rgba(255, 255, 255, 0.12);
  --text: #eef2ff;
  --muted: #a8b4e6;
  --accent: #7c3aed;
  --accent2: #22d3ee;
  --danger: #fb7185;
  --radius: 14px;
  --shadow: 0 18px 50px rgba(0, 0, 0, 0.45);
  --font: "DM Sans", system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, Consolas, monospace;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  min-height: 100vh;
  font-family: var(--font);
  color: var(--text);
  line-height: 1.55;
  background:
    radial-gradient(1200px 600px at 12% -10%, rgba(124, 58, 237, 0.35), transparent 55%),
    radial-gradient(900px 500px at 88% 0%, rgba(34, 211, 238, 0.2), transparent 50%),
    linear-gradient(165deg, var(--bg0), var(--bg1) 45%, #0a0f1c);
}
a { color: #c4d0ff; text-decoration: none; }
a:hover { color: #fff; text-decoration: underline; text-underline-offset: 3px; }
.shell { max-width: 1040px; margin: 0 auto; padding: 28px 20px 56px; }
.topbar {
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 16px; margin-bottom: 28px;
}
.brand {
  display: flex; flex-direction: column; gap: 4px;
}
.brand-mark {
  font-weight: 700; letter-spacing: 0.02em; font-size: 1.15rem;
  background: linear-gradient(90deg, #e9e4ff, #a5f3fc);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.brand-tag { font-size: 0.82rem; color: var(--muted); }
.nav {
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  padding: 6px; border-radius: 999px;
  background: var(--surface); border: 1px solid var(--border);
  box-shadow: var(--shadow);
}
.nav a {
  padding: 8px 14px; border-radius: 999px; color: var(--muted); font-size: 0.9rem; font-weight: 500;
  text-decoration: none;
}
.nav a:hover { color: var(--text); background: var(--surface2); text-decoration: none; }
.page-head { margin-bottom: 22px; }
.page-head h1 {
  margin: 0 0 8px; font-size: clamp(1.55rem, 3vw, 2rem); font-weight: 700; letter-spacing: -0.02em;
}
.page-head p { margin: 0; color: var(--muted); max-width: 62ch; }
.banner {
  padding: 14px 18px; border-radius: var(--radius); margin-bottom: 22px;
  border: 1px solid var(--border); background: var(--surface);
}
.banner strong { color: #fff; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 22px 22px 20px;
  margin: 0 0 18px;
  box-shadow: var(--shadow);
  backdrop-filter: blur(10px);
}
.card h2 { margin: 0 0 10px; font-size: 1.2rem; letter-spacing: -0.01em; }
.card > p:last-child { margin-bottom: 0; }
.catalog-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 18px;
}
.catalog-card { display: flex; flex-direction: column; gap: 10px; margin-bottom: 0; height: 100%; }
.catalog-card .btn-secondary { margin-top: 0; }
.catalog-card p { margin: 0; color: var(--muted); font-size: 0.95rem; flex: 1; }
.price-row { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.price { font-weight: 700; font-size: 1.05rem; color: #fff; }
.tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
.tag {
  font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;
  padding: 4px 10px; border-radius: 999px;
  border: 1px solid var(--border); color: var(--muted); background: rgba(0,0,0,0.2);
}
.mono, code, pre {
  font-family: var(--mono);
  font-size: 0.82rem;
}
.mono, code {
  background: rgba(0, 0, 0, 0.35);
  padding: 3px 8px; border-radius: 8px;
  border: 1px solid var(--border);
  word-break: break-all;
}
pre {
  background: rgba(0, 0, 0, 0.45);
  color: #dbeafe;
  padding: 14px 16px;
  border-radius: 12px;
  overflow-x: auto;
  border: 1px solid var(--border);
  line-height: 1.45;
}
a.button, button[type="submit"], .btn-secondary {
  display: inline-flex; align-items: center; justify-content: center;
  gap: 8px;
  margin-top: 4px;
  padding: 10px 18px;
  border-radius: 10px;
  font-weight: 600;
  font-size: 0.92rem;
  border: none;
  cursor: pointer;
  text-decoration: none;
  transition: transform 0.12s ease, box-shadow 0.12s ease, background 0.12s ease;
}
a.button, button[type="submit"] {
  color: #0b1020;
  background: linear-gradient(120deg, #c4b5fd, #67e8f9);
  box-shadow: 0 10px 28px rgba(124, 58, 237, 0.35);
}
a.button:hover, button[type="submit"]:hover {
  transform: translateY(-1px);
  box-shadow: 0 14px 34px rgba(34, 211, 238, 0.25);
  text-decoration: none;
  color: #0b1020;
}
.btn-secondary {
  background: transparent;
  color: var(--text);
  border: 1px solid var(--border);
  box-shadow: none;
}
.btn-secondary:hover { background: var(--surface2); text-decoration: none; color: var(--text); }
.field { margin-bottom: 16px; }
.field label { display: block; font-size: 0.85rem; font-weight: 600; color: #dbe4ff; margin-bottom: 6px; }
input[type="text"], input[type="password"], textarea {
  width: 100%; max-width: 100%;
  padding: 11px 14px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: rgba(0, 0, 0, 0.35);
  color: var(--text);
  font-family: var(--font);
  font-size: 0.95rem;
}
input:focus, textarea:focus {
  outline: none;
  border-color: rgba(167, 139, 250, 0.7);
  box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.25);
}
textarea { max-width: 100%; min-height: 120px; resize: vertical; }
ul.examples { margin: 8px 0 0; padding-left: 1.15rem; color: var(--muted); }
ul.examples li { margin: 6px 0; }
.answer {
  background: rgba(0, 0, 0, 0.35);
  border-left: 4px solid var(--accent2);
  padding: 14px 16px;
  border-radius: 0 12px 12px 0;
  white-space: pre-wrap;
  color: #e8ecff;
}
.split-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; align-items: center; }
.muted { color: var(--muted); font-size: 0.9rem; }
.divider { height: 1px; background: var(--border); margin: 18px 0; }
.footer-note { margin-top: 36px; text-align: center; font-size: 0.8rem; color: var(--muted); }
"""


def html_page(title: str, body: str) -> HTMLResponse:
    safe_title = html.escape(title)
    safe_brand = html.escape(MARKETPLACE_NAME)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{safe_title} · {safe_brand}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet" />
  <style>{_marketplace_styles()}</style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <a href="/catalog" class="brand-mark" style="text-decoration:none;">{safe_brand}</a>
        <span class="brand-tag">Discover and run Chinook agents</span>
      </div>
      <nav class="nav" aria-label="Main">
        <a href="/catalog">Catalog</a>
        <a href="/my-agents">My agents</a>
        <a href="/login">Log in</a>
        <a href="/signup">Sign up</a>
        <a href="/logout">Log out</a>
      </nav>
    </header>
    <main>
      <div class="page-head">
        <h1>{safe_title}</h1>
      </div>
      {body}
    </main>
    <p class="footer-note">Local demo marketplace · keep purchase tokens private</p>
  </div>
</body>
</html>"""
    return HTMLResponse(doc)


def create_marketplace_app(
    store: Optional[MarketplaceStore] = None,
    catalog: Optional[List[Dict[str, Any]]] = None,
    runtimes: Optional[Dict[str, AgentRuntime]] = None,
) -> FastAPI:
    app = FastAPI(title=MARKETPLACE_NAME)

    resolved_store = store or MarketplaceStore(MARKETPLACE_DB_PATH)
    resolved_catalog = catalog or load_catalog()
    catalog_map = {item["agent_id"]: item for item in resolved_catalog}
    resolved_runtimes = runtimes or {
        "local": LocalAgentRuntime(),
        "music_local": MusicAgentRuntime(),
        "a2a_http": HttpAgentRuntime(),
    }

    def get_listing(agent_id: str) -> Dict[str, Any]:
        listing = catalog_map.get(agent_id)
        if not listing:
            raise HTTPException(status_code=404, detail="Agent not found.")
        return listing

    def run_agent_for_question(agent_id: str, question: str) -> Dict[str, Any]:
        listing = get_listing(agent_id)
        runtime = resolved_runtimes.get(str(listing.get("backend_type", "local")))
        if not runtime:
            raise HTTPException(status_code=500, detail="Unsupported agent backend type.")
        return runtime.get_a2a_result(listing, question)

    def extract_question(body: Dict[str, Any]) -> str:
        params = body.get("params", {})
        message = params.get("message", {})
        parts = message.get("parts", [])
        for part in parts:
            if part.get("type") == "text" and part.get("text"):
                return str(part["text"])
        if params.get("question"):
            return str(params["question"])
        return ""

    def authorize_agent_access(agent_id: str, request: Request) -> Dict[str, Any]:
        token = extract_bearer_token(request)
        record = resolved_store.validate_agent_token(agent_id, token)
        if not record:
            raise HTTPException(status_code=401, detail="Invalid or inactive purchase token.")
        return {
            "purchase_id": record.purchase_id,
            "user_id": record.user_id,
            "agent_id": record.agent_id,
            "token_prefix": record.token_prefix,
        }

    @app.get("/", response_class=HTMLResponse)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/catalog", status_code=302)

    @app.get("/catalog", response_class=HTMLResponse)
    def catalog_page(request: Request) -> HTMLResponse:
        user = None
        try:
            user = require_session_user(request, resolved_store)
        except HTTPException:
            user = None
        cards = []
        for listing in resolved_catalog:
            name = html.escape(str(listing["name"]))
            desc = html.escape(str(listing["description"]))
            price = html.escape(str(listing["price_display"]))
            raw_id = str(listing["agent_id"])
            tag_spans = "".join(
                f'<span class="tag">{html.escape(str(t))}</span>' for t in listing.get("tags", [])
            )
            cards.append(
                f"""
                <article class="card catalog-card">
                  <h2>{name}</h2>
                  <p>{desc}</p>
                  <div class="price-row">
                    <span class="price">{price}</span>
                    <a class="btn-secondary" href="/catalog/{raw_id}">Details →</a>
                  </div>
                  <div class="tags">{tag_spans}</div>
                </article>
                """
            )
        intro = (
            f'<div class="banner">Signed in as <strong>{html.escape(str(user.get("username")))}</strong>. '
            f'<span class="muted">You can purchase agents and open chat from the catalog.</span></div>'
            if user
            else '<div class="banner"><span class="muted">Browse the catalog anonymously. </span>'
            '<strong>Log in</strong> to purchase agents and use <em>My agents</em>.</div>'
        )
        grid = f'<div class="catalog-grid">{"".join(cards)}</div>'
        return html_page("Catalog", intro + grid)

    @app.get("/catalog/{agent_id}", response_class=HTMLResponse)
    def agent_detail(agent_id: str, request: Request) -> HTMLResponse:
        listing = get_listing(agent_id)
        is_logged_in = bool(request.cookies.get(MARKETPLACE_SESSION_COOKIE))
        buy_cta = (
            f'<a class="button" href="/buy/{agent_id}">Purchase {html.escape(str(listing["name"]))}</a>'
            if is_logged_in
            else '<a class="button" href="/login">Log in to purchase</a>'
        )
        examples = "".join(
            f"<li>{html.escape(str(example))}</li>" for example in listing.get("examples", [])
        )
        tags = "".join(f'<span class="tag">{html.escape(str(t))}</span>' for t in listing.get("tags", []))
        body = f"""
        <div class="card">
          <p class="muted" style="margin-top:0;">{html.escape(str(listing["description"]))}</p>
          <div class="divider"></div>
          <div class="price-row">
            <span class="price">{html.escape(str(listing["price_display"]))}</span>
            <span class="mono">v{html.escape(str(listing["version"]))}</span>
          </div>
          <p class="muted" style="margin-bottom:8px;">Capability mode: <span class="mono">{html.escape(str(listing.get("backend_mode", listing.get("backend_type", "unknown"))))}</span></p>
          <div class="tags" style="margin-bottom:14px;">{tags}</div>
          <p style="margin-bottom:8px;"><strong>Try asking</strong></p>
          <ul class="examples">{examples}</ul>
          <div class="split-actions">{buy_cta}</div>
        </div>
        """
        return html_page(str(listing["name"]), body)

    @app.get("/signup", response_class=HTMLResponse)
    def signup_page() -> HTMLResponse:
        body = """
        <div class="card">
          <p class="muted" style="margin-top:0;">Create a <strong>workplace</strong> (your org) and the first <strong>admin</strong> user.</p>
          <form method="post" action="/signup">
            <div class="field">
              <label for="workplace">Workplace</label>
              <input id="workplace" type="text" name="workplace" placeholder="e.g. acme" required autocomplete="organization" />
            </div>
            <div class="field">
              <label for="username">Username</label>
              <input id="username" type="text" name="username" placeholder="e.g. jane" required autocomplete="username" />
            </div>
            <div class="field">
              <label for="display_name">Display name</label>
              <input id="display_name" type="text" name="display_name" placeholder="Jane Doe" required autocomplete="name" />
            </div>
            <div class="field">
              <label for="password">Password</label>
              <input id="password" type="password" name="password" required autocomplete="new-password" />
            </div>
            <button type="submit">Create account</button>
          </form>
        </div>
        """
        return html_page("Sign up", body)

    @app.post("/signup")
    async def signup_submit(request: Request) -> RedirectResponse:
        raw_body = (await request.body()).decode("utf-8")
        form = urllib.parse.parse_qs(raw_body)
        workplace = str(form.get("workplace", [""])[0]).strip()
        username = str(form.get("username", [""])[0]).strip()
        display_name = str(form.get("display_name", [""])[0]).strip()
        password = str(form.get("password", [""])[0]).strip()
        if not workplace or not username or not display_name or not password:
            raise HTTPException(status_code=400, detail="All fields are required.")

        try:
            wp = resolved_store.create_workplace(workplace)
            user = resolved_store.create_user(username, display_name, password, workplace_id=int(wp["id"]), role="admin")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not create account: {exc}")

        session = resolved_store.create_session(int(user["id"]))
        response = RedirectResponse(url="/catalog", status_code=302)
        response.set_cookie(MARKETPLACE_SESSION_COOKIE, str(session["session_token"]), httponly=True)
        return response

    @app.get("/login", response_class=HTMLResponse)
    def login_page() -> HTMLResponse:
        body = """
        <div class="card">
          <p class="muted" style="margin-top:0;">Log in to purchase agents and open secured chat.</p>
          <form method="post" action="/login">
            <div class="field">
              <label for="login_user">Username</label>
              <input id="login_user" type="text" name="username" required autocomplete="username" />
            </div>
            <div class="field">
              <label for="login_pass">Password</label>
              <input id="login_pass" type="password" name="password" required autocomplete="current-password" />
            </div>
            <button type="submit">Log in</button>
          </form>
          <p class="muted" style="margin-top:18px;">New here? <a href="/signup">Create an account</a></p>
        </div>
        """
        return html_page("Login", body)

    @app.post("/login")
    async def login_submit(request: Request) -> RedirectResponse:
        raw_body = (await request.body()).decode("utf-8")
        form = urllib.parse.parse_qs(raw_body)
        username = str(form.get("username", [""])[0]).strip()
        password = str(form.get("password", [""])[0]).strip()
        if not username or not password:
            raise HTTPException(status_code=400, detail="Username and password required.")
        user = resolved_store.authenticate_user(username, password)
        if not user:
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        session = resolved_store.create_session(int(user["id"]))
        response = RedirectResponse(url="/catalog", status_code=302)
        response.set_cookie(MARKETPLACE_SESSION_COOKIE, str(session["session_token"]), httponly=True)
        return response

    @app.get("/logout")
    def logout(request: Request) -> RedirectResponse:
        session_token = request.cookies.get(MARKETPLACE_SESSION_COOKIE)
        if session_token:
            try:
                resolved_store.deactivate_session(str(session_token))
            except Exception:
                pass
        response = RedirectResponse(url="/catalog", status_code=302)
        response.delete_cookie(MARKETPLACE_SESSION_COOKIE)
        return response

    @app.get("/buy/{agent_id}", response_class=HTMLResponse)
    def buy_agent(agent_id: str, request: Request) -> HTMLResponse:
        user = require_session_user(request, resolved_store)
        listing = get_listing(agent_id)
        purchase = resolved_store.create_purchase(int(user["id"]), agent_id)
        base_url = resolve_base_url(request)
        card_url = f"{base_url}/agents/{agent_id}/.well-known/agent-card.json"
        agent_url = f"{base_url}/agents/{agent_id}/a2a"
        ln = html.escape(str(listing["name"]))
        buyer = html.escape(str(user["display_name"]))
        pid = html.escape(str(purchase["purchase_id"]))
        tok = html.escape(str(purchase["access_token"]))
        curl_card = html.escape(
            f'curl -H "Authorization: Bearer {purchase["access_token"]}" "{card_url}"'
        )
        sample_payload = {
            "jsonrpc": "2.0",
            "id": "1",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"type": "text", "text": "Suggest songs like AC/DC"}],
                }
            },
        }
        curl_a2a = html.escape(
            "curl -X POST "
            f'-H "Authorization: Bearer {purchase["access_token"]}" '
            '-H "Content-Type: application/json" '
            f'"{agent_url}" '
            f"-d '{json.dumps(sample_payload)}'"
        )
        ps_chat = html.escape(
            "powershell -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\chat_marketplace_agent.ps1 "
            f'-Token "<paste access token from above>" -AgentId "{agent_id}"'
        )
        body = f"""
        <div class="card">
          <p style="margin-top:0;"><span class="muted">Purchased</span><br/><strong style="font-size:1.15rem;">{ln}</strong></p>
          <div class="divider"></div>
          <p><strong>Buyer</strong><br/><span class="muted">{buyer}</span></p>
          <p><strong>Purchase ID</strong><br/><span class="mono">{pid}</span></p>
          <div class="split-actions">
            <a class="button" href="/my-agents/{agent_id}/chat">Open chat</a>
            <a class="btn-secondary" href="/my-agents/{agent_id}/card">View agent card</a>
          </div>
          <div class="divider"></div>
          <p class="muted" style="margin-bottom:6px;">Agent card URL</p>
          <p><code>{html.escape(card_url)}</code></p>
          <p class="muted" style="margin-bottom:6px;">Developer A2A URL</p>
          <p><code>{html.escape(agent_url)}</code></p>
          <p class="muted" style="margin-bottom:6px;">Access token <span style="color:var(--danger);">(secret)</span></p>
          <p><code>{tok}</code></p>
          <p class="muted" style="margin-top:16px;margin-bottom:6px;">curl · fetch agent card</p>
          <pre>{curl_card}</pre>
          <p class="muted" style="margin-bottom:6px;">curl · send a message (A2A)</p>
          <pre>{curl_a2a}</pre>
          <p class="muted" style="margin-top:16px;margin-bottom:6px;">PowerShell · interactive chat (same API URL + token)</p>
          <p class="muted" style="margin-top:0;">Run from your project folder (where <code>scripts</code> lives). Replace the token placeholder with the value above.</p>
          <pre>{ps_chat}</pre>
        </div>
        """
        return html_page("Purchase complete", body)

    @app.get("/my-agents", response_class=HTMLResponse)
    def my_agents(request: Request) -> HTMLResponse:
        user = require_session_user(request, resolved_store)
        purchases = resolved_store.list_purchases_for_user(int(user["id"]))
        if not purchases:
            return html_page(
                "My agents",
                '<div class="card"><p class="muted" style="margin:0;">You have not purchased any agents yet. '
                'Browse the <a href="/catalog">catalog</a> to get started.</p></div>',
            )

        base_url = resolve_base_url(request)
        cards = []
        for purchase in purchases:
            listing = get_listing(str(purchase["agent_id"]))
            card_url = f"{base_url}/agents/{purchase['agent_id']}/.well-known/agent-card.json"
            agent_url = f"{base_url}/agents/{purchase['agent_id']}/a2a"
            chat_url = f"/my-agents/{purchase['agent_id']}/chat"
            aname = html.escape(str(listing["name"]))
            st = html.escape(str(purchase["status"]))
            tpre = html.escape(str(purchase["token_prefix"]))
            paid = html.escape(str(purchase["agent_id"]))
            cards.append(
                f"""
                <article class="card">
                  <h2>{aname}</h2>
                  <p class="muted" style="margin-top:0;">Status: <strong>{st}</strong> · token prefix <span class="mono">{tpre}…</span></p>
                  <div class="split-actions">
                    <a class="button" href="{chat_url}">Chat</a>
                    <a class="btn-secondary" href="/my-agents/{paid}/card">Agent card</a>
                  </div>
                  <div class="divider"></div>
                  <p class="muted" style="margin-bottom:6px;">Agent card URL</p>
                  <p><code>{html.escape(card_url)}</code></p>
                  <p class="muted" style="margin-bottom:6px;">A2A URL</p>
                  <p><code>{html.escape(agent_url)}</code></p>
                </article>
                """
            )
        return html_page("My agents", "".join(cards))

    @app.get("/my-agents/{agent_id}/chat", response_class=HTMLResponse)
    def owned_agent_chat_page(agent_id: str, request: Request) -> HTMLResponse:
        listing = get_listing(agent_id)
        require_owned_agent_access(agent_id, request, resolved_store)
        default_question = html.escape(str(listing.get("examples", ["How many invoices exist in the database?"])[0]))
        aid = html.escape(agent_id)
        lname = html.escape(str(listing["name"]))
        body = f"""
        <div class="card">
          <p class="muted" style="margin-top:0;">Chat with <strong>{lname}</strong>. Your session authorizes the marketplace to call this agent for you.</p>
          <form method="post" action="/my-agents/{aid}/chat">
            <div class="field">
              <label for="question">Your question</label>
              <textarea id="question" name="question" rows="5">{default_question}</textarea>
            </div>
            <button type="submit">Send</button>
          </form>
        </div>
        """
        return html_page(f"Chat · {listing['name']}", body)

    @app.post("/my-agents/{agent_id}/chat", response_class=HTMLResponse)
    async def owned_agent_chat_submit(agent_id: str, request: Request) -> HTMLResponse:
        listing = get_listing(agent_id)
        user = require_owned_agent_access(agent_id, request, resolved_store)
        raw_body = (await request.body()).decode("utf-8")
        form = urllib.parse.parse_qs(raw_body)
        question = str(form.get("question", [""])[0]).strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question is required.")
        runtime = resolved_runtimes.get(str(listing.get("backend_type", "local")))
        if not runtime:
            raise HTTPException(status_code=500, detail="Unsupported agent backend type.")
        purchase_id = resolved_store.get_latest_active_purchase_id(int(user["id"]), agent_id)
        auth_context = {"purchase_id": purchase_id, "user_id": int(user["id"]), "agent_id": agent_id} if purchase_id else None
        result = runtime.get_a2a_result(listing, question, auth_context=auth_context)
        answer = ""
        message = result.get("message", {})
        for part in message.get("parts", []):
            if part.get("type") == "text":
                answer = str(part.get("text", ""))
                break
        if not answer:
            answer = json.dumps(result, indent=2, default=str)
        aid = html.escape(agent_id)
        body = f"""
        <div class="card">
          <p style="margin-top:0;"><strong>{html.escape(str(listing['name']))}</strong></p>
          <p class="muted" style="margin-bottom:6px;">Your question</p>
          <div class="answer">{html.escape(question)}</div>
          <p class="muted" style="margin:16px 0 6px;">Answer</p>
          <div class="answer">{html.escape(answer)}</div>
          <div class="split-actions" style="margin-top:18px;">
            <a class="button" href="/my-agents/{aid}/chat">Ask another</a>
            <a class="btn-secondary" href="/my-agents">Back to my agents</a>
          </div>
        </div>
        """
        return html_page(f"Chat · {listing['name']}", body)

    @app.get("/my-agents/{agent_id}/card", response_class=HTMLResponse)
    def owned_agent_card_view(agent_id: str, request: Request) -> HTMLResponse:
        listing = get_listing(agent_id)
        require_owned_agent_access(agent_id, request, resolved_store)
        card = build_agent_card(listing, request)
        card_json = json.dumps(card, indent=2)
        body = f"""
        <div class="card">
          <p class="muted" style="margin-top:0;">Buyer view of the Agent Card for <strong>{html.escape(str(listing['name']))}</strong>.</p>
          <p class="muted">External clients must still send <code>Authorization: Bearer &lt;purchase-token&gt;</code> to the JSON endpoints.</p>
          <pre>{html.escape(card_json)}</pre>
        </div>
        """
        return html_page(f"Agent card · {listing['name']}", body)

    @app.get("/agents/{agent_id}/.well-known/agent-card.json")
    def purchased_agent_card(agent_id: str, request: Request) -> JSONResponse:
        listing = get_listing(agent_id)
        authorize_agent_access(agent_id, request)
        return JSONResponse(build_agent_card(listing, request))

    @app.post("/agents/{agent_id}/a2a")
    async def purchased_agent_a2a(agent_id: str, request: Request) -> JSONResponse:
        listing = get_listing(agent_id)
        auth_context = authorize_agent_access(agent_id, request)
        body = await request.json()
        method = body.get("method")
        request_id = body.get("id")

        if method == "agent.getCard":
            return JSONResponse({"jsonrpc": "2.0", "id": request_id, "result": build_agent_card(listing, request)})

        if method not in {"message/send", "tasks/send"}:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}},
                status_code=400,
            )

        params = body.get("params", {})
        question = extract_question(body)
        if not question:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32602, "message": "No text question found in request payload."}},
                status_code=400,
            )

        runtime = resolved_runtimes.get(str(listing.get("backend_type", "local")))
        if not runtime:
            raise HTTPException(status_code=500, detail="Unsupported agent backend type.")
        result = runtime.get_a2a_result(listing, question, auth_context=auth_context)
        return JSONResponse({"jsonrpc": "2.0", "id": request_id, "result": result})

    return app


app = create_marketplace_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("marketplace_app:app", host="127.0.0.1", port=8020, reload=False)
