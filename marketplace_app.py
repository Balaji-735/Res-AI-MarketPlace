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


def html_page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(
        f"""
        <html>
        <head>
          <title>{title}</title>
          <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.5; }}
            .card {{ border: 1px solid #d0d7de; border-radius: 10px; padding: 18px; margin: 18px 0; }}
            .mono {{ font-family: Consolas, monospace; background: #f6f8fa; padding: 2px 6px; border-radius: 6px; }}
            a.button {{ display: inline-block; margin-top: 10px; padding: 8px 12px; background: #0b5fff; color: white; text-decoration: none; border-radius: 8px; }}
            textarea {{ width: 100%; max-width: 760px; min-height: 90px; padding: 10px; }}
            button {{ padding: 8px 12px; background: #0b5fff; color: white; border: 0; border-radius: 8px; cursor: pointer; }}
            .answer {{ background: #f6f8fa; border-left: 4px solid #0b5fff; padding: 12px; white-space: pre-wrap; }}
          </style>
        </head>
        <body>
          <h1>{title}</h1>
          <p><a href="/">Home</a> | <a href="/catalog">Catalog</a> | <a href="/my-agents">My Agents</a> | <a href="/login">Login</a> | <a href="/signup">Sign up</a> | <a href="/logout">Logout</a></p>
          {body}
        </body>
        </html>
        """
    )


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
            cards.append(
                f"""
                <div class="card">
                  <h2>{listing['name']}</h2>
                  <p>{listing['description']}</p>
                  <p><strong>Price:</strong> {listing['price_display']}</p>
                  <p><strong>Tags:</strong> {", ".join(listing.get('tags', []))}</p>
                  <p><a href="/catalog/{listing['agent_id']}">View details</a></p>
                </div>
                """
            )
        intro = (
            f"<p>Signed in as <strong>{html.escape(str(user.get('username')))}</strong>.</p>" if user else
            "<p>You are browsing anonymously. Log in to buy agents.</p>"
        )
        return html_page("Agent Marketplace Catalog", intro + "".join(cards))

    @app.get("/catalog/{agent_id}", response_class=HTMLResponse)
    def agent_detail(agent_id: str, request: Request) -> HTMLResponse:
        listing = get_listing(agent_id)
        is_logged_in = bool(request.cookies.get(MARKETPLACE_SESSION_COOKIE))
        buy_cta = (
            f'<a class="button" href="/buy/{agent_id}">Mock Buy {listing["name"]}</a>'
            if is_logged_in
            else '<a class="button" href="/login">Log in to buy</a>'
        )
        examples = "".join(f"<li>{example}</li>" for example in listing.get("examples", []))
        body = f"""
        <div class="card">
          <p>{listing['description']}</p>
          <p><strong>Price:</strong> {listing['price_display']}</p>
          <p><strong>Version:</strong> {listing['version']}</p>
          <p><strong>Backend:</strong> {listing.get('backend_mode', listing.get('backend_type', 'unknown'))}</p>
          <p><strong>Examples:</strong></p>
          <ul>{examples}</ul>
          {buy_cta}
        </div>
        """
        return html_page(listing["name"], body)

    @app.get("/signup", response_class=HTMLResponse)
    def signup_page() -> HTMLResponse:
        body = """
        <div class="card">
          <p>Create a workplace and a user account.</p>
          <form method="post" action="/signup">
            <label><strong>Workplace</strong></label><br/>
            <input type="text" name="workplace" style="width: 360px; padding: 8px;" placeholder="acme" required/><br/><br/>
            <label><strong>Username</strong></label><br/>
            <input type="text" name="username" style="width: 360px; padding: 8px;" placeholder="jane" required/><br/><br/>
            <label><strong>Display name</strong></label><br/>
            <input type="text" name="display_name" style="width: 360px; padding: 8px;" placeholder="Jane Doe" required/><br/><br/>
            <label><strong>Password</strong></label><br/>
            <input type="password" name="password" style="width: 360px; padding: 8px;" required/><br/><br/>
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
          <p>Log in to buy and use agents.</p>
          <form method="post" action="/login">
            <label><strong>Username</strong></label><br/>
            <input type="text" name="username" style="width: 360px; padding: 8px;" required/><br/><br/>
            <label><strong>Password</strong></label><br/>
            <input type="password" name="password" style="width: 360px; padding: 8px;" required/><br/><br/>
            <button type="submit">Log in</button>
          </form>
          <p>New here? <a href="/signup">Create an account</a>.</p>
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
        body = f"""
        <div class="card">
          <p><strong>Purchased agent:</strong> {listing['name']}</p>
          <p><strong>Buyer:</strong> {user['display_name']}</p>
          <p><strong>Purchase ID:</strong> {purchase['purchase_id']}</p>
          <p><strong>Agent card URL:</strong> <span class="mono">{card_url}</span></p>
          <p><strong>Chat page:</strong> <a href="/my-agents/{agent_id}/chat">Chat with this agent</a></p>
          <p><strong>Developer A2A API URL:</strong> <span class="mono">{agent_url}</span></p>
          <p><strong>Browser card view:</strong> <a href="/my-agents/{agent_id}/card">Open authenticated card in browser</a></p>
          <p><strong>Access token:</strong> <span class="mono">{purchase['access_token']}</span></p>
          <p><strong>curl example:</strong></p>
          <pre>curl -H "Authorization: Bearer {purchase['access_token']}" "{card_url}"</pre>
          <pre>curl -X POST -H "Authorization: Bearer {purchase['access_token']}" -H "Content-Type: application/json" "{agent_url}" -d '{{"jsonrpc":"2.0","id":"1","method":"message/send","params":{{"message":{{"role":"user","parts":[{{"type":"text","text":"How many invoices exist in the database?"}}]}}}}}}'</pre>
        </div>
        """
        return html_page("Purchase Complete", body)

    @app.get("/my-agents", response_class=HTMLResponse)
    def my_agents(request: Request) -> HTMLResponse:
        user = require_session_user(request, resolved_store)
        purchases = resolved_store.list_purchases_for_user(int(user["id"]))
        if not purchases:
            return html_page("My Agents", "<p>You have not purchased any agents yet.</p>")

        base_url = resolve_base_url(request)
        cards = []
        for purchase in purchases:
            listing = get_listing(str(purchase["agent_id"]))
            card_url = f"{base_url}/agents/{purchase['agent_id']}/.well-known/agent-card.json"
            agent_url = f"{base_url}/agents/{purchase['agent_id']}/a2a"
            chat_url = f"/my-agents/{purchase['agent_id']}/chat"
            cards.append(
                f"""
                <div class="card">
                  <h2>{listing['name']}</h2>
                  <p><strong>Status:</strong> {purchase['status']}</p>
                  <p><strong>Token prefix:</strong> <span class="mono">{purchase['token_prefix']}...</span></p>
                  <p><strong>Agent card URL:</strong> <span class="mono">{card_url}</span></p>
                  <p><strong>Chat page:</strong> <a class="button" href="{chat_url}">Chat with agent</a></p>
                  <p><strong>Developer A2A API URL:</strong> <span class="mono">{agent_url}</span></p>
                  <p><a href="/my-agents/{purchase['agent_id']}/card">Open authenticated card in browser</a></p>
                </div>
                """
            )
        return html_page("My Agents", "".join(cards))

    @app.get("/my-agents/{agent_id}/chat", response_class=HTMLResponse)
    def owned_agent_chat_page(agent_id: str, request: Request) -> HTMLResponse:
        listing = get_listing(agent_id)
        require_owned_agent_access(agent_id, request, resolved_store)
        default_question = html.escape(str(listing.get("examples", ["How many invoices exist in the database?"])[0]))
        body = f"""
        <div class="card">
          <p>You are chatting with <strong>{listing['name']}</strong>. Ask a question and the marketplace will securely call the purchased agent for you.</p>
          <form method="post" action="/my-agents/{agent_id}/chat">
            <label for="question"><strong>Your question</strong></label><br/>
            <textarea id="question" name="question">{default_question}</textarea><br/><br/>
            <button type="submit">Ask Agent</button>
          </form>
        </div>
        """
        return html_page(f"Chat with {listing['name']}", body)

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
        body = f"""
        <div class="card">
          <p><strong>Agent:</strong> {html.escape(str(listing['name']))}</p>
          <p><strong>Your question:</strong></p>
          <div class="answer">{html.escape(question)}</div>
          <p><strong>Agent answer:</strong></p>
          <div class="answer">{html.escape(answer)}</div>
          <p><a class="button" href="/my-agents/{agent_id}/chat">Ask another question</a></p>
        </div>
        """
        return html_page(f"Chat with {listing['name']}", body)

    @app.get("/my-agents/{agent_id}/card", response_class=HTMLResponse)
    def owned_agent_card_view(agent_id: str, request: Request) -> HTMLResponse:
        listing = get_listing(agent_id)
        require_owned_agent_access(agent_id, request, resolved_store)
        card = build_agent_card(listing, request)
        card_json = json.dumps(card, indent=2)
        body = f"""
        <div class="card">
          <p>This is the authenticated buyer view of the agent card for <strong>{listing['name']}</strong>.</p>
          <p>The API endpoint still requires a bearer token for external clients, but you can inspect the card here in the browser because you are logged in and own this purchase.</p>
          <pre>{card_json}</pre>
        </div>
        """
        return html_page(f"{listing['name']} Card", body)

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
