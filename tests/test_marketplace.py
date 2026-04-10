import os
import re
import sqlite3
import tempfile
import unittest

from fastapi.testclient import TestClient

from marketplace_app import create_marketplace_app
from marketplace_store import MarketplaceStore


class FakeRuntime:
    def __init__(self):
        self.questions = []

    def get_a2a_result(self, listing, question):
        self.questions.append((listing["agent_id"], question))
        return {
            "message": {
                "role": "agent",
                "parts": [{"type": "text", "text": f"Answer for: {question}"}],
            },
            "artifacts": [
                {
                    "type": "application/json",
                    "name": "agent-result",
                    "data": {
                        "question": question,
                        "agent_mode": listing.get("backend_mode", "react"),
                        "latency_ms": 1.23,
                        "token_usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                        "trace": [],
                        "reasoning": "stubbed",
                        "sql": "SELECT 1",
                        "columns": ["value"],
                        "rows": [[1]],
                        "answer": f"Answer for: {question}",
                        "error": "",
                    },
                }
            ],
            "metadata": {
                "agent_mode": listing.get("backend_mode", "react"),
                "latency_ms": 1.23,
                "token_usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        }


class MarketplaceTests(unittest.TestCase):
    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.store = MarketplaceStore(self.db_path)
        self.catalog = [
            {
                "agent_id": "chinook-react-agent",
                "name": "Chinook Analyst Pro",
                "description": "A multi-agent Chinook analyst.",
                "price_display": "$49 / month",
                "version": "1.0.0",
                "backend_type": "local",
                "backend_mode": "react",
                "protocol_version": "0.3",
                "tags": ["sql", "analytics"],
                "examples": ["How many invoices exist in the database?"],
            },
            {
                "agent_id": "chinook-simple-agent",
                "name": "Chinook Quick Query",
                "description": "A simple Chinook agent.",
                "price_display": "$19 / month",
                "version": "1.0.0",
                "backend_type": "local",
                "backend_mode": "simple",
                "protocol_version": "0.3",
                "tags": ["sql"],
                "examples": ["How many customers are in the database?"],
            },
        ]
        self.fake_runtime = FakeRuntime()
        conn = sqlite3.connect(self.db_path)
        conn.close()
        app = create_marketplace_app(
            store=self.store,
            catalog=self.catalog,
            runtimes={"local": self.fake_runtime},
        )
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except PermissionError:
                pass

    def test_store_issues_and_validates_purchase_tokens(self):
        user = self.store.get_user_by_username("alice")
        assert user is not None
        purchase = self.store.create_purchase(int(user["id"]), "chinook-react-agent")

        record = self.store.validate_agent_token("chinook-react-agent", str(purchase["access_token"]))

        self.assertIsNotNone(record)
        self.assertEqual(record.agent_id, "chinook-react-agent")
        self.assertEqual(record.user_id, int(user["id"]))

    def test_catalog_browse_is_public(self):
        response = self.client.get("/catalog")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Agent Marketplace Catalog", response.text)
        self.assertIn("Chinook Analyst Pro", response.text)
        self.assertIn("Chinook Quick Query", response.text)

    def test_purchase_flow_returns_urls_and_token(self):
        self.client.get("/login/alice")

        response = self.client.get("/buy/chinook-react-agent")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Purchase Complete", response.text)
        self.assertIn("/agents/chinook-react-agent/.well-known/agent-card.json", response.text)
        self.assertIn("/agents/chinook-react-agent/a2a", response.text)
        self.assertRegex(response.text, r"Access token:</strong> <span class=\"mono\">[^<]+</span>")

    def test_agent_card_requires_valid_purchase_token(self):
        self.client.get("/login/alice")
        purchase_response = self.client.get("/buy/chinook-react-agent")
        token = self._extract_token(purchase_response.text)

        unauthorized = self.client.get("/agents/chinook-react-agent/.well-known/agent-card.json")
        self.assertEqual(unauthorized.status_code, 401)

        authorized = self.client.get(
            "/agents/chinook-react-agent/.well-known/agent-card.json",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(authorized.status_code, 200)
        body = authorized.json()
        self.assertEqual(body["authentication"]["schemes"], ["bearer"])
        self.assertEqual(body["url"], "http://testserver/agents/chinook-react-agent/a2a")

    def test_browser_card_view_allows_logged_in_owner(self):
        self.client.get("/login/alice")
        self.client.get("/buy/chinook-react-agent")

        response = self.client.get("/my-agents/chinook-react-agent/card")

        self.assertEqual(response.status_code, 200)
        self.assertIn("authenticated buyer view of the agent card", response.text)
        self.assertIn('"name": "Chinook Analyst Pro"', response.text)

    def test_browser_card_view_blocks_non_owner(self):
        self.client.get("/login/alice")
        self.client.get("/buy/chinook-react-agent")
        self.client.get("/logout")
        self.client.get("/login/bob")

        response = self.client.get("/my-agents/chinook-react-agent/card")

        self.assertEqual(response.status_code, 403)

    def test_my_agents_links_to_chat_page(self):
        self.client.get("/login/alice")
        self.client.get("/buy/chinook-react-agent")

        response = self.client.get("/my-agents")

        self.assertEqual(response.status_code, 200)
        self.assertIn("/my-agents/chinook-react-agent/chat", response.text)
        self.assertIn("Chat with agent", response.text)

    def test_chat_page_calls_purchased_agent(self):
        self.client.get("/login/alice")
        self.client.get("/buy/chinook-react-agent")

        page = self.client.get("/my-agents/chinook-react-agent/chat")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Ask Agent", page.text)

        response = self.client.post(
            "/my-agents/chinook-react-agent/chat",
            data={"question": "How many invoices exist in the database?"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("Agent answer", response.text)
        self.assertIn("Answer for: How many invoices exist in the database?", response.text)
        self.assertEqual(
            self.fake_runtime.questions,
            [("chinook-react-agent", "How many invoices exist in the database?")],
        )

    def test_a2a_proxy_returns_agent_result_payload(self):
        self.client.get("/login/alice")
        purchase_response = self.client.get("/buy/chinook-react-agent")
        token = self._extract_token(purchase_response.text)

        response = self.client.post(
            "/agents/chinook-react-agent/a2a",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "jsonrpc": "2.0",
                "id": "1",
                "method": "message/send",
                "params": {
                    "message": {
                        "role": "user",
                        "parts": [{"type": "text", "text": "How many invoices exist in the database?"}],
                    }
                },
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["result"]["artifacts"][0]["name"], "agent-result")
        self.assertEqual(payload["result"]["message"]["role"], "agent")
        self.assertEqual(
            self.fake_runtime.questions,
            [("chinook-react-agent", "How many invoices exist in the database?")],
        )

    def test_other_user_cannot_see_first_users_purchase_in_my_agents(self):
        self.client.get("/login/alice")
        self.client.get("/buy/chinook-react-agent")
        self.client.get("/logout")
        self.client.get("/login/bob")

        response = self.client.get("/my-agents")

        self.assertEqual(response.status_code, 200)
        self.assertIn("You have not purchased any agents yet.", response.text)
        self.assertNotIn("chinook-react-agent", response.text)

    def test_deactivated_token_is_rejected(self):
        user = self.store.get_user_by_username("alice")
        assert user is not None
        purchase = self.store.create_purchase(int(user["id"]), "chinook-react-agent")
        self.store.deactivate_purchase(int(purchase["purchase_id"]))

        response = self.client.get(
            "/agents/chinook-react-agent/.well-known/agent-card.json",
            headers={"Authorization": f"Bearer {purchase['access_token']}"},
        )

        self.assertEqual(response.status_code, 401)

    @staticmethod
    def _extract_token(html: str) -> str:
        match = re.search(r'Access token:</strong> <span class="mono">([^<]+)</span>', html)
        if not match:
            raise AssertionError("Access token not found in purchase page")
        return match.group(1)


if __name__ == "__main__":
    unittest.main()
