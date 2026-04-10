import os
import sqlite3
import tempfile
import unittest

from core_agent import ChinookAgent


class StubChinookAgent(ChinookAgent):
    def __init__(self, responses, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._responses = list(responses)

    def _call_model(self, messages, max_tokens):  # type: ignore[override]
        if not self._responses:
            raise AssertionError("No stub response left for model call")
        response = self._responses.pop(0)
        return response, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


class CoreAgentTests(unittest.TestCase):
    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute("CREATE TABLE Artist (ArtistId INTEGER PRIMARY KEY, Name TEXT)")
            cur.executemany(
                "INSERT INTO Artist (ArtistId, Name) VALUES (?, ?)",
                [(1, "AC/DC"), (2, "Accept"), (3, "Aerosmith")],
            )
            conn.commit()

    def tearDown(self):
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except PermissionError:
                pass

    def test_react_mode_returns_expected_top_level_keys(self):
        agent = StubChinookAgent(
            responses=[
                '{"reasoning":"Count artists","intent":"count artists","sql":"SELECT COUNT(*) AS total_artists FROM Artist","assumptions":[]}',
                '{"answer":"There are 3 artists.","answer_reasoning":"Used the verified COUNT result.","confidence_note":"high"}',
            ],
            agent_mode="react",
            db_path=self.db_path,
            api_key="test-key",
        )

        result = agent.answer_question("How many artists are there?")

        self.assertEqual(
            set(result.keys()),
            {"question", "agent_mode", "latency_ms", "token_usage", "trace", "reasoning", "sql", "columns", "rows", "answer", "error"},
        )
        self.assertEqual(result["agent_mode"], "react")
        self.assertEqual(result["sql"], "SELECT COUNT(*) AS total_artists FROM Artist")
        self.assertEqual(result["answer"], "There are 3 artists.")
        self.assertEqual(result["error"], "")
        self.assertEqual(result["columns"], ["total_artists"])
        self.assertEqual(result["rows"], [[3]])

    def test_react_mode_records_multi_agent_trace_entries(self):
        agent = StubChinookAgent(
            responses=[
                '{"reasoning":"Count artists","intent":"count artists","sql":"SELECT COUNT(*) AS total_artists FROM Artist","assumptions":[]}',
                '{"answer":"There are 3 artists.","answer_reasoning":"Used the verified COUNT result.","confidence_note":"high"}',
            ],
            agent_mode="react",
            db_path=self.db_path,
            api_key="test-key",
        )

        result = agent.answer_question("How many artists are there?")
        steps = [entry["step"] for entry in result["trace"]]

        self.assertEqual(
            steps,
            [
                "supervisor_to_planner",
                "planner_to_validator_executor",
                "validator_executor_to_supervisor",
                "supervisor_to_answer_composer",
                "answer_composer_to_supervisor",
            ],
        )
        for entry in result["trace"]:
            self.assertIn("timestamp", entry)
            self.assertEqual(entry["type"], "agent_handoff")

    def test_repair_loop_recovers_after_invalid_first_sql(self):
        agent = StubChinookAgent(
            responses=[
                '{"reasoning":"Try a shortcut","intent":"count artists","sql":"DROP TABLE Artist","assumptions":[]}',
                '{"reasoning":"Fix query","intent":"count artists","sql":"SELECT COUNT(*) AS total_artists FROM Artist","assumptions":["Need SELECT only"]}',
                '{"answer":"There are 3 artists.","answer_reasoning":"Second SQL was valid and returned one row.","confidence_note":"medium"}',
            ],
            agent_mode="react",
            db_path=self.db_path,
            api_key="test-key",
        )

        result = agent.answer_question("How many artists are there?")

        self.assertEqual(result["error"], "")
        self.assertEqual(result["sql"], "SELECT COUNT(*) AS total_artists FROM Artist")
        self.assertEqual(result["answer"], "There are 3 artists.")
        self.assertEqual(
            [entry["step"] for entry in result["trace"]],
            [
                "supervisor_to_planner",
                "planner_to_validator_executor",
                "validator_executor_to_supervisor",
                "supervisor_to_planner",
                "planner_to_validator_executor",
                "validator_executor_to_supervisor",
                "supervisor_to_answer_composer",
                "answer_composer_to_supervisor",
            ],
        )

    def test_react_mode_returns_stable_error_after_failed_repair(self):
        agent = StubChinookAgent(
            responses=[
                '{"reasoning":"Bad query","intent":"count artists","sql":"","assumptions":[]}',
                '{"reasoning":"Still bad","intent":"count artists","sql":"DELETE FROM Artist","assumptions":[]}',
            ],
            agent_mode="react",
            db_path=self.db_path,
            api_key="test-key",
        )

        result = agent.answer_question("How many artists are there?")

        self.assertIn("could not be validated or executed safely", result["answer"])
        self.assertEqual(result["columns"], [])
        self.assertEqual(result["rows"], [])
        self.assertTrue(result["error"])

    def test_simple_mode_is_unchanged(self):
        agent = StubChinookAgent(
            responses=[
                "SELECT COUNT(*) AS total_artists FROM Artist",
                "There are 3 artists.",
            ],
            agent_mode="simple",
            db_path=self.db_path,
            api_key="test-key",
        )

        result = agent.answer_question("How many artists are there?")

        self.assertEqual([entry["step"] for entry in result["trace"]], ["generate_sql", "execute_query", "summarize_answer"])
        self.assertEqual(result["answer"], "There are 3 artists.")
        self.assertEqual(result["rows"], [[3]])


if __name__ == "__main__":
    unittest.main()
