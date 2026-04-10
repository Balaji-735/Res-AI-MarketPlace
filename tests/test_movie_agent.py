import os
import sqlite3
import tempfile
import unittest

from movie_agent import (
    IntentAgent,
    MemoryStore,
    MusicAssistantAgent,
    ValidatorExecutorAgent,
    add_limit_if_missing,
    validate_select_sql,
)


class MusicAgentTests(unittest.TestCase):
    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.executescript(
                """
                CREATE TABLE Artist (ArtistId INTEGER PRIMARY KEY, Name TEXT);
                CREATE TABLE Album (AlbumId INTEGER PRIMARY KEY, Title TEXT, ArtistId INTEGER);
                CREATE TABLE Genre (GenreId INTEGER PRIMARY KEY, Name TEXT);
                CREATE TABLE Track (
                    TrackId INTEGER PRIMARY KEY,
                    Name TEXT,
                    AlbumId INTEGER,
                    GenreId INTEGER,
                    Milliseconds INTEGER NOT NULL DEFAULT 1,
                    UnitPrice NUMERIC NOT NULL DEFAULT 0.99
                );
                CREATE TABLE InvoiceLine (
                    InvoiceLineId INTEGER PRIMARY KEY,
                    InvoiceId INTEGER,
                    TrackId INTEGER,
                    UnitPrice NUMERIC,
                    Quantity INTEGER
                );
                """
            )
            cur.executemany("INSERT INTO Artist VALUES (?, ?)", [(1, "AC/DC"), (2, "Miles Davis")])
            cur.executemany("INSERT INTO Album VALUES (?, ?, ?)", [(1, "For Those About To Rock", 1), (2, "Kind Of Blue", 2)])
            cur.executemany("INSERT INTO Genre VALUES (?, ?)", [(1, "Rock"), (2, "Jazz")])
            cur.executemany(
                "INSERT INTO Track VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (1, "For Those About To Rock", 1, 1, 343719, 0.99),
                    (2, "Put The Finger On You", 1, 1, 205662, 0.99),
                    (3, "So What", 2, 2, 545000, 0.99),
                ],
            )
            cur.executemany(
                "INSERT INTO InvoiceLine VALUES (?, ?, ?, ?, ?)",
                [(1, 1, 1, 0.99, 3), (2, 2, 2, 0.99, 1), (3, 3, 3, 0.99, 2)],
            )
            conn.commit()

    def tearDown(self):
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except PermissionError:
                pass

    def test_intent_agent_rule_based_classification(self):
        agent = MusicAssistantAgent(db_path=self.db_path, api_key=None)
        intent_agent = IntentAgent(agent)

        self.assertEqual(intent_agent.classify("Suggest songs like AC/DC", _Usage(), []).intent, "recommendation")
        self.assertEqual(intent_agent.classify("List Rock tracks", _Usage(), []).intent, "sql_query")
        self.assertEqual(intent_agent.classify("Hello there", _Usage(), []).intent, "general_chat")

    def test_sql_pipeline_lists_tracks_by_artist(self):
        agent = MusicAssistantAgent(db_path=self.db_path, api_key=None)

        result = agent.answer_question("Show tracks by AC/DC")

        self.assertEqual(result["intent"], "sql_query")
        self.assertIn("For Those About To Rock", result["answer"])
        self.assertIn("AC/DC", result["answer"])
        self.assertIn("LIMIT 25", result["sql"])

    def test_recommendation_agent_uses_chinook_database(self):
        agent = MusicAssistantAgent(db_path=self.db_path, api_key=None)

        result = agent.answer_question("Suggest songs like AC/DC")

        self.assertEqual(result["intent"], "recommendation")
        self.assertIn("For Those About To Rock", result["answer"])
        self.assertIn("AC/DC", result["answer"])
        self.assertIn("InvoiceLine", result["sql"])
        self.assertEqual(result["error"], "")

    def test_mood_recommendation_maps_to_music_genres(self):
        agent = MusicAssistantAgent(db_path=self.db_path, api_key=None)

        result = agent.answer_question("Give me relaxing music")

        self.assertEqual(result["intent"], "recommendation")
        self.assertIn("So What", result["answer"])
        self.assertIn("Jazz", result["answer"])

    def test_general_chat_route(self):
        agent = MusicAssistantAgent(db_path=self.db_path, api_key=None)

        result = agent.answer_question("What can you do?")

        self.assertEqual(result["intent"], "general_chat")
        self.assertIn("artists", result["answer"])
        self.assertIn("recommend", result["answer"])

    def test_memory_resolves_follow_up_albums(self):
        memory = MemoryStore(last_artist="AC/DC")
        agent = MusicAssistantAgent(db_path=self.db_path, api_key=None, memory=memory)

        resolved = agent._resolve_context("Show albums")

        self.assertEqual(resolved, "Show albums by AC/DC")

    def test_validator_adds_limit_and_rejects_unsafe_sql(self):
        self.assertEqual(add_limit_if_missing("SELECT * FROM Track", 25), "SELECT * FROM Track LIMIT 25")
        self.assertEqual(validate_select_sql("DROP TABLE Track"), "Only SELECT queries are allowed.")

        agent = MusicAssistantAgent(db_path=self.db_path, api_key=None)
        validator = ValidatorExecutorAgent(agent, default_limit=2)
        trace = []
        result = validator.validate_and_execute("SELECT Name AS Track FROM Track", trace)

        self.assertEqual(result.validated_sql, "SELECT Name AS Track FROM Track LIMIT 2")
        self.assertEqual(result.row_count, 2)
        self.assertEqual(result.error, "")


class _Usage:
    def add(self, usage):
        return None


if __name__ == "__main__":
    unittest.main()
