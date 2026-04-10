import datetime
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from mistralai import Mistral
from tabulate import tabulate

load_dotenv()

API_KEY = os.getenv("MISTRAL_API_KEY")
MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
DB_PATH = os.path.join(os.path.dirname(__file__), "Chinook.db")
VALID_INTENTS = {"sql_query", "recommendation", "general_chat"}

MOOD_TO_GENRES = {
    "relaxing": ["Jazz", "Classical", "Bossa Nova", "Easy Listening"],
    "chill": ["Jazz", "Bossa Nova", "Easy Listening"],
    "energetic": ["Rock", "Metal", "Alternative & Punk"],
    "workout": ["Rock", "Metal", "Electronica/Dance"],
    "party": ["Electronica/Dance", "Pop", "Latin"],
    "focus": ["Classical", "Jazz"],
}


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, usage: Optional[Dict[str, Any]]) -> None:
        if not usage:
            return
        self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        self.total_tokens += int(usage.get("total_tokens", 0) or 0)

    def to_dict(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class MemoryStore:
    last_artist: str = ""
    last_track: str = ""
    last_intent: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "last_artist": self.last_artist,
            "last_track": self.last_track,
            "last_intent": self.last_intent,
        }


@dataclass
class IntentResult:
    intent: str
    reasoning: str
    raw_response: str = ""


@dataclass
class PlannerOutput:
    reasoning: str = ""
    sql: str = ""
    raw_response: str = ""


@dataclass
class ExecutionResult:
    validated_sql: str = ""
    columns: List[str] = field(default_factory=list)
    rows: List[List[Any]] = field(default_factory=list)
    row_count: int = 0
    execution_summary: str = ""
    error: str = ""


@dataclass
class RecommendationIntent:
    artist: str = ""
    genre: str = ""
    mood: str = ""
    raw_response: str = ""


@dataclass
class MusicAgentResult:
    question: str
    intent: str
    answer: str
    reasoning: str = ""
    sql: str = ""
    columns: List[str] = field(default_factory=list)
    rows: List[List[Any]] = field(default_factory=list)
    error: str = ""
    latency_ms: float = 0.0
    token_usage: Dict[str, int] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    memory: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "intent": self.intent,
            "answer": self.answer,
            "reasoning": self.reasoning,
            "sql": self.sql,
            "columns": self.columns,
            "rows": self.rows,
            "error": self.error,
            "latency_ms": self.latency_ms,
            "token_usage": self.token_usage,
            "trace": self.trace,
            "memory": self.memory,
        }


class MusicAssistantAgent:
    """Supervisor/orchestrator for a Chinook music-store assistant."""

    def __init__(
        self,
        db_path: str = DB_PATH,
        model: str = MODEL,
        api_key: Optional[str] = API_KEY,
        memory: Optional[MemoryStore] = None,
    ) -> None:
        self.db_path = db_path
        self.model = model
        self.api_key = api_key
        self.memory = memory or MemoryStore()
        self._schema_cache: Optional[str] = None
        self.intent_agent = IntentAgent(self)
        self.planner_agent = PlannerAgent(self)
        self.validator_executor_agent = ValidatorExecutorAgent(self)
        self.answer_composer_agent = AnswerComposerAgent(self)
        self.recommendation_agent = RecommendationAgent(self)
        self.conversation_agent = ConversationAgent(self)

    def answer_question(self, question: str) -> Dict[str, Any]:
        started_at = time.perf_counter()
        usage = UsageStats()
        trace: List[Dict[str, Any]] = []
        resolved_question = self._resolve_context(question)

        intent_result = self.intent_agent.classify(resolved_question, usage, trace)
        self.memory.last_intent = intent_result.intent

        if intent_result.intent == "sql_query":
            result = self._run_sql_pipeline(resolved_question, usage, trace)
        elif intent_result.intent == "recommendation":
            result = self.recommendation_agent.recommend(resolved_question, usage, trace)
        else:
            result = self.conversation_agent.respond(resolved_question, usage, trace)

        self._update_music_memory(resolved_question, result.get("answer", ""), result.get("rows", []), result.get("columns", []))
        return MusicAgentResult(
            question=question,
            intent=intent_result.intent,
            answer=result.get("answer", ""),
            reasoning=result.get("reasoning", intent_result.reasoning),
            sql=result.get("sql", ""),
            columns=result.get("columns", []),
            rows=result.get("rows", []),
            error=result.get("error", ""),
            latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
            token_usage=usage.to_dict(),
            trace=trace,
            memory=self.memory.to_dict(),
        ).to_dict()

    def _run_sql_pipeline(self, question: str, usage: UsageStats, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        schema = self._introspect_schema()
        planner_output = self.planner_agent.plan(question, schema, usage, trace)
        execution_result = self.validator_executor_agent.validate_and_execute(planner_output.sql, trace)

        if execution_result.error:
            planner_output = self.planner_agent.plan(
                question,
                schema,
                usage,
                trace,
                previous_sql=planner_output.sql,
                error_context=execution_result.error,
            )
            execution_result = self.validator_executor_agent.validate_and_execute(planner_output.sql, trace)

        if execution_result.error:
            return {
                "answer": f"I could not safely run the SQL for this music question: {execution_result.error}",
                "reasoning": planner_output.reasoning,
                "sql": execution_result.validated_sql or planner_output.sql,
                "columns": [],
                "rows": [],
                "error": execution_result.error,
            }

        composed = self.answer_composer_agent.compose(question, execution_result, usage, trace)
        return {
            "answer": composed["answer"],
            "reasoning": planner_output.reasoning,
            "sql": execution_result.validated_sql,
            "columns": execution_result.columns,
            "rows": execution_result.rows,
            "error": "",
        }

    def call_model(self, messages: List[Dict[str, str]], max_tokens: int) -> Tuple[str, Dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("MISTRAL_API_KEY not provided")
        client = Mistral(api_key=self.api_key)
        response = client.chat.complete(model=self.model, messages=messages, max_tokens=max_tokens)
        content = response.choices[0].message.content if response.choices else ""
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        } if response.usage else {}
        return (content if isinstance(content, str) else str(content)), usage

    def run_query(self, sql: str, max_steps: int = 100000) -> Tuple[List[str], List[List[Any]]]:
        conn = sqlite3.connect(self.db_path)
        try:
            def abort_long_query() -> int:
                return 1

            conn.set_progress_handler(abort_long_query, max_steps)
            cur = conn.cursor()
            cur.execute(sql)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            return columns, [list(row) for row in cur.fetchall()]
        finally:
            conn.close()

    def _introspect_schema(self) -> str:
        if self._schema_cache:
            return self._schema_cache
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.cursor()
            cur.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND type IN ('table','view') ORDER BY name")
            rows = cur.fetchall()
        finally:
            conn.close()
        self._schema_cache = "\n".join(row[0] for row in rows)
        return self._schema_cache

    def _resolve_context(self, question: str) -> str:
        resolved = question
        if self.memory.last_artist and re.search(r"\b(that artist|this artist|same artist|them|their)\b", resolved, re.IGNORECASE):
            resolved = re.sub(r"\b(that artist|this artist|same artist|them|their)\b", self.memory.last_artist, resolved, flags=re.IGNORECASE)
        if self.memory.last_track and re.search(r"\b(it|that track|this track|that song|this song)\b", resolved, re.IGNORECASE):
            resolved = re.sub(r"\b(it|that track|this track|that song|this song)\b", self.memory.last_track, resolved, flags=re.IGNORECASE)
        if self.memory.last_artist and re.search(r"\b(show|list)\s+albums\b", resolved, re.IGNORECASE):
            resolved = f"{resolved} by {self.memory.last_artist}"
        return resolved

    def _update_music_memory(self, question: str, answer: str, rows: List[List[Any]], columns: List[str]) -> None:
        combined = f"{question}\n{answer}"
        artist = extract_artist_from_text(self.db_path, combined)
        track = extract_track_from_text(self.db_path, combined)
        if artist:
            self.memory.last_artist = artist
        if track:
            self.memory.last_track = track
        lowered_columns = [column.lower() for column in columns or []]
        if rows and "artist" in lowered_columns:
            self.memory.last_artist = str(rows[0][lowered_columns.index("artist")])
        if rows and "track" in lowered_columns:
            self.memory.last_track = str(rows[0][lowered_columns.index("track")])


class IntentAgent:
    def __init__(self, orchestrator: MusicAssistantAgent) -> None:
        self.orchestrator = orchestrator

    def classify(self, question: str, usage: UsageStats, trace: List[Dict[str, Any]]) -> IntentResult:
        trace.append(trace_entry("supervisor_to_intent", "supervisor", "intent_agent", {"question": question}))
        if self.orchestrator.api_key:
            prompt = (
                "Classify the user message for a Chinook music-store assistant. "
                'Return JSON only: {"intent": "sql_query|recommendation|general_chat", "reasoning": "..."}.\n'
                "Use recommendation for suggested songs, artists, genres, moods, playlists, or similar music. "
                "Use sql_query for factual lookups about tracks, artists, albums, genres, playlists, customers, invoices, or sales.\n"
                f"Message: {question}"
            )
            try:
                text, model_usage = self.orchestrator.call_model([{"role": "user", "content": prompt}], max_tokens=140)
                usage.add(model_usage)
                parsed = extract_json(text)
                intent = str(parsed.get("intent", "")).strip()
                if intent in VALID_INTENTS:
                    result = IntentResult(intent=intent, reasoning=str(parsed.get("reasoning", "")), raw_response=text)
                    trace.append(trace_entry("intent_to_supervisor", "intent_agent", "supervisor", result.__dict__, model_usage))
                    return result
            except Exception:
                pass
        result = self._rule_based_classify(question)
        trace.append(trace_entry("intent_to_supervisor", "intent_agent", "supervisor", result.__dict__))
        return result

    @staticmethod
    def _rule_based_classify(question: str) -> IntentResult:
        lowered = question.lower()
        recommendation_terms = ["recommend", "suggest", "similar", "like", "songs like", "music like", "give me", "playlist for"]
        lookup_terms = [
            "how many", "count", "list", "show", "tracks by", "songs by", "albums by", "top-selling",
            "top selling", "artist", "album", "track", "song", "genre", "playlist", "invoice", "customer",
            "sales", "sold", "revenue", "popular",
        ]
        if any(term in lowered for term in recommendation_terms):
            return IntentResult("recommendation", "Matched music recommendation keywords.")
        if any(term in lowered for term in lookup_terms):
            return IntentResult("sql_query", "Matched Chinook database lookup keywords.")
        return IntentResult("general_chat", "No database or recommendation keyword was found.")


class PlannerAgent:
    def __init__(self, orchestrator: MusicAssistantAgent) -> None:
        self.orchestrator = orchestrator

    def plan(
        self,
        question: str,
        schema: str,
        usage: UsageStats,
        trace: List[Dict[str, Any]],
        previous_sql: str = "",
        error_context: str = "",
    ) -> PlannerOutput:
        trace.append(trace_entry("supervisor_to_planner", "supervisor", "planner", {"question": question, "previous_sql": previous_sql, "error_context": error_context}))
        if self.orchestrator.api_key:
            prompt = (
                "You are PlannerAgent for a Chinook music-store chatbot. Generate one safe SQLite SELECT statement. "
                'Return JSON only: {"reasoning": "...", "sql": "SELECT ..."}.\n'
                "Use Artist, Album, Track, Genre, Playlist, PlaylistTrack, Customer, Invoice, and InvoiceLine. "
                "Never generate mutating SQL or multiple statements.\n\n"
                f"Schema:\n{schema}\n\nPrevious SQL: {previous_sql or 'None'}\nError: {error_context or 'None'}\nQuestion: {question}"
            )
            text, model_usage = self.orchestrator.call_model([{"role": "user", "content": prompt}], max_tokens=750)
            usage.add(model_usage)
            parsed = extract_json(text)
            output = PlannerOutput(str(parsed.get("reasoning", text)), normalize_sql(str(parsed.get("sql", ""))), text)
        else:
            output = self._fallback_plan(question, self.orchestrator.db_path)
        trace.append(trace_entry("planner_to_validator_executor", "planner", "validator_executor", output.__dict__))
        return output

    @staticmethod
    def _fallback_plan(question: str, db_path: str = DB_PATH) -> PlannerOutput:
        lowered = question.lower()
        artist = extract_artist_from_text(db_path, question)
        genre = extract_genre_from_text(db_path, question)
        track = extract_track_from_text(db_path, question)

        if ("top-selling" in lowered or "top selling" in lowered or "best selling" in lowered) and "artist" in lowered:
            return PlannerOutput(
                "Fallback top-selling artist lookup using InvoiceLine quantities.",
                """
                SELECT Artist.Name AS Artist, SUM(InvoiceLine.Quantity) AS TracksSold
                FROM InvoiceLine
                JOIN Track ON Track.TrackId = InvoiceLine.TrackId
                JOIN Album ON Album.AlbumId = Track.AlbumId
                JOIN Artist ON Artist.ArtistId = Album.ArtistId
                GROUP BY Artist.ArtistId, Artist.Name
                ORDER BY TracksSold DESC
                """,
            )
        if ("album" in lowered or "albums" in lowered) and artist:
            return PlannerOutput(
                "Fallback album lookup for the requested artist.",
                f"SELECT Album.Title AS Album, Artist.Name AS Artist FROM Album JOIN Artist ON Artist.ArtistId = Album.ArtistId WHERE Artist.Name LIKE '%{escape_sql_like(artist)}%' ORDER BY Album.Title",
            )
        if ("track" in lowered or "song" in lowered or "songs" in lowered or "list" in lowered or "show" in lowered) and artist:
            return PlannerOutput(
                "Fallback track lookup for the requested artist.",
                f"""
                SELECT Track.Name AS Track, Artist.Name AS Artist, Album.Title AS Album, Genre.Name AS Genre
                FROM Track
                JOIN Album ON Album.AlbumId = Track.AlbumId
                JOIN Artist ON Artist.ArtistId = Album.ArtistId
                LEFT JOIN Genre ON Genre.GenreId = Track.GenreId
                WHERE Artist.Name LIKE '%{escape_sql_like(artist)}%'
                ORDER BY Track.Name
                """,
            )
        if ("track" in lowered or "song" in lowered or "songs" in lowered or "list" in lowered or "show" in lowered) and genre:
            return PlannerOutput(
                "Fallback track lookup for the requested genre.",
                f"""
                SELECT Track.Name AS Track, Artist.Name AS Artist, Album.Title AS Album, Genre.Name AS Genre
                FROM Track
                JOIN Album ON Album.AlbumId = Track.AlbumId
                JOIN Artist ON Artist.ArtistId = Album.ArtistId
                LEFT JOIN Genre ON Genre.GenreId = Track.GenreId
                WHERE Genre.Name LIKE '%{escape_sql_like(genre)}%'
                ORDER BY Track.Name
                """,
            )
        if ("genre" in lowered or "genres" in lowered) and track:
            return PlannerOutput(
                "Fallback genre lookup for the requested track.",
                f"SELECT Track.Name AS Track, Genre.Name AS Genre, Artist.Name AS Artist FROM Track JOIN Album ON Album.AlbumId = Track.AlbumId JOIN Artist ON Artist.ArtistId = Album.ArtistId LEFT JOIN Genre ON Genre.GenreId = Track.GenreId WHERE Track.Name LIKE '%{escape_sql_like(track)}%' ORDER BY Track.Name",
            )
        if "how many" in lowered and ("track" in lowered or "song" in lowered):
            return PlannerOutput("Fallback count of tracks in the Chinook catalog.", "SELECT COUNT(*) AS TrackCount FROM Track")
        if "artist" in lowered and ("list" in lowered or "show" in lowered):
            return PlannerOutput("Fallback artist listing.", "SELECT Name AS Artist FROM Artist ORDER BY Name")
        if "album" in lowered and ("list" in lowered or "show" in lowered):
            return PlannerOutput(
                "Fallback album listing with artists.",
                "SELECT Album.Title AS Album, Artist.Name AS Artist FROM Album JOIN Artist ON Artist.ArtistId = Album.ArtistId ORDER BY Artist.Name, Album.Title",
            )
        return PlannerOutput("Fallback SQL could not infer a safe Chinook query from the request.", "", "")


class ValidatorExecutorAgent:
    def __init__(self, orchestrator: MusicAssistantAgent, default_limit: int = 25) -> None:
        self.orchestrator = orchestrator
        self.default_limit = default_limit

    def validate_and_execute(self, candidate_sql: str, trace: List[Dict[str, Any]]) -> ExecutionResult:
        sql = add_limit_if_missing(normalize_sql(candidate_sql), self.default_limit)
        validation_error = validate_select_sql(sql)
        if validation_error:
            result = ExecutionResult(validated_sql=sql, execution_summary="SQL validation failed.", error=validation_error)
            trace.append(trace_entry("validator_executor_to_supervisor", "validator_executor", "supervisor", result.__dict__))
            return result
        try:
            columns, rows = self.orchestrator.run_query(sql)
            result = ExecutionResult(sql, columns, rows, len(rows), format_observation(columns, rows), "")
        except sqlite3.Error as exc:
            result = ExecutionResult(validated_sql=sql, execution_summary="SQL execution failed.", error=str(exc))
        trace.append(trace_entry("validator_executor_to_supervisor", "validator_executor", "supervisor", result.__dict__))
        return result


class AnswerComposerAgent:
    def __init__(self, orchestrator: MusicAssistantAgent) -> None:
        self.orchestrator = orchestrator

    def compose(self, question: str, execution_result: ExecutionResult, usage: UsageStats, trace: List[Dict[str, Any]]) -> Dict[str, str]:
        trace.append(trace_entry("supervisor_to_answer_composer", "supervisor", "answer_composer", {"question": question, "result": execution_result.execution_summary}))
        if self.orchestrator.api_key:
            prompt = (
                "Convert verified Chinook SQL results into a concise natural-language music-store answer.\n"
                f"Question: {question}\nResults:\n{execution_result.execution_summary}"
            )
            text, model_usage = self.orchestrator.call_model([{"role": "user", "content": prompt}], max_tokens=350)
            usage.add(model_usage)
            answer = text.strip()
        else:
            answer = f"Here are the verified music catalog results:\n{execution_result.execution_summary}"
        output = {"answer": answer}
        trace.append(trace_entry("answer_composer_to_supervisor", "answer_composer", "supervisor", output))
        return output


class RecommendationAgent:
    def __init__(self, orchestrator: MusicAssistantAgent) -> None:
        self.orchestrator = orchestrator

    def recommend(self, question: str, usage: UsageStats, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        trace.append(trace_entry("supervisor_to_recommendation", "supervisor", "recommendation_agent", {"question": question, "memory": self.orchestrator.memory.to_dict()}))
        rec_intent = self._extract_recommendation_intent(question, usage, trace)
        retrieval = self._retrieve_candidates(rec_intent, trace)
        result = self._format_recommendations(question, rec_intent, retrieval, usage, trace)
        trace.append(trace_entry("recommendation_to_supervisor", "recommendation_agent", "supervisor", result))
        return result

    def _extract_recommendation_intent(self, question: str, usage: UsageStats, trace: List[Dict[str, Any]]) -> RecommendationIntent:
        trace.append(trace_entry("recommendation_to_intent_parser", "recommendation_agent", "recommendation_intent_parser", {"question": question}))
        if self.orchestrator.api_key:
            prompt = (
                'Extract Chinook music recommendation preferences. Return JSON only: {"artist": "...", "genre": "...", "mood": "..."}.\n'
                "Use genre values like Rock, Jazz, Metal, Latin, Pop, Classical, Blues, or Bossa Nova.\n"
                f"User request: {question}"
            )
            try:
                text, model_usage = self.orchestrator.call_model([{"role": "user", "content": prompt}], max_tokens=180)
                usage.add(model_usage)
                parsed = extract_json(text)
                intent = RecommendationIntent(
                    artist=str(parsed.get("artist", "")).strip(),
                    genre=str(parsed.get("genre", "")).strip(),
                    mood=str(parsed.get("mood", "")).strip().lower(),
                    raw_response=text,
                )
                intent = self._repair_intent(question, intent)
                trace.append(trace_entry("intent_parser_to_recommendation", "recommendation_intent_parser", "recommendation_agent", intent.__dict__, model_usage))
                return intent
            except Exception:
                pass
        intent = self._repair_intent(question, RecommendationIntent())
        trace.append(trace_entry("intent_parser_to_recommendation", "recommendation_intent_parser", "recommendation_agent", intent.__dict__))
        return intent

    def _repair_intent(self, question: str, intent: RecommendationIntent) -> RecommendationIntent:
        if not intent.artist:
            intent.artist = extract_artist_from_text(self.orchestrator.db_path, question)
        if not intent.genre:
            intent.genre = extract_genre_from_text(self.orchestrator.db_path, question)
        if not intent.mood:
            lowered = question.lower()
            intent.mood = next((mood for mood in MOOD_TO_GENRES if mood in lowered), "")
        if not intent.artist and self.orchestrator.memory.last_artist and re.search(r"\b(similar|like|same artist|more)\b", question, re.IGNORECASE):
            intent.artist = self.orchestrator.memory.last_artist
        return intent

    def _retrieve_candidates(self, intent: RecommendationIntent, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        trace.append(trace_entry("recommendation_to_retriever", "recommendation_agent", "candidate_retriever", intent.__dict__))
        sql, params = build_recommendation_sql(intent)
        try:
            conn = sqlite3.connect(self.orchestrator.db_path)
            try:
                cur = conn.cursor()
                cur.execute(sql, params)
                columns = [desc[0] for desc in cur.description] if cur.description else []
                rows = [list(row) for row in cur.fetchall()]
            finally:
                conn.close()
            result = {"sql": sql, "columns": columns, "rows": rows, "candidates": rows_to_dicts(columns, rows), "error": "", "reasoning": "Retrieved tracks from Chinook using artist, genre, mood, or sales popularity signals."}
        except sqlite3.Error as exc:
            result = {"sql": sql, "columns": [], "rows": [], "candidates": [], "error": str(exc), "reasoning": "Candidate retrieval failed."}
        trace.append(trace_entry("retriever_to_recommendation", "candidate_retriever", "recommendation_agent", result))
        return result

    def _format_recommendations(self, question: str, intent: RecommendationIntent, retrieval: Dict[str, Any], usage: UsageStats, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        candidates = retrieval.get("candidates", [])
        trace.append(trace_entry("recommendation_to_formatter", "recommendation_agent", "recommendation_formatter", {"intent": intent.__dict__, "candidates": candidates}))
        if not candidates:
            result = {
                "answer": "I could not find matching music recommendations in the Chinook catalog.",
                "reasoning": retrieval.get("reasoning", "No candidates matched the request."),
                "sql": retrieval.get("sql", ""),
                "columns": retrieval.get("columns", []),
                "rows": retrieval.get("rows", []),
                "error": retrieval.get("error", ""),
            }
            trace.append(trace_entry("formatter_to_recommendation", "recommendation_formatter", "recommendation_agent", result))
            return result
        if self.orchestrator.api_key:
            prompt = (
                "Write a concise music recommendation response using only these Chinook candidates.\n"
                f"User request: {question}\nIntent: {json.dumps(intent.__dict__)}\nCandidates: {json.dumps(candidates)}"
            )
            try:
                text, model_usage = self.orchestrator.call_model([{"role": "user", "content": prompt}], max_tokens=380)
                usage.add(model_usage)
                result = {"answer": text.strip(), "reasoning": "LLM formatted retrieved Chinook tracks.", "sql": retrieval.get("sql", ""), "columns": retrieval.get("columns", []), "rows": retrieval.get("rows", []), "error": retrieval.get("error", "")}
                trace.append(trace_entry("formatter_to_recommendation", "recommendation_formatter", "recommendation_agent", result, model_usage))
                return result
            except Exception:
                pass
        answer = "Here are some music recommendations from the Chinook catalog:\n" + "\n".join(
            f"- {item.get('Track')} by {item.get('Artist')} ({item.get('Genre')}, album: {item.get('Album')})"
            for item in candidates[:5]
        )
        result = {"answer": answer, "reasoning": "Formatted database-retrieved recommendations locally.", "sql": retrieval.get("sql", ""), "columns": retrieval.get("columns", []), "rows": retrieval.get("rows", []), "error": retrieval.get("error", "")}
        trace.append(trace_entry("formatter_to_recommendation", "recommendation_formatter", "recommendation_agent", result))
        return result


class ConversationAgent:
    def __init__(self, orchestrator: MusicAssistantAgent) -> None:
        self.orchestrator = orchestrator

    def respond(self, question: str, usage: UsageStats, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        trace.append(trace_entry("supervisor_to_conversation", "supervisor", "conversation_agent", {"question": question}))
        if self.orchestrator.api_key:
            prompt = (
                "You are a friendly Chinook music assistant. Answer briefly. "
                "Mention that you can answer artist, album, track, genre, playlist, customer, invoice, sales, and recommendation questions.\n"
                f"User: {question}"
            )
            text, model_usage = self.orchestrator.call_model([{"role": "user", "content": prompt}], max_tokens=250)
            usage.add(model_usage)
            answer = text.strip()
        else:
            answer = (
                "Hi! I can answer Chinook music-store questions about artists, albums, tracks, genres, playlists, "
                "customers, invoices, and sales. I can also recommend tracks by artist, genre, mood, or popularity."
            )
        output = {"answer": answer, "reasoning": "ConversationAgent handled non-database chat."}
        trace.append(trace_entry("conversation_to_supervisor", "conversation_agent", "supervisor", output))
        return output


def build_recommendation_sql(intent: RecommendationIntent) -> Tuple[str, List[Any]]:
    filters: List[str] = []
    params: List[Any] = []
    preferred_genres = [intent.genre] if intent.genre else MOOD_TO_GENRES.get(intent.mood, [])
    if intent.artist:
        filters.append("Artist.Name LIKE ?")
        params.append(f"%{intent.artist}%")
    if preferred_genres:
        placeholders = ", ".join("?" for _ in preferred_genres)
        filters.append(f"Genre.Name IN ({placeholders})")
        params.extend(preferred_genres)
    where_clause = f"WHERE {' OR '.join(filters)}" if filters else ""
    sql = f"""
        SELECT Track.Name AS Track, Artist.Name AS Artist, Album.Title AS Album,
               Genre.Name AS Genre, COALESCE(SUM(InvoiceLine.Quantity), 0) AS Purchases
        FROM Track
        JOIN Album ON Album.AlbumId = Track.AlbumId
        JOIN Artist ON Artist.ArtistId = Album.ArtistId
        LEFT JOIN Genre ON Genre.GenreId = Track.GenreId
        LEFT JOIN InvoiceLine ON InvoiceLine.TrackId = Track.TrackId
        {where_clause}
        GROUP BY Track.TrackId, Track.Name, Artist.Name, Album.Title, Genre.Name
        ORDER BY Purchases DESC, Track.Name
        LIMIT 10
    """
    return normalize_sql(sql), params


def normalize_sql(sql: str) -> str:
    normalized = re.sub(r"\s+", " ", sql.strip())
    if normalized.endswith(";"):
        normalized = normalized[:-1].strip()
    return normalized


def validate_select_sql(sql: str) -> str:
    lowered = sql.lower().strip()
    if not lowered:
        return "Generated SQL was empty."
    if ";" in lowered:
        return "Only one SQL statement is allowed."
    if not lowered.startswith("select"):
        return "Only SELECT queries are allowed."
    blocked_terms = [" insert ", " update ", " delete ", " drop ", " alter ", " create ", " attach ", " pragma ", " vacuum "]
    if any(term in f" {lowered} " for term in blocked_terms):
        return "SQL contains a blocked operation."
    return ""


def add_limit_if_missing(sql: str, default_limit: int) -> str:
    if not sql or re.search(r"\blimit\b", sql, re.IGNORECASE):
        return sql
    return f"{sql} LIMIT {default_limit}"


def extract_json(text: str) -> Dict[str, Any]:
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
    except json.JSONDecodeError:
        return {}
    return {}


def format_observation(columns: List[str], rows: List[List[Any]]) -> str:
    if not columns:
        return "Query returned no columns."
    if not rows:
        return "Query returned 0 rows."
    return tabulate(rows[:10], headers=columns, tablefmt="pipe")


def rows_to_dicts(columns: List[str], rows: List[List[Any]]) -> List[Dict[str, Any]]:
    return [{str(column): row[index] for index, column in enumerate(columns)} for row in rows]


def fetch_names(db_path: str, sql: str) -> List[str]:
    if not os.path.exists(db_path):
        return []
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(sql)
        return [str(row[0]) for row in cur.fetchall() if row and row[0]]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def extract_artist_from_text(db_path: str, text: str) -> str:
    return extract_known_name(fetch_names(db_path, "SELECT Name FROM Artist ORDER BY LENGTH(Name) DESC"), text, [r"\bby\s+(.+)$", r"\blike\s+(.+)$", r"\bfrom\s+(.+)$"])


def extract_track_from_text(db_path: str, text: str) -> str:
    return extract_known_name(fetch_names(db_path, "SELECT Name FROM Track ORDER BY LENGTH(Name) DESC"), text, [])


def extract_genre_from_text(db_path: str, text: str) -> str:
    return extract_known_name(fetch_names(db_path, "SELECT Name FROM Genre ORDER BY LENGTH(Name) DESC"), text, [])


def extract_known_name(names: List[str], text: str, patterns: List[str]) -> str:
    lowered = text.lower()
    for name in names:
        if name.lower() in lowered:
            return name
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        candidate = re.sub(r"[?.!,]+$", "", match.group(1).strip())
        for name in names:
            if candidate.lower() in name.lower() or name.lower() in candidate.lower():
                return name
    return ""


def escape_sql_like(value: str) -> str:
    return value.replace("'", "''")


def trace_entry(step: str, sender: str, receiver: str, payload: Dict[str, Any], usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {
        "step": step,
        "type": "agent_handoff",
        "sender": sender,
        "receiver": receiver,
        "payload": payload,
        "input_tokens": int((usage or {}).get("prompt_tokens", 0) or 0),
        "output_tokens": int((usage or {}).get("completion_tokens", 0) or 0),
        "timestamp": datetime.datetime.now().isoformat(),
    }


def run_music_assistant(question: str, memory: Optional[MemoryStore] = None) -> Dict[str, Any]:
    return MusicAssistantAgent(memory=memory).answer_question(question)


# Compatibility aliases while existing marketplace imports migrate.
MovieAssistantAgent = MusicAssistantAgent
MovieAgentResult = MusicAgentResult
run_movie_assistant = run_music_assistant


if __name__ == "__main__":
    agent = MusicAssistantAgent()
    print("Chinook Music Assistant ready. Type 'quit' to exit.")
    while True:
        user_question = input("\nYou: ").strip()
        if user_question.lower() in {"quit", "exit"}:
            break
        print("Agent:", agent.answer_question(user_question)["answer"])
