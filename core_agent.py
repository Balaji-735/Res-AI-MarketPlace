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
class PlannerOutput:
    reasoning: str = ""
    intent: str = ""
    sql: str = ""
    assumptions: List[str] = field(default_factory=list)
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
class AnswerComposerOutput:
    answer: str = ""
    answer_reasoning: str = ""
    confidence_note: str = ""
    raw_response: str = ""


@dataclass
class SupervisorState:
    question: str
    schema_snapshot: str
    planner_output: Optional[PlannerOutput] = None
    validated_sql: str = ""
    execution_result: Optional[ExecutionResult] = None
    final_answer: Optional[AnswerComposerOutput] = None
    error: str = ""
    trace: List[Dict[str, Any]] = field(default_factory=list)


class ChinookAgent:
    def __init__(
        self,
        agent_mode: str = "react",
        db_path: str = DB_PATH,
        model: str = MODEL,
        api_key: Optional[str] = API_KEY,
    ) -> None:
        self.agent_mode = agent_mode
        self.db_path = db_path
        self.model = model
        self.api_key = api_key
        self._schema_cache: Optional[str] = None

    def answer_question(self, question: str) -> Dict[str, Any]:
        started_at = time.perf_counter()
        usage = UsageStats()
        trace: List[Dict[str, Any]] = []

        if self.agent_mode == "simple":
            result = self._run_simple(question, usage, trace)
        elif self.agent_mode == "react":
            result = self._run_react(question, usage, trace)
        else:
            raise ValueError(f"Unsupported agent_mode: {self.agent_mode}")

        latency_ms = round((time.perf_counter() - started_at) * 1000, 2)
        result.update(
            {
                "question": question,
                "agent_mode": self.agent_mode,
                "latency_ms": latency_ms,
                "token_usage": usage.to_dict(),
                "trace": trace,
            }
        )
        return result

    def _run_simple(
        self,
        question: str,
        usage: UsageStats,
        trace: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        prompt = self._build_simple_sql_prompt(question)
        model_out, generate_usage = self._call_model([{"role": "user", "content": prompt}], max_tokens=400)
        usage.add(generate_usage)
        sql = self._extract_sql(model_out)
        trace.append(self._legacy_trace_entry("generate_sql", "agent_transfer", sql, usage=generate_usage))

        columns, rows = self._run_query(sql)
        trace.append(
            self._legacy_trace_entry(
                "execute_query",
                "tool_transfer",
                self._format_observation(columns, rows),
                tool="query_database",
            )
        )

        answer = "No results found."
        summarize_usage: Dict[str, Any] = {}
        if columns:
            table_text = tabulate(rows, headers=columns, tablefmt="pipe") if rows else "No rows returned."
            summary_prompt = (
                f"Summarize this database result as a concise answer to the question: {question}\n\n"
                f"Result:\n{table_text}"
            )
            answer, summarize_usage = self._call_model(
                [{"role": "user", "content": summary_prompt}],
                max_tokens=300,
            )
            usage.add(summarize_usage)
        trace.append(self._legacy_trace_entry("summarize_answer", "agent_transfer", answer, usage=summarize_usage))

        return {
            "reasoning": "",
            "sql": sql,
            "columns": columns,
            "rows": rows,
            "answer": answer,
            "error": "",
        }

    def _run_react(
        self,
        question: str,
        usage: UsageStats,
        trace: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        state = SupervisorState(
            question=question,
            schema_snapshot=self._introspect_schema(),
            trace=trace,
        )

        planner_output = self._planner_agent(question, state.schema_snapshot, usage, trace)
        state.planner_output = planner_output

        execution_result = self._validator_executor_agent(planner_output.sql, trace, repair_attempted=False)
        if execution_result.error:
            repaired_planner_output = self._planner_agent(
                question,
                state.schema_snapshot,
                usage,
                trace,
                previous_sql=planner_output.sql,
                error_context=execution_result.error,
            )
            state.planner_output = repaired_planner_output
            execution_result = self._validator_executor_agent(
                repaired_planner_output.sql,
                trace,
                repair_attempted=True,
            )

        state.execution_result = execution_result
        state.validated_sql = execution_result.validated_sql
        if execution_result.error:
            state.error = execution_result.error
            final_answer = AnswerComposerOutput(
                answer=(
                    "I could not answer the question because the generated SQL "
                    f"could not be validated or executed safely: {execution_result.error}"
                ),
                answer_reasoning="The supervisor stopped after one repair attempt.",
                confidence_note="low",
                raw_response="",
            )
        else:
            final_answer = self._answer_composer_agent(
                question,
                state.execution_result,
                usage,
                trace,
            )
        state.final_answer = final_answer

        top_level_reasoning = state.planner_output.reasoning if state.planner_output else ""
        return {
            "reasoning": top_level_reasoning,
            "sql": state.validated_sql or (state.planner_output.sql if state.planner_output else ""),
            "columns": state.execution_result.columns if state.execution_result else [],
            "rows": state.execution_result.rows if state.execution_result else [],
            "answer": final_answer.answer,
            "error": state.error,
        }

    def _planner_agent(
        self,
        question: str,
        schema_snapshot: str,
        usage: UsageStats,
        trace: List[Dict[str, Any]],
        previous_sql: str = "",
        error_context: str = "",
    ) -> PlannerOutput:
        request_payload = {
            "question": question,
            "objective": "Create a query plan and a single SQLite SELECT statement.",
            "schema_snapshot": schema_snapshot,
            "previous_sql": previous_sql,
            "error_context": error_context,
        }
        trace.append(
            self._handoff_trace_entry(
                step="supervisor_to_planner",
                sender="supervisor",
                receiver="planner",
                objective="Plan the query and propose SQL.",
                payload=request_payload,
            )
        )

        planner_prompt = self._build_planner_prompt(
            question=question,
            schema_snapshot=schema_snapshot,
            previous_sql=previous_sql,
            error_context=error_context,
        )
        planner_text, planner_usage = self._call_model(
            [{"role": "user", "content": planner_prompt}],
            max_tokens=900,
        )
        usage.add(planner_usage)
        planner_output = self._parse_planner_output(planner_text)
        trace.append(
            self._handoff_trace_entry(
                step="planner_to_validator_executor",
                sender="planner",
                receiver="validator_executor",
                objective="Provide planned SQL and rationale for validation/execution.",
                payload={
                    "reasoning": planner_output.reasoning,
                    "intent": planner_output.intent,
                    "sql": planner_output.sql,
                    "assumptions": planner_output.assumptions,
                    "raw_response": planner_output.raw_response,
                },
                usage=planner_usage,
            )
        )
        return planner_output

    def _validator_executor_agent(
        self,
        candidate_sql: str,
        trace: List[Dict[str, Any]],
        repair_attempted: bool,
    ) -> ExecutionResult:
        normalized_sql = self._normalize_sql(candidate_sql)
        validation_error = self._validate_select_sql(normalized_sql)

        if validation_error:
            result = ExecutionResult(
                validated_sql="",
                execution_summary="SQL validation failed before execution.",
                error=validation_error,
            )
            trace.append(
                self._handoff_trace_entry(
                    step="validator_executor_to_supervisor",
                    sender="validator_executor",
                    receiver="supervisor",
                    objective="Return validation failure to supervisor.",
                    payload={
                        "validated_sql": "",
                        "columns": [],
                        "rows": [],
                        "row_count": 0,
                        "execution_summary": result.execution_summary,
                        "error": result.error,
                        "repair_attempted": repair_attempted,
                    },
                )
            )
            return result

        try:
            columns, rows = self._run_query(normalized_sql)
            result = ExecutionResult(
                validated_sql=normalized_sql,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                execution_summary=self._format_observation(columns, rows),
                error="",
            )
        except sqlite3.Error as exc:
            result = ExecutionResult(
                validated_sql=normalized_sql,
                execution_summary="SQL execution failed.",
                error=f"SQL execution failed: {exc}",
            )

        trace.append(
            self._handoff_trace_entry(
                step="validator_executor_to_supervisor",
                sender="validator_executor",
                receiver="supervisor",
                objective="Return validation/execution outcome.",
                payload={
                    "validated_sql": result.validated_sql,
                    "columns": result.columns,
                    "rows": result.rows,
                    "row_count": result.row_count,
                    "execution_summary": result.execution_summary,
                    "error": result.error,
                    "repair_attempted": repair_attempted,
                },
            )
        )
        return result

    def _answer_composer_agent(
        self,
        question: str,
        execution_result: ExecutionResult,
        usage: UsageStats,
        trace: List[Dict[str, Any]],
    ) -> AnswerComposerOutput:
        request_payload = {
            "question": question,
            "validated_sql": execution_result.validated_sql,
            "execution_summary": execution_result.execution_summary,
            "row_count": execution_result.row_count,
        }
        trace.append(
            self._handoff_trace_entry(
                step="supervisor_to_answer_composer",
                sender="supervisor",
                receiver="answer_composer",
                objective="Turn verified results into a user-facing answer.",
                payload=request_payload,
            )
        )

        prompt = self._build_answer_composer_prompt(question, execution_result)
        composer_text, composer_usage = self._call_model([{"role": "user", "content": prompt}], max_tokens=500)
        usage.add(composer_usage)
        composer_output = self._parse_answer_composer_output(composer_text)
        trace.append(
            self._handoff_trace_entry(
                step="answer_composer_to_supervisor",
                sender="answer_composer",
                receiver="supervisor",
                objective="Return final answer and explanation.",
                payload={
                    "answer": composer_output.answer,
                    "answer_reasoning": composer_output.answer_reasoning,
                    "confidence_note": composer_output.confidence_note,
                    "raw_response": composer_output.raw_response,
                },
                usage=composer_usage,
            )
        )
        return composer_output

    def _call_model(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
    ) -> Tuple[str, Dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("MISTRAL_API_KEY not provided")

        client = Mistral(api_key=self.api_key)
        response = client.chat.complete(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content if response.choices else ""
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        } if response.usage else {}
        return (content if isinstance(content, str) else str(content)), usage

    def _introspect_schema(self) -> str:
        if self._schema_cache:
            return self._schema_cache

        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT sql FROM sqlite_master "
                "WHERE sql IS NOT NULL AND type IN ('table','view') ORDER BY name"
            )
            rows = cur.fetchall()
        self._schema_cache = "\n".join(row[0] for row in rows)
        return self._schema_cache

    def _run_query(self, sql: str) -> Tuple[List[str], List[List[Any]]]:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute(sql)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            rows = [list(row) for row in cur.fetchall()]
        return columns, rows

    def _build_simple_sql_prompt(self, question: str) -> str:
        return (
            "You are an assistant that translates natural language questions into one SQLite SELECT statement.\n"
            "Output SQL only.\n\n"
            f"Schema:\n{self._introspect_schema()}\n\n"
            f"Question: {question}"
        )

    def _build_planner_prompt(
        self,
        question: str,
        schema_snapshot: str,
        previous_sql: str = "",
        error_context: str = "",
    ) -> str:
        repair_section = ""
        if previous_sql or error_context:
            repair_section = (
                "\nPrevious attempt details:\n"
                f"- Previous SQL: {previous_sql or 'None'}\n"
                f"- Error context: {error_context or 'None'}\n"
                "Repair the SQL if needed and explain what changed.\n"
            )
        return (
            "You are the PlannerAgent for a Chinook database QA system.\n"
            "Produce a plan for answering the question and propose exactly one safe SQLite SELECT query.\n"
            "Return JSON with keys: reasoning, intent, sql, assumptions.\n"
            "Assumptions must be a JSON array of short strings.\n"
            "Only produce SQL that is a single SELECT statement.\n\n"
            f"Schema:\n{schema_snapshot}\n"
            f"{repair_section}\n"
            f"Question: {question}"
        )

    def _build_answer_composer_prompt(self, question: str, execution_result: ExecutionResult) -> str:
        result_text = execution_result.execution_summary
        return (
            "You are the AnswerComposerAgent for a Chinook database QA system.\n"
            "Write a concise final answer based only on the verified query results.\n"
            "Return JSON with keys: answer, answer_reasoning, confidence_note.\n\n"
            f"Question: {question}\n"
            f"Validated SQL: {execution_result.validated_sql}\n"
            f"Verified Results:\n{result_text}"
        )

    @staticmethod
    def _extract_sql(text: str) -> str:
        match = re.search(r"```(?:sql)?\n([\s\S]+?)```", text, re.IGNORECASE)
        sql = match.group(1).strip() if match else text.strip()
        return sql.split(";", 1)[0].strip()

    @classmethod
    def _parse_planner_output(cls, planner_text: str) -> PlannerOutput:
        parsed = cls._extract_json_object(planner_text)
        assumptions_raw = parsed.get("assumptions", [])
        if isinstance(assumptions_raw, list):
            assumptions = [str(item) for item in assumptions_raw]
        elif assumptions_raw:
            assumptions = [str(assumptions_raw)]
        else:
            assumptions = []
        return PlannerOutput(
            reasoning=str(parsed.get("reasoning", planner_text)),
            intent=str(parsed.get("intent", "")),
            sql=cls._normalize_sql(str(parsed.get("sql", ""))),
            assumptions=assumptions,
            raw_response=planner_text,
        )

    @classmethod
    def _parse_answer_composer_output(cls, composer_text: str) -> AnswerComposerOutput:
        parsed = cls._extract_json_object(composer_text)
        return AnswerComposerOutput(
            answer=str(parsed.get("answer", composer_text)).strip(),
            answer_reasoning=str(parsed.get("answer_reasoning", "")),
            confidence_note=str(parsed.get("confidence_note", "")),
            raw_response=composer_text,
        )

    @staticmethod
    def _extract_json_object(text: str) -> Dict[str, Any]:
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
        return {}

    @staticmethod
    def _normalize_sql(sql: str) -> str:
        normalized = sql.strip()
        if normalized.endswith(";"):
            normalized = normalized[:-1].strip()
        return normalized

    @classmethod
    def _validate_select_sql(cls, sql: str) -> str:
        if not sql:
            return "Generated SQL was empty."
        if ";" in sql:
            return "Generated SQL must contain exactly one statement."
        if not sql.lower().startswith("select"):
            return "Generated SQL must start with SELECT."
        return ""

    @staticmethod
    def _format_observation(columns: List[str], rows: List[List[Any]]) -> str:
        if not columns:
            return "Query returned no columns."
        if not rows:
            return "Query returned 0 rows."
        return tabulate(rows[:10], headers=columns, tablefmt="pipe")

    @staticmethod
    def _legacy_trace_entry(
        step: str,
        transfer_type: str,
        message: str,
        usage: Optional[Dict[str, Any]] = None,
        tool: str = "",
    ) -> Dict[str, Any]:
        return {
            "step": step,
            "type": transfer_type,
            "tool": tool,
            "input_tokens": int((usage or {}).get("prompt_tokens", 0) or 0),
            "output_tokens": int((usage or {}).get("completion_tokens", 0) or 0),
            "reasoning_tokens": 0,
            "msg_transfer": message,
            "timestamp": datetime.datetime.now().isoformat(),
        }

    @staticmethod
    def _summarize_payload(payload: Dict[str, Any]) -> str:
        if "sql" in payload and payload.get("sql"):
            return f"SQL candidate prepared: {str(payload['sql'])[:120]}"
        if "validated_sql" in payload and payload.get("validated_sql"):
            return f"Validated SQL executed: {str(payload['validated_sql'])[:120]}"
        if "answer" in payload and payload.get("answer"):
            return f"Final answer prepared: {str(payload['answer'])[:120]}"
        if "error" in payload and payload.get("error"):
            return f"Error propagated: {payload['error']}"
        return "Structured handoff payload recorded."

    @classmethod
    def _handoff_trace_entry(
        cls,
        step: str,
        sender: str,
        receiver: str,
        objective: str,
        payload: Dict[str, Any],
        usage: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "step": step,
            "type": "agent_handoff",
            "sender": sender,
            "receiver": receiver,
            "objective": objective,
            "payload_summary": cls._summarize_payload(payload),
            "payload": payload,
            "tool": "",
            "input_tokens": int((usage or {}).get("prompt_tokens", 0) or 0),
            "output_tokens": int((usage or {}).get("completion_tokens", 0) or 0),
            "reasoning_tokens": 0,
            "msg_transfer": json.dumps(payload, default=str),
            "timestamp": datetime.datetime.now().isoformat(),
        }


def run_expected_sql(sql: str, db_path: str = DB_PATH) -> Tuple[List[str], List[List[Any]]]:
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(sql)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        rows = [list(row) for row in cur.fetchall()]
    return columns, rows
