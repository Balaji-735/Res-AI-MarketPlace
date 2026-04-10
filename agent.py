import os
import re
import json
import sqlite3
import time
import datetime
from mistralai import Mistral
from dotenv import load_dotenv
from tabulate import tabulate
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

load_dotenv()

API_KEY = os.getenv("MISTRAL_API_KEY", "zKT7zDZfNxQO3Drw0k90HfQnFGUWI7mK")
MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
DB_PATH = os.path.join(os.path.dirname(__file__), "chinook.db")

if not API_KEY:
    print("Error: MISTRAL_API_KEY not set. Set it in env or .env file.")

# Agent Definitions
MEMORY = []  # List to store conversation history

TOOLS = {
    "query_database": "Execute SQL queries on the Chinook database",
    "generate_sql": "Translate natural language questions to SQL",
    "summarize_results": "Provide natural language summaries of query results"
}

CONTEXT = {
    "database": "Chinook SQLite database containing music store data",
    "current_task": "Answer questions about the database using SQL queries"
}

KNOWLEDGE = {
    "schema": "The database includes tables like Customer, Invoice, Track, Album, Artist, etc.",
    "capabilities": "Can perform SELECT queries and provide summarized answers"
}

PERSONA = "You are a helpful database assistant specializing in the Chinook music store database. You translate questions into SQL, execute queries safely, and provide clear, concise answers."

class AgentState(TypedDict):
    question: str
    sql: str
    results: tuple
    answer: str
    trace: list

def generate_sql_node(state: AgentState) -> AgentState:
    question = state["question"]
    trace = state.get("trace", []).copy()
    prompt = build_prompt(global_schema, question)
    
    model_out, usage = call_mistral(prompt)
    sql = extract_sql(model_out)
    
    trace.append({
        "step": "generate_sql",
        "type": "agent_transfer",
        "input_tokens": usage.get("prompt_tokens", 0) if usage else 0,
        "output_tokens": usage.get("completion_tokens", 0) if usage else 0,
        "reasoning_tokens": 0,
        "msg_transfer": sql,
        "timestamp": datetime.datetime.now().isoformat()
    })
    return {**state, "sql": sql, "trace": trace}

def execute_query_node(state: AgentState) -> AgentState:
    sql = state["sql"]
    trace = state.get("trace", []).copy()
    cols, rows = run_query(global_conn, sql)
    
    trace.append({
        "step": "execute_query",
        "type": "tool_transfer",
        "tool": "sqlite",
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "msg_transfer": f"Result: {len(rows)} rows",
        "timestamp": datetime.datetime.now().isoformat()
    })
    return {**state, "results": (cols, rows), "trace": trace}

def summarize_answer_node(state: AgentState) -> AgentState:
    question = state["question"]
    cols, rows = state["results"]
    trace = state.get("trace", []).copy()
    usage = {}
    if cols and rows:
        table_str = tabulate(rows, headers=cols, tablefmt="pipe")
        answer_prompt = f"Summarize the following query result in natural language as a concise answer to the question '{question}':\n\n{table_str}"
        answer, usage = call_mistral(answer_prompt)
    else:
        answer = "No results to summarize."
    
    trace.append({
        "step": "summarize_answer",
        "type": "agent_transfer",
        "input_tokens": usage.get("prompt_tokens", 0) if usage else 0,
        "output_tokens": usage.get("completion_tokens", 0) if usage else 0,
        "reasoning_tokens": 0,
        "msg_transfer": answer,
        "timestamp": datetime.datetime.now().isoformat()
    })
    return {**state, "answer": answer, "trace": trace}

graph = StateGraph(AgentState)
graph.add_node("generate_sql", generate_sql_node)
graph.add_node("execute_query", execute_query_node)
graph.add_node("summarize_answer", summarize_answer_node)
graph.add_edge(START, "generate_sql")
graph.add_edge("generate_sql", "execute_query")
graph.add_edge("execute_query", "summarize_answer")
graph.add_edge("summarize_answer", END)
compiled_graph = graph.compile()

def print_langgraph(question: str, sql: str, result_count: int, answer: str):
    # Escape quotes for mermaid
    q_escaped = question.replace('"', "'")
    sql_escaped = sql.replace('"', "'")[:50] + ("..." if len(sql) > 50 else "")
    
    mermaid_graph = f"""
```mermaid
graph TD
    Start(["<b>User Question</b><br/>{q_escaped}"]) --> GenSQL["<b>Generate SQL</b>"]
    GenSQL --> GenSQLOut["SQL: {sql_escaped}"]
    GenSQLOut --> ExecQuery["<b>Execute Query</b>"]
    ExecQuery --> ExecOut["Results: {result_count} rows"]
    ExecOut --> Summarize["<b>Summarize Answer</b>"]
    Summarize --> SumOut["Answer Generated"]
    SumOut --> End(["<b>Final Answer</b><br/>{answer[:60]}{'...' if len(answer) > 60 else ''}"]) 
    
    style Start fill:#90EE90,stroke:#2d5016,color:#000
    style GenSQL fill:#87CEEB,stroke:#003d82,color:#000
    style GenSQLOut fill:#e6f2ff,stroke:#0066cc,color:#000
    style ExecQuery fill:#FFD700,stroke:#997700,color:#000
    style ExecOut fill:#ffed99,stroke:#ccaa00,color:#000
    style Summarize fill:#FF69B4,stroke:#c2003d,color:#fff
    style SumOut fill:#ff99d6,stroke:#ff66aa,color:#000
    style End fill:#90EE90,stroke:#2d5016,color:#000
```
"""
    print("\n--- LangGraph Flow ---")
    print(mermaid_graph)

def call_mistral(prompt: str, max_tokens: int = 512):
    """Use the Mistral API to generate content.

    Expects `MISTRAL_API_KEY` in the environment. The function returns the
    textual content produced by the model.
    """
    if not API_KEY:
        raise RuntimeError("MISTRAL_API_KEY not provided")

    import time
    import random

    # Initialize Mistral client with explicit API key
    client = Mistral(api_key=API_KEY)

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.chat.complete(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
            # Extract text from Mistral response
            if response.choices and response.choices[0].message.content:
                content = response.choices[0].message.content
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                } if response.usage else {}
                return (content if isinstance(content, str) else str(content)), usage
            return "", {}
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "rate_limit" in error_str:
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) + random.uniform(0, 1)  # Exponential backoff with jitter
                    print(f"Rate limit exceeded. Retrying in {wait_time:.2f} seconds...")
                    time.sleep(wait_time)
                    continue
                else:
                    raise RuntimeError("API quota exceeded. Please check your Mistral API usage and billing details.")
            else:
                raise
    return "", {}

def introspect_schema(conn: sqlite3.Connection) -> str:
    cur = conn.cursor()
    cur.execute("SELECT name, type, sql FROM sqlite_master WHERE sql IS NOT NULL AND type IN ('table','view') ORDER BY name;")
    rows = cur.fetchall()
    parts = []
    for name, typ, sql in rows:
        parts.append(sql)
    return "\n".join(parts)

def build_prompt(schema_text: str, question: str) -> str:
    return (
        "You are an assistant that translates natural language questions into single SQLite SQL SELECT statements.\n"
        "Do NOT produce any explanations. Only output the SQL query and nothing else.\n"
        "Use the following SQLite schema to craft the query:\n"
        f"{schema_text}\n"
        "Question: " + question + "\n"
        "Only produce one SQL SELECT statement (use PRAGMA only if strictly needed)."
    )

def extract_sql(text: str) -> str:
    # Try to extract code block
    m = re.search(r"```(?:sql)?\n([\s\S]+?)```", text, re.IGNORECASE)
    if m:
        sql = m.group(1).strip()
    else:
        sql = text.strip()
    # Trim to first statement
    sql = sql.split(";", 1)[0].strip()
    return sql

def is_safe_select(sql: str) -> bool:
    if not sql:
        return False
    sql_clean = sql.strip().lower()
    # Allow SELECT and PRAGMA only
    return sql_clean.startswith("select") or sql_clean.startswith("pragma")

def run_query(conn: sqlite3.Connection, sql: str):
    cur = conn.cursor()
    cur.execute(sql)
    cols = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchall()
    return cols, rows

def pretty_print(cols, rows):
    if not cols:
        print("Query returned no columns.")
        return
    print(tabulate(rows, headers=cols, tablefmt="grid"))

def run_trace_experiment():
    """Run trace experiment and save results to JSON"""
    import time
    import json

    global global_schema, global_conn
    if not os.path.exists(DB_PATH):
        print(f"Error: could not find chinook.db at {DB_PATH}. Place it in the project root.")
        return

    global_conn = sqlite3.connect(DB_PATH)
    global_schema = introspect_schema(global_conn)

    question = "how many invoices exist in the database?"
    print(f"Using default question: {question}")
    all_traces = []
    
    print(f"Starting trace experiment for question: '{question}' (5 runs, 5s gap)")

    for i in range(5):
        print(f"\n--- Run {i+1}/5 ---")
        try:
            # Use LangGraph to process the question
            initial_state: AgentState = {"question": question, "sql": "", "results": (), "answer": "", "trace": []}
            final_state = compiled_graph.invoke(initial_state)

            answer = final_state["answer"]
            trace = final_state["trace"]
            
            print(f"Answer: {answer}")
            
            all_traces.append({
                "run_id": i + 1,
                "question": question,
                "answer": answer,
                "trace_steps": trace
            })

        except Exception as e:
            print(f"Error in run {i+1}: {e}")

        if i < 4:
            time.sleep(5)

    global_conn.close()

    # Save to JSON
    with open("agent_trace.json", "w") as f:
        json.dump(all_traces, f, indent=2)

    print("\nTrace saved to agent_trace.json")

def main():
    global global_schema, global_conn
    if not os.path.exists(DB_PATH):
        print(f"Error: could not find chinook.db at {DB_PATH}. Place it in the project root.")
        return
    global_conn = sqlite3.connect(DB_PATH)
    global_schema = introspect_schema(global_conn)

    print("Chinook Q&A Agent ready. Ask a question about the database (or 'quit').")
    while True:
        q = input("Question> ").strip()
        if not q:
            continue
        if q.lower() in ("quit", "exit"):
            break

        prompt = build_prompt(global_schema, q)
        try:
            model_out, _ = call_mistral(prompt)
        except Exception as e:
            print("Error calling Mistral API:", e)
            continue

        try:
            # Use LangGraph to process the question
            initial_state: AgentState = {"question": q, "sql": "", "results": (), "answer": "", "trace": []}
            final_state = compiled_graph.invoke(initial_state)

            sql = final_state["sql"]
            cols, rows = final_state["results"]
            answer = final_state["answer"]

            print("--- Generated SQL ---")
            print(sql)

            pretty_print(cols, rows)

            print("\n--- Natural Language Answer ---")
            print(answer)

            # Print the LangGraph flow with query data
            result_count = len(rows) if rows else 0
            print_langgraph(q, sql, result_count, answer)

        except Exception as e:
            print("Error processing query:", e)

    global_conn.close()

if __name__ == '__main__':
    run_trace_experiment()
