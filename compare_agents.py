"""
Comparison Script: ReAct Agent vs Simple Agent
Compares latency and answer quality for both agents
"""

import os
import json
import sqlite3
import time
from typing import Tuple
from mistralai import Mistral
from dotenv import load_dotenv
from tabulate import tabulate
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Any
from langgraph.graph.message import add_messages

load_dotenv()

API_KEY = os.getenv("MISTRAL_API_KEY", "zKT7zDZfNxQO3Drw0k90HfQnFGUWI7mK")
MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
DB_PATH = os.path.join(os.path.dirname(__file__), "chinook.db")

# Sample questions for Chinook database
QUESTIONS = [
    "How many customers are in the database?",
    "What is the total revenue from all invoices?",
    "List the top 5 artists by number of tracks",
    "How many albums are in the database?",
    "What is the most expensive track?",
    "How many employees work in the company?",
    "Which genre has the most tracks?",
    "What is the average invoice amount?",
    "List the top 3 countries by total sales",
    "How many playlists are there?",
    "Which artist has the most albums?",
    "What is the total number of tracks in the database?",
    "Which customer spent the most money?",
    "How many unique genres are there?",
    "What is the average price per track?",
    "List the top 5 best-selling tracks",
    "How many invoices were created in 2009?",
    "Which media type is most common?",
    "How many customers are from the USA?",
    "What is the total number of playlists and their average size?",
]

class SimpleAgentState(TypedDict):
    question: str
    sql: str
    results: tuple
    answer: str

def get_schema() -> str:
    """Get database schema"""
    if not os.path.exists(DB_PATH):
        return f"Error: Database not found at {DB_PATH}"
    
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT name, type, sql FROM sqlite_master WHERE sql IS NOT NULL AND type IN ('table','view') ORDER BY name;")
    rows = cur.fetchall()
    conn.close()
    
    schema_parts = []
    for name, typ, sql in rows:
        schema_parts.append(sql)
    
    return "\n".join(schema_parts)

def run_query(sql: str) -> Tuple[list, list]:
    """Execute SQL query"""
    if not os.path.exists(DB_PATH):
        return [], []
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        conn.close()
        return cols, rows
    except Exception as e:
        return [], []

def call_mistral(prompt: str, max_tokens: int = 512) -> str:
    """Call Mistral API"""
    if not API_KEY:
        raise RuntimeError("MISTRAL_API_KEY not provided")

    import time
    import random

    client = Mistral(api_key=API_KEY)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.complete(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content if response.choices else ""
            return content if isinstance(content, str) else str(content)
        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "rate_limit" in error_str:
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(wait_time)
                    continue
                else:
                    raise RuntimeError("API quota exceeded")
            else:
                raise
    return ""

def evaluate_accuracy(question: str, answer: str) -> float:
    """Evaluate accuracy by checking against database ground truth"""
    if "Error" in answer or "No answer" in answer:
        return 0.0

    # Generate correct SQL for the question
    schema = get_schema()
    sql_prompt = f"""You are an SQL expert for the Chinook database.
Generate a single SQL SELECT query to answer this question.
Output ONLY the SQL query, nothing else.

Schema:
{schema}

Question: {question}"""

    try:
        correct_sql = call_mistral(sql_prompt, max_tokens=300).strip().replace("```sql", "").replace("```", "").strip()
        cols, rows = run_query(correct_sql)
        
        if not cols or not rows:
            return 0.0
        
        # Format correct result
        table_str = tabulate(rows[:10], headers=cols, tablefmt="pipe")
        
        # Use LLM to compare agent's answer with correct database result
        compare_prompt = f"""Compare the agent's answer with the correct database result. Respond with only "YES" if they match, "NO" if they don't.

Question: {question}

Correct Database Result:
{table_str}

Agent's Answer: {answer}

Does the agent's answer correctly match the database result?"""

        response = call_mistral(compare_prompt, max_tokens=10)
        return 1.0 if response.strip().upper() == "YES" else 0.0
    except:
        return 0.0

# ==================== SIMPLE AGENT ====================

def simple_agent_generate_sql(state: SimpleAgentState) -> SimpleAgentState:
    question = state["question"]
    schema = get_schema()
    prompt = f"""You are an SQL expert for the Chinook database.
Generate a single SQL SELECT query to answer this question.
Output ONLY the SQL query, nothing else.

Schema:
{schema}

Question: {question}"""
    
    model_out = call_mistral(prompt, max_tokens=300)
    sql = model_out.strip().replace("```sql", "").replace("```", "").strip()
    return {**state, "sql": sql}

def simple_agent_execute_query(state: SimpleAgentState) -> SimpleAgentState:
    sql = state["sql"]
    cols, rows = run_query(sql)
    return {**state, "results": (cols, rows)}

def simple_agent_summarize(state: SimpleAgentState) -> SimpleAgentState:
    question = state["question"]
    cols, rows = state["results"]
    
    if cols and rows:
        table_str = tabulate(rows[:5], headers=cols, tablefmt="pipe")
        answer_prompt = f"""Summarize this query result as a concise answer to: {question}

Results:
{table_str}

Answer:"""
        answer = call_mistral(answer_prompt, max_tokens=200)
    else:
        answer = "No results found."
    
    return {**state, "answer": answer}

# Build simple graph
simple_graph = StateGraph(SimpleAgentState)
simple_graph.add_node("generate_sql", simple_agent_generate_sql)
simple_graph.add_node("execute_query", simple_agent_execute_query)
simple_graph.add_node("summarize", simple_agent_summarize)
simple_graph.add_edge(START, "generate_sql")
simple_graph.add_edge("generate_sql", "execute_query")
simple_graph.add_edge("execute_query", "summarize")
simple_graph.add_edge("summarize", END)
simple_compiled_graph = simple_graph.compile()

# ==================== REACT AGENT ====================

class ReactAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    reasoning: str
    action: str
    action_input: str
    observation: str
    final_answer: str

def react_reason_node(state: ReactAgentState) -> ReactAgentState:
    question = state.get("question", "")
    
    schema = get_schema()
    system_prompt = f"""You are an expert database assistant for the Chinook database.
You MUST answer questions by querying the actual database.

Schema:
{schema}

REQUIREMENTS:
- Write SQL SELECT queries to answer questions
- Return JSON: {{"reasoning": "...", "action": "query_database", "action_input": "SQL query"}}

Question: {question}"""
    
    reasoning_messages = [{
        "role": "user",
        "content": f"{system_prompt}\n\nAnalyze and return JSON with your SQL query."
    }]
    
    client = Mistral(api_key=API_KEY)
    response = client.chat.complete(
        model=MODEL,
        messages=reasoning_messages,  # type: ignore
        max_tokens=500,
    )
    
    content = response.choices[0].message.content if response.choices else ""
    reasoning_text = content if isinstance(content, str) else str(content)
    
    try:
        json_start = reasoning_text.find('{')
        json_end = reasoning_text.rfind('}') + 1
        if json_start != -1 and json_end > json_start:
            json_str = reasoning_text[json_start:json_end]
            parsed = json.loads(json_str)
            reasoning = str(parsed.get("reasoning", reasoning_text))
            action = str(parsed.get("action", "query_database"))
            action_input = str(parsed.get("action_input", ""))
        else:
            reasoning = reasoning_text
            action = "query_database"
            action_input = ""
    except:
        reasoning = reasoning_text
        action = "query_database"
        action_input = ""
    
    return {
        **state,
        "reasoning": reasoning,
        "action": action,
        "action_input": action_input,
        "messages": reasoning_messages
    }

def react_act_node(state: ReactAgentState) -> ReactAgentState:
    action = state.get("action", "").lower()
    action_input = state.get("action_input", "")
    
    observation = ""
    
    if action == "query_database":
        query = action_input.strip()
        if query.lower().startswith("select"):
            try:
                cols, rows = run_query(query)
                if rows:
                    observation = tabulate(rows[:10], headers=cols, tablefmt="pipe")
                else:
                    observation = "No results found."
            except Exception as e:
                observation = f"Error: {str(e)}"
        else:
            observation = "Error: Only SELECT queries allowed."
    else:
        observation = f"Unknown action: {action}"
    
    return {
        **state,
        "observation": observation,
        "messages": state.get("messages", [])
    }

def react_answer_node(state: ReactAgentState) -> ReactAgentState:
    question = state.get("question", "")
    observation = state.get("observation", "")
    
    system_prompt = """You are a Chinook database assistant. 
Provide a clear, concise answer based ONLY on the database results."""
    
    final_messages = [{
        "role": "user",
        "content": f"""{system_prompt}

Question: {question}

Database Results:
{observation}

Answer:"""
    }]
    
    client = Mistral(api_key=API_KEY)
    response = client.chat.complete(
        model=MODEL,
        messages=final_messages,  # type: ignore
        max_tokens=300,
    )
    
    content = response.choices[0].message.content if response.choices else ""
    final_answer = content if isinstance(content, str) else str(content)
    
    return {
        **state,
        "final_answer": final_answer,
        "messages": final_messages
    }

# Build React graph
react_graph = StateGraph(ReactAgentState)
react_graph.add_node("reason", react_reason_node)
react_graph.add_node("act", react_act_node)
react_graph.add_node("answer", react_answer_node)
react_graph.add_edge(START, "reason")
react_graph.add_edge("reason", "act")
react_graph.add_edge("act", "answer")
react_graph.add_edge("answer", END)
react_compiled_graph = react_graph.compile()

# ==================== COMPARISON ====================

def compare_agents():
    """Compare both agents on the same questions"""
    
    print("\n" + "="*100)
    print("AGENT COMPARISON: Simple Agent vs ReAct Agent")
    print("="*100 + "\n")
    
    results = []
    
    for idx, question in enumerate(QUESTIONS, 1):
        print(f"\n[Question {idx}/20] {question}")
        print("-" * 100)
        
        # Simple Agent
        print("  ⚙️  Simple Agent (Direct SQL Generation)...")
        simple_start = time.time()
        try:
            initial_state_simple: SimpleAgentState = {
                "question": question,
                "sql": "",
                "results": (),
                "answer": ""
            }
            simple_result = simple_compiled_graph.invoke(initial_state_simple)
            simple_latency = time.time() - simple_start
            simple_answer = simple_result.get("answer", "No answer").strip()[:100]
            simple_sql = simple_result.get("sql", "").strip()[:60]
        except Exception as e:
            simple_latency = time.time() - simple_start
            simple_answer = f"Error: {str(e)[:50]}"
            simple_sql = "Error"
        
        # ReAct Agent
        print("  🧠 ReAct Agent (Reasoning + Acting)...")
        react_start = time.time()
        try:
            initial_state_react: ReactAgentState = {
                "messages": [],
                "question": question,
                "reasoning": "",
                "action": "",
                "action_input": "",
                "observation": "",
                "final_answer": ""
            }
            react_result = react_compiled_graph.invoke(initial_state_react)
            react_latency = time.time() - react_start
            react_answer = react_result.get("final_answer", "No answer").strip()[:100]
            react_action_input = react_result.get("action_input", "").strip()[:60]
        except Exception as e:
            react_latency = time.time() - react_start
            react_answer = f"Error: {str(e)[:50]}"
            react_action_input = "Error"
        
        # Evaluate accuracy
        print("  🔍 Evaluating accuracy...")
        simple_accuracy = evaluate_accuracy(question, simple_answer)
        react_accuracy = evaluate_accuracy(question, react_answer)

        # Calculate latency difference
        latency_diff = react_latency - simple_latency
        faster = "Simple" if latency_diff > 0 else "ReAct"

        print(f"\n  Simple Agent: {simple_latency:.2f}s | Accuracy: {simple_accuracy:.1f}")
        print(f"    SQL: {simple_sql}...")
        print(f"    Answer: {simple_answer}...")

        print(f"\n  ReAct Agent: {react_latency:.2f}s | Accuracy: {react_accuracy:.1f}")
        print(f"    Query: {react_action_input}...")
        print(f"    Answer: {react_answer}...")

        print(f"\n  ⏱️  Latency Difference: {abs(latency_diff):.2f}s ({faster} is faster)")

        results.append({
            "Question #": idx,
            "Simple Time (s)": f"{simple_latency:.2f}",
            "Simple Accuracy": f"{simple_accuracy:.1f}",
            "ReAct Time (s)": f"{react_latency:.2f}",
            "ReAct Accuracy": f"{react_accuracy:.1f}",
            "Difference (s)": f"{abs(latency_diff):.2f}",
            "Faster": faster
        })
    
    # Summary table
    print("\n\n" + "="*100)
    print("SUMMARY TABLE")
    print("="*100 + "\n")
    
    print(tabulate(results, headers="keys", tablefmt="grid"))
    
    # Statistics
    simple_times = [float(r["Simple Time (s)"]) for r in results]
    react_times = [float(r["ReAct Time (s)"]) for r in results]
    simple_accuracies = [float(r["Simple Accuracy"]) for r in results]
    react_accuracies = [float(r["ReAct Accuracy"]) for r in results]

    avg_simple = sum(simple_times) / len(simple_times)
    avg_react = sum(react_times) / len(react_times)
    acc_simple = sum(simple_accuracies) / len(simple_accuracies) * 100
    acc_react = sum(react_accuracies) / len(react_accuracies) * 100

    print(f"\n\n{'='*100}")
    print("PERFORMANCE METRICS")
    print(f"{'='*100}\n")

    stats = [
        ["Metric", "Simple Agent", "ReAct Agent"],
        ["Average Latency", f"{avg_simple:.2f}s", f"{avg_react:.2f}s"],
        ["Min Latency", f"{min(simple_times):.2f}s", f"{min(react_times):.2f}s"],
        ["Max Latency", f"{max(simple_times):.2f}s", f"{max(react_times):.2f}s"],
        ["Total Time (20 questions)", f"{sum(simple_times):.2f}s", f"{sum(react_times):.2f}s"],
        ["Accuracy", f"{acc_simple:.1f}%", f"{acc_react:.1f}%"],
    ]

    print(tabulate(stats, headers=stats[0], tablefmt="grid"))

    faster_agent = "Simple Agent" if avg_simple < avg_react else "ReAct Agent"
    faster_by = abs(avg_simple - avg_react)

    print(f"\n✅ {faster_agent} is faster by {faster_by:.2f}s on average")
    print(f"   Percentage difference: {(faster_by/max(avg_simple, avg_react)*100):.1f}%")

    more_accurate_agent = "Simple Agent" if acc_simple > acc_react else "ReAct Agent"
    accuracy_diff = abs(acc_simple - acc_react)

    print(f"\n🎯 {more_accurate_agent} is more accurate by {accuracy_diff:.1f}%")
    print(f"   Accuracy difference: {accuracy_diff:.1f}%\n")

if __name__ == "__main__":
    compare_agents()
