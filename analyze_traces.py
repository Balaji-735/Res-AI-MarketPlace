import os
import json
import sqlite3
import time
import datetime
import random
import csv
from typing import Tuple, List, Dict, Any

from mistralai import Mistral
from dotenv import load_dotenv
from tabulate import tabulate

# =========================================================
# ENV SETUP
# =========================================================

load_dotenv()

API_KEY = os.getenv("MISTRAL_API_KEY", "zKT7zDZfNxQO3Drw0k90HfQnFGUWI7mK")
MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
DB_PATH = os.path.join(os.path.dirname(__file__), "chinook.db")

if not API_KEY:
    print("Error: MISTRAL_API_KEY not set.")
    exit(1)

if not os.path.exists(DB_PATH):
    print(f"Error: chinook.db not found at {DB_PATH}")
    exit(1)

# =========================================================
# GLOBAL CSV STORAGE
# =========================================================

csv_headers = [
    "Run ID",
    "Agent",
    "Latency (s)",
    "Accuracy (0-1)",
    "Total Input Tokens",
    "Total Output Tokens",
    "Total Reasoning Tokens",
    "Final Step Name",
    "Final Step Type",
    "Final Msg Transfer",
    "Question",
    "Trace"
]

csv_data = []

# =========================================================
# DB HELPERS
# =========================================================

def get_schema() -> str:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT sql FROM sqlite_master
        WHERE sql IS NOT NULL AND type IN ('table','view')
        ORDER BY name;
    """)
    schema = "\n".join(row[0] for row in cur.fetchall())
    conn.close()
    return schema


def run_query(sql: str) -> Tuple[list, list]:
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        conn.close()
        return cols, rows
    except Exception:
        return [], []


def call_mistral(prompt: str, max_tokens: int = 512) -> str:
    client = Mistral(api_key=API_KEY)
    for attempt in range(3):
        try:
            response = client.chat.complete(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if "429" in str(e):
                time.sleep((2 ** attempt) + random.uniform(0, 1))
            else:
                raise
    return ""

# =========================================================
# ACCURACY EVALUATION
# =========================================================

def evaluate_accuracy(question: str, agent_answer: str) -> float:
    if not agent_answer.strip():
        return 0.0

    schema = get_schema()
    sql_prompt = f"""
Generate ONE SQL SELECT query for Chinook DB.
Return ONLY SQL.

Schema:
{schema}

Question: {question}
"""
    try:
        sql = call_mistral(sql_prompt, 300).replace("```", "").strip()
        cols, rows = run_query(sql)

        if not rows:
            return 1.0 if "no" in agent_answer.lower() else 0.0

        table = tabulate(rows, headers=cols, tablefmt="pipe")
        verdict = call_mistral(
            f"Correct:\n{table}\n\nAgent:\n{agent_answer}\n\nYES or NO?",
            10
        ).upper()
        return 1.0 if verdict == "YES" else 0.0
    except Exception:
        return 0.0

# =========================================================
# TRACE ANALYSIS
# =========================================================

def analyze_trace_file(path: str, agent_name: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []

    with open(path, "r", encoding="utf-8") as f:
        traces = json.load(f)

    results = []

    for run in traces:
        steps = run.get("trace_steps", [])
        if not steps:
            continue

        start = datetime.datetime.fromisoformat(steps[0]["timestamp"])
        end = datetime.datetime.fromisoformat(steps[-1]["timestamp"])

        results.append({
            "run_id": run["run_id"],
            "question": run["question"],
            "latency": (end - start).total_seconds(),
            "accuracy": evaluate_accuracy(run["question"], run["answer"]),
            "agent_name": agent_name,
            "total_input_tokens": sum(s.get("input_tokens", 0) for s in steps),
            "total_output_tokens": sum(s.get("output_tokens", 0) for s in steps),
            "total_reasoning_tokens": sum(s.get("reasoning_tokens", 0) for s in steps),
            "final_step_name": steps[-1].get("step", ""),
            "final_step_type": steps[-1].get("type", ""),
            "final_msg_transfer": steps[-1].get("msg_transfer", ""),
            "trace": steps
        })

    return results

# =========================================================
# MAIN
# =========================================================

def main():
    print("Starting trace analysis...")

    base = os.path.dirname(__file__)

    all_results = (
        analyze_trace_file(os.path.join(base, "agent_trace.json"), "Simple Agent") +
        analyze_trace_file(os.path.join(base, "react_agent_trace.json"), "ReAct Agent")
    )

    for r in all_results:
        csv_data.append({
            "Run ID": r["run_id"],
            "Agent": r["agent_name"],
            "Latency (s)": f"{r['latency']:.2f}",
            "Accuracy (0-1)": f"{r['accuracy']:.2f}",
            "Total Input Tokens": r["total_input_tokens"],
            "Total Output Tokens": r["total_output_tokens"],
            "Total Reasoning Tokens": r["total_reasoning_tokens"],
            "Final Step Name": r["final_step_name"],
            "Final Step Type": r["final_step_type"],
            "Final Msg Transfer": r["final_msg_transfer"],
            "Question": r["question"],
            "Trace": json.dumps(r["trace"], ensure_ascii=False)
        })

    # ✅ ALWAYS WRITE TIMESTAMPED FILE
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(
        base, f"agent_comparison_detailed_{timestamp}.csv"
    )

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        writer.writerows(csv_data)

    print(f"\nCSV written to: {out_path}")

# =========================================================

if __name__ == "__main__":
    main()
