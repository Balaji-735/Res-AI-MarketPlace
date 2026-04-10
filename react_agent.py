"""
LangGraph React Agent - Reasoning and Acting Pattern
This agent follows the ReAct (Reasoning + Acting) pattern to iteratively:
1. Reason about the problem
2. Decide what action to take
3. Execute the action (use tools)
4. Observe the results
5. Repeat until reaching a final answer
"""

import os
import json
import sqlite3
import time
import datetime
from typing import TypedDict, Annotated, Any
from mistralai import Mistral
from dotenv import load_dotenv
from tabulate import tabulate
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

# Configuration
API_KEY = os.getenv("MISTRAL_API_KEY", "zKT7zDZfNxQO3Drw0k90HfQnFGUWI7mK")
MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
DB_PATH = os.path.join(os.path.dirname(__file__), "chinook.db")

if not API_KEY:
    print("Error: MISTRAL_API_KEY not set. Set it in env or .env file.")

# Define Tools
TOOLS = {
    "query_database": "Execute SQL SELECT queries on the Chinook database to retrieve data",
    "get_schema": "Get the database schema to understand available tables and columns",
    "calculate": "Perform mathematical calculations",
    "reason": "Analyze information and determine next steps"
}

# Agent State with message history
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    reasoning: str
    action: str
    action_input: str
    observation: str
    final_answer: str
    trace: list

def call_mistral_with_retry(messages, max_tokens):
    """Call Mistral API with retry logic to match agent.py"""
    import time
    import random
    
    client = Mistral(api_key=API_KEY)
    max_retries = 5
    
    for attempt in range(max_retries):
        try:
            response = client.chat.complete(
                model=MODEL,
                messages=messages,
                max_tokens=max_tokens,
            )
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            } if response.usage else {}
            return response, usage
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e):
                if attempt < max_retries - 1:
                    wait_time = (2 ** attempt) + random.uniform(0, 1)
                    print(f"Rate limit exceeded. Retrying in {wait_time:.2f} seconds...")
                    time.sleep(wait_time)
                    continue
            raise e

def get_database_schema() -> str:
    """Get the Chinook database schema"""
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

def query_database(sql: str) -> dict:
    """Execute a SQL query on the Chinook database"""
    if not os.path.exists(DB_PATH):
        return {"error": f"Database not found at {DB_PATH}"}
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        conn.close()
        
        return {
            "columns": cols,
            "rows": rows,
            "row_count": len(rows)
        }
    except Exception as e:
        return {"error": str(e)}

def format_observation(result: dict) -> str:
    """Format query result for the agent to observe"""
    if "error" in result:
        return f"Error: {result['error']}"
    
    if result["row_count"] == 0:
        return "Query returned 0 rows."
    
    cols = result["columns"]
    rows = result["rows"]
    table_str = tabulate(rows[:10], headers=cols, tablefmt="pipe")  # Show first 10 rows
    
    if result["row_count"] > 10:
        return f"{table_str}\n\n(Showing 10 of {result['row_count']} results)"
    
    return table_str

def reason_node(state: AgentState) -> AgentState:
    """
    Reasoning Node: Agent thinks about the problem and decides on an action
    Follows the Reason step in ReAct pattern
    """
    question = state.get("question", "")
    messages = state.get("messages", [])
    trace = state.get("trace", []).copy()
    
    system_prompt = f"""You are an expert database assistant for the Chinook music store database.
You MUST answer questions by querying the actual database, not from general knowledge.

Available Actions:
1. query_database - ALWAYS use this to answer questions about the Chinook database
2. get_schema - Get the database schema to understand table structure

Database Schema:
{get_database_schema()}

REQUIREMENTS:
- You MUST write SQL queries to answer questions
- Only use SELECT statements
- Base your final answer on actual database results, not assumptions
- If asked about Chinook database data, query_database is your tool

Respond in JSON format: {{"reasoning": "...", "action": "query_database" or "get_schema", "action_input": "SQL query or request"}}

Question: {question}
"""
    
    # Add reasoning prompt to messages
    reasoning_messages = [{
        "role": "user",
        "content": f"{system_prompt}\n\nAnalyze the question and decide what SQL query to execute. Return your response as JSON."
    }]
    
    response, usage = call_mistral_with_retry(reasoning_messages, max_tokens=1000)
    
    # Extract text from Mistral response
    content = response.choices[0].message.content if response.choices else ""
    reasoning_text = content if isinstance(content, str) else str(content)
    
    # Try to extract JSON from response
    try:
        # Find JSON in response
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

    trace.append({
        "step": "reason",
        "type": "agent_transfer",
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": 0,
        "msg_transfer": reasoning_text,
        "timestamp": datetime.datetime.now().isoformat()
    })
    return {
        **state,
        "reasoning": reasoning,
        "action": action,
        "action_input": action_input,
        "messages": reasoning_messages + [{
            "role": "assistant",
            "content": reasoning_text
        }],
        "trace": trace
    }

def act_node(state: AgentState) -> AgentState:
    """
    Acting Node: Execute the decided action
    Follows the Act step in ReAct pattern
    """
    action = state.get("action", "").lower()
    action_input = state.get("action_input", "")
    trace = state.get("trace", []).copy()
    
    observation = ""
    
    if action == "get_schema":
        observation = get_database_schema()
    elif action == "query_database":
        # Ensure it's a safe SELECT query
        query = action_input.strip()
        if query.lower().startswith("select"):
            result = query_database(query)
            observation = format_observation(result)
        else:
            observation = "Error: Only SELECT queries are allowed."
    elif action == "calculate":
        try:
            result = eval(action_input)
            observation = f"Result: {result}"
        except Exception as e:
            observation = f"Error in calculation: {str(e)}"
    else:
        observation = f"Unknown action: {action}"

    trace.append({
        "step": "act",
        "type": "tool_transfer",
        "tool": action,
        "input_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "msg_transfer": observation,
        "timestamp": datetime.datetime.now().isoformat()
    })
    
    return {
        **state,
        "observation": observation,
        "messages": state.get("messages", []) + [{
            "role": "user",
            "content": f"Action: {action}\nInput: {action_input}\n\nObservation:\n{observation}"
        }],
        "trace": trace
    }

def answer_node(state: AgentState) -> AgentState:
    """
    Answer Node: Synthesize all observations into a final answer
    Follows the final step of ReAct pattern
    """
    question = state.get("question", "")
    observation = state.get("observation", "")
    trace = state.get("trace", []).copy()
    
    system_prompt = """You are a helpful Chinook database assistant. 
Provide a clear, concise answer based ONLY on the database query results provided.
Do not add information not found in the results.
Format the answer in a user-friendly way."""
    
    # Include the actual observation/query results in the prompt
    final_messages = [{
        "role": "user",
        "content": f"""{system_prompt}

Question: {question}

Database Query Results:
{observation}

Based on the above database results, provide a clear and concise answer."""
    }]
    
    response, usage = call_mistral_with_retry(final_messages, max_tokens=500)

    # Extract text from Mistral response
    content = response.choices[0].message.content if response.choices else ""
    final_answer = content if isinstance(content, str) else str(content)

    trace.append({
        "step": "answer",
        "type": "agent_transfer",
        "input_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": 0,
        "msg_transfer": final_answer,
        "timestamp": datetime.datetime.now().isoformat()
    })
    return {
        **state,
        "final_answer": final_answer,
        "messages": final_messages + [{
            "role": "assistant",
            "content": final_answer
        }],
        "trace": trace
    }

# Build the Graph
graph = StateGraph(AgentState)
graph.add_node("reason", reason_node)
graph.add_node("act", act_node)
graph.add_node("answer", answer_node)

# Define edges
graph.add_edge(START, "reason")
graph.add_edge("reason", "act")
graph.add_edge("act", "answer")
graph.add_edge("answer", END)

compiled_graph = graph.compile()

def run_trace_experiment():
    """Run trace experiment and save results to JSON"""
    import time
    import json

    question = "how many invoices exist in the database?"
    print(f"Using default question: {question}")
    all_traces = []
    
    print(f"Starting trace experiment for question: '{question}' (5 runs, 5s gap)")

    for i in range(5):
        print(f"\n--- Run {i+1}/5 ---")
        try:
            # Initialize state
            initial_state: AgentState = {
                "messages": [],
                "question": question,
                "reasoning": "",
                "action": "",
                "action_input": "",
                "observation": "",
                "final_answer": "",
                "trace": []
            }

            # Run the graph
            # The 'config' parameter is not used to control tracing within the nodes,
            # as the 'trace' list is part of the AgentState.
            # Invoking twice would lead to duplicate trace entries.
            final_state = compiled_graph.invoke(initial_state)

            answer = final_state["final_answer"]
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

    # Save to JSON
    with open("react_agent_trace.json", "w") as f:
        json.dump(all_traces, f, indent=2)

    print("\nTrace saved to react_agent_trace.json")

def main():
    """Main function to run the ReAct agent"""
    print("=" * 60)
    print("LangGraph ReAct Agent - Reasoning and Acting Pattern")
    print("=" * 60)
    print("\nThis agent follows the ReAct pattern:")
    print("1. Reason - Think about the problem")
    print("2. Act - Execute tools/queries")
    print("3. Observe - See the results")
    print("4. Repeat or Provide Final Answer")
    print("\n" + "=" * 60)
    print("Chinook Database Q&A Agent ready. Ask a question (or 'quit').")
    print("=" * 60 + "\n")

    while True:
        question = input("Question> ").strip()

        if not question:
            continue

        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        print("\n🔄 Starting ReAct Agent Loop...\n")

        try:
            # Initialize state
            initial_state: AgentState = {
                "messages": [],
                "question": question,
                "reasoning": "",
                "action": "",
                "action_input": "",
                "observation": "",
                "final_answer": "",
                "trace": []
            }

            # Run the graph
            # The 'config' parameter is not used to control tracing within the nodes,
            # as the 'trace' list is part of the AgentState.
            # Invoking twice would lead to duplicate trace entries.
            final_state = compiled_graph.invoke(initial_state)

            # Display results
            print("\n" + "=" * 60)
            print("📋 REASONING")
            print("=" * 60)
            print(final_state.get("reasoning", ""))

            print("\n" + "=" * 60)
            print("⚙️ ACTION")
            print("=" * 60)
            print(f"Action: {final_state.get('action', '')}")
            print(f"Input: {final_state.get('action_input', '')}")

            print("\n" + "=" * 60)
            print("👁️ OBSERVATION")
            print("=" * 60)
            print(final_state.get("observation", ""))

            print("\n" + "=" * 60)
            print("💡 FINAL ANSWER")
            print("=" * 60)
            print(final_state.get("final_answer", ""))

        except Exception as e:
            print(f"❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()

        print("\n")

if __name__ == "__main__":
    run_trace_experiment()
