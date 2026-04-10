"""
LangGraph ReAct Agent using Prebuilt create_react_agent
This is a simplified, cleaner implementation using LangGraph's built-in ReAct agent factory.
Much simpler than manually defining nodes!
"""

import os
import sqlite3
from typing import Annotated
from dotenv import load_dotenv
from tabulate import tabulate
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent  # type: ignore

load_dotenv()

# Configuration
API_KEY = os.getenv("MISTRAL_API_KEY", "zKT7zDZfNxQO3Drw0k90HfQnFGUWI7mK")
MODEL = os.getenv("MISTRAL_MODEL", "mistral-large-latest")
DB_PATH = os.path.join(os.path.dirname(__file__), "chinook.db")

if not API_KEY:
    print("Error: MISTRAL_API_KEY not set. Set it in env or .env file.")

# ==================== TOOLS ====================

@tool
def get_database_schema() -> str:
    """Get the Chinook database schema with all table definitions"""
    if not os.path.exists(DB_PATH):
        return f"Error: Database not found at {DB_PATH}"
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT name, type, sql FROM sqlite_master WHERE sql IS NOT NULL AND type IN ('table','view') ORDER BY name;")
        rows = cur.fetchall()
        conn.close()
        
        schema_parts = []
        for name, typ, sql in rows:
            schema_parts.append(sql)
        
        return "\n".join(schema_parts)
    except Exception as e:
        return f"Error retrieving schema: {str(e)}"

@tool
def query_database(sql: str) -> str:
    """
    Execute a SELECT query on the Chinook database.
    Only SELECT queries are allowed for safety.
    Returns results as a formatted table.
    """
    if not os.path.exists(DB_PATH):
        return f"Error: Database not found at {DB_PATH}"
    
    # Validate that it's a SELECT query
    query = sql.strip()
    if not query.upper().startswith("SELECT"):
        return "Error: Only SELECT queries are allowed. Please use SELECT statement."
    
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(query)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        conn.close()
        
        if not cols:
            return "No results returned from query."
        
        if not rows:
            return "Query executed successfully but returned 0 rows."
        
        # Format results as table
        table_str = tabulate(rows[:50], headers=cols, tablefmt="pipe")  # Show first 50 rows
        
        if len(rows) > 50:
            table_str += f"\n\n(Showing 50 of {len(rows)} results)"
        
        return table_str
    
    except Exception as e:
        return f"Error executing query: {str(e)}\n\nQuery: {sql}"

@tool
def execute_calculation(expression: str) -> str:
    """
    Perform mathematical calculations.
    Example: "2 + 2" returns "4"
    """
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error in calculation: {str(e)}"

# ==================== CREATE AGENT ====================

def create_chinook_agent():
    """
    Create a ReAct agent using LangChain's create_react_agent.
    
    This automatically:
    - Creates the ReAct loop (Reason → Act → Observe)
    - Manages tool selection
    - Handles state and message history
    - Implements error handling
    """
    
    # Use model ID string - langchain will automatically initialize the correct model
    # Using mistral-large-latest with MISTRAL_API_KEY from environment
    model = "mistral-large-latest"
    
    # Define tools
    tools = [
        get_database_schema,
        query_database,
        execute_calculation
    ]
    
    # Create the agent graph
    # create_react_agent automatically:
    # 1. Sets up the ReAct loop
    # 2. Configures tool use
    # 3. Manages message history
    # 4. Handles errors gracefully
    agent_graph = create_react_agent(
        model=model,
        tools=tools,
    )
    
    return agent_graph

# ==================== MAIN ====================

def main():
    """Main function to run the ReAct agent"""
    
    print("\n" + "=" * 70)
    print("🤖 LangGraph ReAct Agent - Simplified with create_react_agent()")
    print("=" * 70)
    print("\nThis agent uses LangGraph's built-in ReAct implementation.")
    print("Available tools:")
    print("  • get_database_schema - Get Chinook database structure")
    print("  • query_database - Execute SQL SELECT queries")
    print("  • execute_calculation - Do math calculations")
    print("\n" + "=" * 70)
    print("Ask questions about the Chinook database (or type 'quit' to exit)")
    print("=" * 70 + "\n")
    
    # Create the agent
    agent_graph = create_chinook_agent()
    
    while True:
        user_input = input("You: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ("quit", "exit"):
            print("\nGoodbye!")
            break
        
        print("\n🤔 Agent is thinking...\n")
        
        try:
            # Invoke the agent with the user's question
            # The agent will automatically:
            # 1. Decide what tools to use
            # 2. Use them in a loop (ReAct pattern)
            # 3. Generate a final answer
            result = agent_graph.invoke(
                {"messages": [{"role": "user", "content": user_input}]},
                config={"recursion_limit": 25}  # Prevent infinite loops
            )
            
            # Extract and display the final answer
            if "messages" in result:
                # Get the last message (should be the assistant's final response)
                messages = result["messages"]
                
                # Find the last assistant message
                for msg in reversed(messages):
                    if hasattr(msg, 'content') and msg.content:
                        print("Agent:", msg.content)
                        break
            
        except Exception as e:
            print(f"❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
        
        print()

if __name__ == "__main__":
    main()
