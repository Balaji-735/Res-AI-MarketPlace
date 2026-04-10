# Chinook Q&A Agent (Mistral-backed)

This project answers natural-language questions about the `Chinook.db` SQLite database using Mistral-backed agent workflows. It now includes:

- direct in-process execution
- an authenticated A2A wrapper with an AgentCard
- a benchmark that compares direct vs A2A on accuracy, latency, and token count

Prerequisites
- Place your `Chinook.db` file in the project root.
- Create an environment variable `MISTRAL_API_KEY` with your Mistral API key.
- Optionally set `MISTRAL_MODEL` and the A2A settings from `.env.example`.

Install

```bash
python -m pip install -r requirements.txt
```

Usage

Set the API key (PowerShell example):

```powershell
$env:MISTRAL_API_KEY = 'YOUR_KEY_HERE'
python react_agent.py
```

Run the authenticated A2A server:

```powershell
$env:A2A_BEARER_TOKEN = 'YOUR_PRIVATE_TOKEN'
python a2a_server.py
```

Run the direct-vs-A2A comparison:

```powershell
$env:MISTRAL_API_KEY = 'YOUR_KEY_HERE'
$env:A2A_BEARER_TOKEN = 'YOUR_PRIVATE_TOKEN'
python benchmark_a2a.py
```

Enable protocol-level terminal tracing for AgentCard fetches and A2A request flow:

```powershell
$env:A2A_TRACE_PROTOCOL = 'true'
python benchmark_a2a.py
```

Disable tracing if you want concise benchmark output only:

```powershell
$env:A2A_TRACE_PROTOCOL = 'false'
python benchmark_a2a.py
```

Outputs:
- `a2a_comparison_results.csv`
- `a2a_comparison_results.json`
- `A2A_COMPARISON_REPORT.md`

Marketplace

Run the marketplace web app:

```powershell
python marketplace_app.py
```

Open `http://127.0.0.1:8020/catalog` to browse agents, log in with a demo user, and mock-purchase an agent.

After purchase, the marketplace provides:
- a protected agent card URL
- a protected marketplace A2A URL
- a per-purchase bearer token for calling the agent
- a browser chatbot page for purchased agents

Marketplace agents:
- `Chinook Analyst Pro`: multi-agent SQL analyst for `Chinook.db`
- `Chinook Quick Query`: lightweight SQL question-answering agent
- `Movie Assistant Studio`: movie assistant with intent routing, recommendations, memory, SQL lookup, and general chat

Example Movie Assistant questions:
- `Recommend sci-fi movies like The Matrix`
- `Who directed it?`
- `Hello, what can you do?`

The marketplace stores demo users, purchases, and purchase tokens in `marketplace.db`.

Security notes
- Never hardcode API keys. Use environment variables or a secrets manager.
- Use a private bearer token for the A2A endpoints so the agent is not publicly accessible.
- Do not commit `Chinook.db` or keys to source control.
