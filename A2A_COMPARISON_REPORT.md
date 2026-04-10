# A2A Comparison Report

## Setup

- Agent mode: `react`
- Runs per question: `1`
- Authentication: `Bearer token`
- AgentCard: `/.well-known/agent-card.json`

## Results

| Mode | Accuracy | Avg Latency (ms) | Avg Agent Latency (ms) | Avg Protocol Overhead (ms) | Avg Total Tokens |
|------|----------|------------------|-------------------------|----------------------------|------------------|
| Direct | 0.8000 | 4060.72 | 4060.72 | 0.00 | 1570.50 |
| A2A | 0.8000 | 3851.63 | 3842.03 | 9.60 | 1568.90 |

## Delta

- Latency delta (A2A - Direct): `-209.09 ms`
- Accuracy delta (A2A - Direct): `0.0000`
- Token delta (A2A - Direct): `-1.60`

## Notes

- Accuracy ignores column aliases and compares normalized result values.
- A2A overhead is measured as total client-observed latency minus the agent's internal latency.