# /llm-router-stats

Show routing statistics and recent decisions for the last 24 hours.

When this command is run:
1. Run `curl -s "http://localhost:9099/stats?since_hours=24"` to get routing statistics
2. Run `curl -s "http://localhost:9099/logs?limit=5"` to get the last 5 routing decisions
3. Display the stats clearly:
   - Total requests in the last 24 hours
   - Percentage of requests routed to each backend
   - Average latency comparison between backends (if available)
   - **Estimated cost savings**: assume Claude costs $3.00/M tokens and NVIDIA costs $0.27/M tokens, with an average of 500 tokens per request. Calculate: (nvidia_requests * 500 / 1,000,000) * (3.00 - 0.27) and show as approximate savings vs. sending everything to Claude.
4. Display the last 5 routing decisions as a table: Time | Backend | Score | Latency
5. If the proxy is not reachable, tell the user to start it with `cd ~/Desktop/llm-router && python run.py`
