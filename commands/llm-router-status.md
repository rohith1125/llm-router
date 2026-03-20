# /llm-router-status

Check the status of the LLM Router Proxy.

When this command is run:
1. Run `curl -s http://localhost:9099/health` and show the result
2. If healthy, run `python run.py --check` from the llm-router directory to show all configured backends and keys
3. Show recent routing log: `python scripts/view_logs.py` (last 10 entries)
4. If not running, tell the user to start it with `cd ~/llm-router && python run.py`
