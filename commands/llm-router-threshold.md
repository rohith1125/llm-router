# /llm-router-threshold

View or change the routing threshold that decides which backend handles each request.

When this command is run:
1. Run `curl -s http://localhost:9099/threshold` and show the current threshold value
2. Explain what the threshold means: "Lower = more NVIDIA (cheaper), Higher = more Claude (smarter). Requests are scored by complexity; those scoring above the threshold go to Claude, below go to NVIDIA."
3. Offer these presets and ask the user what they want to set:
   - `cheap` → 0.2 (mostly NVIDIA)
   - `balanced` → 0.5 (default)
   - `smart` → 0.8 (mostly Claude)
   - `always-nvidia` → 0.0 (all requests to NVIDIA)
   - `always-claude` → 1.0 (all requests to Claude)
   - Or any custom value between 0.0 and 1.0
4. Apply the chosen value: `curl -s -X POST http://localhost:9099/threshold -H "Content-Type: application/json" -d '{"threshold": X}'` (replace X with the chosen value)
5. Confirm: "Threshold set to X. Requests scoring above X go to Claude, below go to NVIDIA."
