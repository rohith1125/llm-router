# /llm-router-use

Force all requests to a specific backend, or return to automatic routing.

When this command is run:
1. Run `curl -s http://localhost:9099/backends` and display all backends with their name, model, and enabled status
2. Ask the user which backend they want to force, or "auto" to return to automatic routing
3. Based on their choice:
   - If they pick **"nvidia"** (or any non-Claude backend): set threshold to 0.0 so all requests go there. Run: `curl -s -X POST http://localhost:9099/threshold -H "Content-Type: application/json" -d '{"threshold": 0.0}'`
   - If they pick **"claude"**: set threshold to 1.0 so all requests go to Claude. Run: `curl -s -X POST http://localhost:9099/threshold -H "Content-Type: application/json" -d '{"threshold": 1.0}'`
   - If they pick **"auto"**: reset threshold to 0.5 for balanced automatic routing. Run: `curl -s -X POST http://localhost:9099/threshold -H "Content-Type: application/json" -d '{"threshold": 0.5}'`
4. Note: Claude Code does not support custom request headers, so backend forcing works via threshold adjustment. For precise per-request forcing, use curl with the `x-force-backend: <name>` header directly against the proxy.
5. Confirm the change: "Routing all requests to [backend]. Use `/llm-router-use` again to change."
