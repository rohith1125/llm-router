# /llm-router-models

View all configured model backends and learn how to add or switch models.

When this command is run:
1. Run `curl -s http://localhost:9099/backends` and display all backends in a table with columns: Name | Model | Provider | Status | Priority
2. Read the file `~/Desktop/llm-router/backends.example.json` and compare its entries to the active backends. List any providers present in the example file that are not yet active, so the user knows what they can add.
3. Tell the user their options:
   - **Force a backend**: "Run `/llm-router-use` to route all traffic to a specific backend"
   - **Adjust routing split**: "Run `/llm-router-threshold` to control how often cheap vs. smart models are used"
   - **Add a new backend**: "Run `/llm-router-add-backend` to add Groq, Together AI, Ollama, OpenAI, or any OpenAI-compatible provider"
   - **How auto-routing works**: "The router automatically picks the highest-priority enabled non-Claude backend for cheap requests. Claude handles complex requests based on the threshold."
