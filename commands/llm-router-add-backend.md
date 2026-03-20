# /llm-router-add-backend

Add a new OpenAI-compatible LLM backend to the router.

When this command is run:
1. Ask the user which provider they want to add (or let them specify a custom one)
2. Run `cd ~/llm-router && python run.py --keys` and guide them through option "Add a new backend to backends.json"
3. After saving, remind them to restart the proxy for changes to take effect: `python run.py`

Common providers to suggest:
- **Groq** (free, fast) — https://console.groq.com
- **NVIDIA NIM** (free tier) — https://build.nvidia.com
- **Together AI** — https://api.together.xyz
- **Ollama** (local, free) — http://localhost:11434/v1, no API key needed
- **OpenAI** — https://platform.openai.com
