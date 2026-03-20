# LLM Router Setup

**Trigger:** When the user runs `/llm-router-setup`, asks to "set up the llm router", "configure llm routing", or "add a new LLM backend".

## What this skill does

Guides the user through setting up the LLM Router Proxy so Claude Code can route requests to multiple LLM backends.

## Steps to follow

1. **Check if the proxy is already running**
   ```bash
   curl -s http://localhost:9099/health
   ```
   If it returns `{"status":"ok"}`, the proxy is already running — tell the user and skip to step 5.

2. **Check dependencies**
   - Verify Python 3.10+ is available: `python3 --version`
   - Check if the repo exists at `~/llm-router` or ask where it was cloned

3. **Install dependencies** (if not done)
   ```bash
   cd ~/llm-router && pip install -r requirements.txt
   ```

4. **Configure API keys** using the interactive menu:
   ```bash
   cd ~/llm-router && python run.py --keys
   ```
   Walk the user through:
   - Setting `ANTHROPIC_API_KEY` (required)
   - Setting `NVIDIA_API_KEY` if they have one (free at build.nvidia.com)
   - Adding any other backends (Groq, Together AI, Ollama, etc.)

5. **Start the proxy**
   ```bash
   cd ~/llm-router && python run.py
   ```
   The proxy starts on `http://localhost:9099`

6. **Point Claude Code at the proxy**

   Add to your shell profile (`~/.zshrc` or `~/.bashrc`):
   ```bash
   export ANTHROPIC_BASE_URL=http://localhost:9099
   ```
   Then restart Claude Code.

7. **Verify everything works**
   ```bash
   curl -s http://localhost:9099/health
   python run.py --check
   ```

8. **Show routing logs** (optional):
   ```bash
   python scripts/view_logs.py
   ```

## Adding a new backend later

Run `python run.py --keys` and choose "Add a new backend". You'll be prompted for:
- Backend name, base URL, model ID
- API key (saved to `.env`)
- Tool support, context window, priority

## Supported backends (examples)

| Provider | Base URL | Free tier? |
|----------|----------|-----------|
| NVIDIA NIM | https://integrate.api.nvidia.com/v1 | ✅ Yes |
| Groq | https://api.groq.com/openai/v1 | ✅ Yes |
| Together AI | https://api.together.xyz/v1 | Paid |
| Ollama (local) | http://localhost:11434/v1 | ✅ Free |
| OpenAI | https://api.openai.com/v1 | Paid |
| Mistral | https://api.mistral.ai/v1 | Paid |
