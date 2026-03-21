# LLM Router Proxy

A local proxy server that makes Claude Code model-agnostic. It sits between Claude Code and the Anthropic API, intercepting every request and intelligently routing it to the cheapest backend that can handle it. Simple, low-stakes tasks go to a cheaper alternative backend (NVIDIA NIM, Groq, Together AI, Ollama, or any OpenAI-compatible endpoint); complex or critical tasks go to Claude Sonnet. Conversation context is shared across all backends via SQLite, and tool call chains are pinned to a single backend to prevent broken agentic loops.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Claude Code (claude CLI)                                    │
│  ANTHROPIC_BASE_URL=http://localhost:9099                    │
└───────────────────────┬─────────────────────────────────────┘
                        │ POST /v1/messages
                        ▼
┌─────────────────────────────────────────────────────────────┐
│  LLM Router Proxy  (FastAPI · port 9099)                    │
│                                                              │
│  ┌─────────────┐   ┌───────────────┐   ┌─────────────────┐ │
│  │ ContextStore│   │    Router     │   │ RoutingLogger   │ │
│  │  (SQLite)   │◄──│ RouteLLM MF  │──►│  (SQLite)       │ │
│  │  sessions + │   │  classifier   │   │  routing_log    │ │
│  │  messages   │   └───────┬───────┘   └─────────────────┘ │
│  └─────────────┘           │                                │
└───────────────────────┬────┼────────────────────────────────┘
                        │    │
          score < 0.5   │    │  score >= 0.5
          no tool chain │    │  tool call detected
                        │    │  or tool chain active
                        ▼    ▼
          ┌─────────────┐  ┌──────────────────────────┐
          │ Alt backend │  │ Anthropic API            │
          │ (NVIDIA NIM,│  │ claude-sonnet-4-6        │
          │ Groq, etc.) │  │ (paid, full capability)  │
          └─────────────┘  └──────────────────────────┘
```

---

## Prerequisites

- Python 3.11+
- pip
- Claude Code subscription (the proxy forwards your existing auth — no separate API key needed)
- Optionally, one or more alternative backend API keys (NVIDIA NIM, Groq, Together AI, OpenAI, or a local Ollama instance) to enable cost-saving routing to cheaper models

---

## Step-by-Step Setup

### 1. Navigate to the project directory

```bash
cd llm-router/
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Optionally add alternative backends

**This step can be skipped entirely.** Without any backend keys configured, all traffic passes through to Anthropic using Claude Code's own subscription auth — no API key needed.

If you want to enable cost-saving routing to cheaper models, add one or more of the following:

| Provider | Free tier | Sign-up URL |
|---|---|---|
| NVIDIA NIM | Yes | https://build.nvidia.com |
| Groq | Yes | https://console.groq.com |
| Together AI | Credits | https://api.together.xyz |
| OpenAI | Paid | https://platform.openai.com |
| Ollama (local) | Free | https://ollama.com |

### 4. Set up `backends.json`

Copy the example file and edit it to keep only the backends you want to use:

```bash
cp backends.example.json backends.json
```

The file is a JSON array. Each entry defines one OpenAI-compatible backend. Remove any entries whose API keys you don't have. You can also add new backends interactively (see [Adding LLM Backends](#adding-llm-backends) below).

### 5. Configure your environment

```bash
cp .env.example .env
```

Open `.env`. All keys are optional — uncomment only the ones you need:

```
# ANTHROPIC_API_KEY=sk-ant-...  # only if using a separate key instead of your subscription
# NVIDIA_API_KEY=nvapi-...      # if using NVIDIA NIM
# GROQ_API_KEY=gsk_...          # if using Groq
# TOGETHER_API_KEY=...          # if using Together AI
# OPENAI_API_KEY=sk-...         # if using OpenAI
```

All values have sensible defaults (see Configuration Reference below). With no keys set, all traffic goes to Claude via your Claude Code subscription.

### 6. Start the proxy

```bash
python run.py
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:9099 (Press CTRL+C to quit)
```

The proxy binds to `127.0.0.1` (loopback only) for security.

### 7. Point Claude Code at the proxy

In a separate terminal:

```bash
export ANTHROPIC_BASE_URL=http://localhost:9099
claude
```

All Claude Code traffic now flows through the router. You can verify the proxy is alive at any time:

```bash
curl http://localhost:9099/health
# {"status":"ok"}
```

---

## Configuration Reference

All variables are set in `.env`. Defaults are shown.

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | *(optional)* | Your Anthropic API key. If not set, the proxy forwards Claude Code's own auth headers. Only needed if you want to use a separate key instead of your subscription. |
| `NVIDIA_API_KEY` | `""` | Your NVIDIA NIM API key. Leave blank to disable NVIDIA routing (all traffic goes to Claude). |
| `ROUTER_THRESHOLD` | `0.5` | Complexity score cut-off (0.0–1.0). Scores at or above this go to Claude; scores below go to NVIDIA. Raise to send more traffic to NVIDIA; lower to send more to Claude. |
| `DEFAULT_NVIDIA_MODEL` | `meta/llama-3.3-70b-instruct` | The NVIDIA NIM model ID to use for cheap requests. Must be available in your NVIDIA account. |
| `PROXY_PORT` | `9099` | TCP port the proxy listens on. Change if 9099 is in use. |
| `SESSION_TTL_HOURS` | `24` | How many hours of conversation history to retain in the SQLite context store. Older messages are excluded from context window injection. |
| `ANTHROPIC_TIMEOUT_SECONDS` | `120` | Request timeout for calls forwarded to the Anthropic API. |
| `NVIDIA_TIMEOUT_SECONDS` | `60` | Request timeout for calls forwarded to NVIDIA NIM. |

---

## How Routing Works

Each incoming request is scored by the **RouteLLM MF (matrix factorization) classifier**, which rates prompt complexity from `0.0` (trivial) to `1.0` (complex). The routing logic runs in this order:

1. **Tool chain pinning** — If a previous turn in this session started a tool call sequence, all subsequent turns in that chain are sent to the same backend. This prevents broken multi-turn agentic loops.

2. **Tool block detection** — If the current request contains `tool_use` or `tool_result` content blocks, it is always routed to Claude (NVIDIA models may not handle Anthropic tool schemas reliably).

3. **Classifier threshold** — The RouteLLM classifier scores the last user message. If `score >= ROUTER_THRESHOLD`, the request goes to Claude. If `score < ROUTER_THRESHOLD`, it goes to the best available NVIDIA backend.

4. **Automatic fallback** — If NVIDIA returns an error (rate limit, timeout, etc.), the proxy transparently retries the same request against Claude. The fallback is logged with `fallback_triggered=1`.

**If RouteLLM fails to load** (e.g., missing model weights on first run), the proxy defaults to sending everything to Claude until the classifier becomes available.

---

## Adding LLM Backends

### Interactive wizard (recommended)

```bash
python run.py --keys
```

This opens a menu where you can:
- Set or update any API key in `.env`
- Add a new OpenAI-compatible backend to `backends.json` via a guided wizard

### Manual edit

Open `backends.json` (create it from `backends.example.json` if needed) and add an entry:

```json
{
  "name": "groq-llama",
  "base_url": "https://api.groq.com/openai/v1",
  "api_key_env": "GROQ_API_KEY",
  "model_id": "llama-3.3-70b-versatile",
  "supports_tools": true,
  "context_window": 128000,
  "priority": 3
}
```

| Field | Required | Description |
|---|---|---|
| `name` | Yes | Unique slug used in routing logs |
| `base_url` | Yes | OpenAI-compatible API root |
| `api_key_env` | No | Name of the env var holding the key (e.g. `GROQ_API_KEY`) |
| `model_id` | Yes | Model identifier to pass in requests |
| `supports_tools` | No | Whether the backend handles Anthropic tool schemas (default: `false`) |
| `context_window` | No | Token context limit (default: `4096`) |
| `priority` | No | Lower = preferred when multiple backends are eligible (default: `10`) |

Restart the proxy after editing `backends.json`.

---

## Viewing Routing Logs

Routing decisions are stored in `proxy_context.db` (created automatically in the project directory).

Open an interactive session:

```bash
sqlite3 proxy_context.db
```

Useful queries:

```sql
-- Last 20 routing decisions
SELECT datetime(created_at, 'unixepoch', 'localtime') AS time,
       session_id,
       backend_chosen,
       round(score, 3) AS score,
       fallback_triggered,
       round(latency_ms) AS latency_ms
FROM routing_log
ORDER BY id DESC
LIMIT 20;

-- Breakdown by backend
SELECT backend_chosen, COUNT(*) AS requests, AVG(latency_ms) AS avg_ms
FROM routing_log
GROUP BY backend_chosen;

-- Fallback rate
SELECT COUNT(*) AS total,
       SUM(fallback_triggered) AS fallbacks,
       round(100.0 * SUM(fallback_triggered) / COUNT(*), 1) AS fallback_pct
FROM routing_log;
```

Exit with `.quit`.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'proxy'`

Run `python run.py` from inside the `llm-router/` directory, not a parent directory.

### `pydantic_settings.env_settings.EnvSettingsError` / missing `ANTHROPIC_API_KEY`

The proxy could not find a `.env` file. Make sure you copied `.env.example` to `.env`. API keys are optional — if you're using your Claude Code subscription, no keys are required.

### Port 9099 already in use

Change `PROXY_PORT` in `.env` to a free port, then update `ANTHROPIC_BASE_URL` accordingly:

```bash
export ANTHROPIC_BASE_URL=http://localhost:<new_port>
```

### NVIDIA requests fail with 401

Your `NVIDIA_API_KEY` is invalid or expired. Regenerate it at https://build.nvidia.com. If you leave `NVIDIA_API_KEY` blank, all traffic routes to Claude without error.

### NVIDIA requests succeed but responses look garbled

The default model `meta/llama-3.3-70b-instruct` may not be enabled on your NVIDIA account. Visit https://build.nvidia.com and verify the model is available to your key, or change `DEFAULT_NVIDIA_MODEL` to a model that is.

### A `backends.json` backend is not being used

1. Confirm `backends.json` exists in the project root (copy from `backends.example.json` if not).
2. Check the proxy startup logs for warnings like `backends.json entry #N skipped`.
3. Verify the `api_key_env` variable is set in `.env` — run `python run.py --keys` to check and update keys interactively.
4. Restart the proxy after any changes to `backends.json` or `.env`.

### RouteLLM classifier not loading

On first run, RouteLLM may need to download model weights. Check the console for download progress. Until the classifier is ready, all traffic is safely routed to Claude. Ensure you have a working internet connection and enough disk space (~1 GB).

### Claude Code still hits the real Anthropic API

Verify the environment variable is exported in the same shell session running `claude`:

```bash
echo $ANTHROPIC_BASE_URL
# Should print: http://localhost:9099
```

If empty, re-run `export ANTHROPIC_BASE_URL=http://localhost:9099` before launching `claude`.
