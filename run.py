import sys
import os
import json
from pathlib import Path
import uvicorn
from proxy.config import settings


def check_config():
    print(f"ANTHROPIC_API_KEY: {'set' if settings.anthropic_api_key and settings.anthropic_api_key != 'your-anthropic-key-here' else 'NOT SET ❌'}")
    print(f"NVIDIA_API_KEY: {'set' if settings.nvidia_api_key else 'not set (optional)'}")
    print(f"Router threshold: {settings.router_threshold}")
    print(f"NVIDIA model: {settings.default_nvidia_model}")
    print(f"Proxy port: {settings.proxy_port}")
    print(f"Session TTL: {settings.session_ttl_hours}h")

    # Show extra backends from backends.json
    extra = _get_backends_from_file()
    if extra:
        print(f"\nExtra backends from backends.json ({len(extra)}):")
        for b in extra:
            name = b.get("name", "<unnamed>")
            base_url = b.get("base_url", "<no base_url>")
            model_id = b.get("model_id", "<no model_id>")
            env_var = b.get("api_key_env", "")
            key_status = "set" if (env_var and os.environ.get(env_var)) else ("no key needed" if not env_var else f"{env_var} not set")
            print(f"  - {name}  {base_url}  model={model_id}  key={key_status}")
    else:
        print("\nNo extra backends in backends.json.")

    if not settings.anthropic_api_key or settings.anthropic_api_key == "your-anthropic-key-here":
        print("\n❌ Config invalid. Set ANTHROPIC_API_KEY in .env")
        sys.exit(1)
    print("\n✅ Config looks good. Run: python run.py")


def _read_env(env_path: Path) -> dict:
    """Parse .env file into a dict."""
    env = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env[k.strip()] = v.strip()
    return env


def _write_env(env_path: Path, env: dict):
    """Write dict back to .env file."""
    lines = []
    for k, v in env.items():
        lines.append(f"{k}={v}")
    env_path.write_text("\n".join(lines) + "\n")
    print(f"  ✅ Saved to {env_path}")


def _get_backends_from_file() -> list:
    path = Path("backends.json")
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"  Warning: backends.json is malformed and will be ignored ({exc})")
    return []


def keys_menu():
    """Interactive menu to add/update API keys in .env"""
    env_path = Path(".env")
    env = _read_env(env_path)

    # Built-in key slots
    builtin_keys = [
        ("ANTHROPIC_API_KEY", "Anthropic (Claude) — required"),
        ("NVIDIA_API_KEY",    "NVIDIA NIM — optional"),
    ]

    # Dynamic keys from backends.json
    extra_keys = []
    for b in _get_backends_from_file():
        env_var = b.get("api_key_env", "")
        if env_var and env_var not in dict(builtin_keys):
            extra_keys.append((env_var, f"{b['name']} ({b['base_url']})"))

    all_keys = builtin_keys + extra_keys

    if Path("backends.example.json").exists():
        print("\n  Tip: see backends.example.json for extra-backend configuration examples.")

    print("\n╔══════════════════════════════════════════════╗")
    print("║         LLM Router — API Key Manager         ║")
    print("╠══════════════════════════════════════════════╣")
    for i, (var, label) in enumerate(all_keys, 1):
        current = env.get(var, "")
        masked = ("*" * 8 + current[-4:]) if len(current) > 4 else ("set" if current else "not set")
        status = "✅" if current else "⬜"
        print(f"  {i}. {status} {label}")
        print(f"        env: {var}  [{masked}]")
    print(f"  {len(all_keys)+1}. Add a new backend to backends.json")
    print("  0. Exit")
    print("╚══════════════════════════════════════════════╝")

    while True:
        try:
            choice = input("\nSelect option: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            return

        if choice == "0":
            return

        if choice == str(len(all_keys) + 1):
            _add_backend_wizard(env, env_path)
            return

        try:
            idx = int(choice) - 1
            if 0 <= idx < len(all_keys):
                var, label = all_keys[idx]
                try:
                    new_val = input(f"  Enter value for {var} (blank to skip): ").strip()
                except (KeyboardInterrupt, EOFError):
                    print("\nBye.")
                    return
                if new_val:
                    env[var] = new_val
                    _write_env(env_path, env)
                else:
                    print("  Skipped.")
            else:
                print("  Invalid choice.")
        except ValueError:
            print("  Invalid input.")


def _add_backend_wizard(env: dict, env_path: Path):
    """Walk the user through adding a new OpenAI-compatible backend."""
    print("\n── Add new OpenAI-compatible backend ──")
    print("(Examples: Groq, Together AI, Ollama, Mistral, OpenAI)")
    try:
        name     = input("  Backend name (slug, e.g. groq-llama): ").strip()
        base_url = input("  Base URL (e.g. https://api.groq.com/openai/v1): ").strip()
        model_id = input("  Model ID (e.g. llama-3.3-70b-versatile): ").strip()
        env_var  = input("  API key env var name (e.g. GROQ_API_KEY, blank if none): ").strip()
        api_key  = input(f"  API key value (stored in .env){' — blank to skip' if not env_var else ''}: ").strip()
        tools_in = input("  Supports tool use? [y/N]: ").strip().lower()
        ctx_in   = input("  Context window size [128000]: ").strip()
        prio_in  = input("  Priority (lower = preferred, e.g. 3): ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.")
        return

    if not name or not base_url or not model_id:
        print("  ❌ Name, base URL and model ID are required.")
        return

    entry = {
        "name": name,
        "base_url": base_url,
        "api_key_env": env_var or "",
        "model_id": model_id,
        "supports_tools": tools_in == "y",
        "context_window": int(ctx_in) if ctx_in.isdigit() else 128000,
        "priority": int(prio_in) if prio_in.isdigit() else 10,
    }

    # Write to backends.json
    path = Path("backends.json")
    existing = []
    if path.exists():
        try:
            existing = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"  Warning: existing backends.json is malformed; it will be overwritten. ({exc})")
    existing.append(entry)
    path.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"  ✅ Added '{name}' to backends.json")

    # Save API key to .env if provided
    if env_var and api_key:
        env[env_var] = api_key
        _write_env(env_path, env)
        print(f"  ✅ {env_var} saved to .env")

    print(f"\n  Backend '{name}' is ready. Restart the proxy to use it.")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_config()
    elif "--keys" in sys.argv:
        keys_menu()
    else:
        uvicorn.run("proxy.server:app", host="127.0.0.1", port=settings.proxy_port, reload=True)
