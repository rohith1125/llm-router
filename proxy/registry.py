import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

log = logging.getLogger(__name__)

@dataclass(frozen=True)
class Backend:
    name: str
    base_url: str
    api_key: str
    model_id: str
    supports_tools: bool
    context_window: int
    priority: int  # lower = higher priority

class BackendRegistry:
    def __init__(self, anthropic_key: str = "", nvidia_key: str = "", backends_file: str = "backends.json"):
        self._disabled: set = set()
        self._backends: dict[str, Backend] = {
            "claude": Backend(
                name="claude",
                base_url="https://api.anthropic.com",
                api_key=anthropic_key,
                model_id="claude-sonnet-4-6",
                supports_tools=True,
                context_window=200000,
                priority=1,
            ),
        }

        # Add NVIDIA only if a key is provided
        if nvidia_key:
            self._backends["nvidia"] = Backend(
                name="nvidia",
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=nvidia_key,
                model_id="meta/llama-3.3-70b-instruct",
                supports_tools=True,
                context_window=128000,
                priority=2,
            )

        # Load additional backends from backends.json (if present)
        path = Path(backends_file)
        if path.exists():
            self._load_from_file(path)

    def _load_from_file(self, path: Path) -> None:
        try:
            with open(path) as f:
                entries = json.load(f)
        except json.JSONDecodeError as exc:
            log.warning("backends.json is malformed and will be ignored: %s", exc)
            return
        except OSError as exc:
            log.warning("Could not read backends.json: %s", exc)
            return

        if not isinstance(entries, list):
            log.warning("backends.json must contain a JSON array; ignoring file.")
            return

        for i, entry in enumerate(entries):
            # Validate required fields
            missing = [f for f in ("name", "base_url", "model_id") if not entry.get(f)]
            if missing:
                log.warning(
                    "backends.json entry #%d skipped — missing required fields: %s",
                    i,
                    ", ".join(missing),
                )
                continue

            name = entry["name"]
            if name in self._backends:
                continue  # built-in backends take precedence
            api_key_env = entry.get("api_key_env", "")
            api_key = os.environ.get(api_key_env, "") if api_key_env else ""
            self._backends[name] = Backend(
                name=name,
                base_url=entry["base_url"],
                api_key=api_key,
                model_id=entry["model_id"],
                supports_tools=entry.get("supports_tools", False),
                context_window=entry.get("context_window", 4096),
                priority=entry.get("priority", 10),
            )

    def list_backends(self) -> List[Backend]:
        return list(self._backends.values())

    def get(self, name: str) -> Backend:
        if name not in self._backends:
            raise KeyError(f"Backend '{name}' not found")
        return self._backends[name]

    def disable(self, name: str) -> None:
        if name not in self._backends:
            raise KeyError(f"Backend '{name}' not found")
        self._disabled.add(name)

    def enable(self, name: str) -> None:
        if name not in self._backends:
            raise KeyError(f"Backend '{name}' not found")
        self._disabled.discard(name)

    def is_disabled(self, name: str) -> bool:
        return name in self._disabled

    def update_model(self, name: str, model_id: str) -> Backend:
        if name not in self._backends:
            raise KeyError(f"Backend '{name}' not found")
        old = self._backends[name]
        updated = Backend(
            name=old.name,
            base_url=old.base_url,
            api_key=old.api_key,
            model_id=model_id,
            supports_tools=old.supports_tools,
            context_window=old.context_window,
            priority=old.priority,
        )
        self._backends[name] = updated
        return updated

    def get_capable(self, requires_tools: bool = False) -> List[Backend]:
        backends = [b for b in self._backends.values()
                    if (not requires_tools or b.supports_tools)
                    and b.name not in self._disabled]
        return sorted(backends, key=lambda b: b.priority)
