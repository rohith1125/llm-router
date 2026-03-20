from typing import Optional
from proxy.registry import BackendRegistry, Backend

def _has_tool_use(messages: list) -> bool:
    """Check if any message contains tool_use or tool_result blocks."""
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result"):
                    return True
    return False

def _extract_text(messages: list) -> str:
    """Extract plain text from the last user message for scoring."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(b.get("text", "") for b in content if b.get("type") == "text")
    return ""

class Router:
    def __init__(self, registry: BackendRegistry, threshold: float = 0.5):
        self.registry = registry
        self.threshold = threshold
        self._routellm = None  # lazy load

    def _load_routellm(self):
        if self._routellm is None:
            try:
                from routellm.controller import Controller
                self._routellm = Controller(
                    routers=["mf"],
                    strong_model="claude-sonnet-4-6",
                    weak_model="meta/llama-3.3-70b-instruct",
                )
            except Exception:
                self._routellm = None  # fallback: always score 1.0

    def _score(self, messages: list) -> float:
        """Score prompt complexity 0.0-1.0. Higher = needs strong model."""
        self._load_routellm()
        if self._routellm is None:
            return 1.0  # safe fallback: always use Claude
        text = _extract_text(messages)
        if not text:
            return 1.0
        try:
            needs_strong = self._routellm.route(
                prompt=text,
                threshold=self.threshold,
                routers=["mf"],
            )
            return 1.0 if needs_strong else 0.0
        except Exception:
            return 1.0

    def route(self, messages: list, active_tool_backend: Optional[str]) -> Backend:
        # Stage 1a: honour active tool chain pinning
        if active_tool_backend:
            return self.registry.get(active_tool_backend)

        # Stage 1b: any tool_use/tool_result blocks -> Claude
        if _has_tool_use(messages):
            return self.registry.get("claude")

        # Stage 2: classifier
        score = self._score(messages)
        if score >= self.threshold:
            return self.registry.get("claude")

        # Route to best non-Claude capable backend
        capable = self.registry.get_capable(requires_tools=False)
        non_claude = [b for b in capable if b.name != "claude"]
        return non_claude[0] if non_claude else self.registry.get("claude")
