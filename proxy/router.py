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

def _signal_length(text: str) -> float:
    """Signal A: token/length heuristic."""
    word_count = len(text.split())
    if word_count < 20:
        return 0.2
    elif word_count <= 100:
        return 0.5
    else:
        return 0.8

def _signal_content_type(text: str) -> float:
    """Signal B: content-type detection."""
    lower = text.lower()
    code_markers = ["```", "def ", "class ", "function ", "import ", "select ", "create "]
    math_markers = ["=", "\u222b", "\u2211", "equation", "proof", "theorem", "formula"]
    analysis_markers = ["explain", "analyze", "compare", "evaluate", "summarize", "critique"]

    if any(m in text for m in code_markers) or any(m in lower for m in ["def ", "class ", "import ", "select ", "create "]):
        return 0.9
    if any(m in text for m in math_markers) or any(m in lower for m in ["equation", "proof", "theorem", "formula"]):
        return 0.9
    if any(m in lower for m in analysis_markers):
        return 0.9
    # simple chat heuristic: short and no special markers
    if len(text.split()) < 15:
        return 0.2
    return 0.5

class Router:
    def __init__(self, registry: BackendRegistry, threshold: float = 0.5):
        self.registry = registry
        self.threshold = threshold
        self._routellm = None  # lazy load
        self.last_signals: dict = {}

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
                self._routellm = None  # fallback: score 0.5

    def _score(self, messages: list) -> float:
        """Score prompt complexity 0.0-1.0 using composite multi-signal scoring."""
        text = _extract_text(messages)

        # Signal A: length heuristic (weight 0.3)
        signal_a = _signal_length(text) if text else 0.5

        # Signal B: content-type detection (weight 0.3)
        signal_b = _signal_content_type(text) if text else 0.5

        # Signal C: RouteLLM MF classifier (weight 0.4)
        self._load_routellm()
        if self._routellm is None:
            signal_c = 0.5  # unavailable: neutral, don't force Claude
        elif not text:
            signal_c = 0.5
        else:
            try:
                needs_strong = self._routellm.route(
                    prompt=text,
                    threshold=self.threshold,
                    routers=["mf"],
                )
                signal_c = 1.0 if needs_strong else 0.0
            except Exception:
                signal_c = 0.5

        composite = 0.3 * signal_a + 0.3 * signal_b + 0.4 * signal_c

        self.last_signals = {
            "length": signal_a,
            "content_type": signal_b,
            "routellm": signal_c,
            "composite": composite,
        }

        return composite

    def route(self, messages: list, active_tool_backend: Optional[str]) -> Backend:
        # Stage 1a: honour active tool chain pinning
        if active_tool_backend:
            return self.registry.get(active_tool_backend)

        # Stage 1b: any tool_use/tool_result blocks -> Claude
        if _has_tool_use(messages):
            return self.registry.get("claude")

        # Stage 2: composite classifier
        score = self._score(messages)
        if score >= self.threshold:
            return self.registry.get("claude")

        # Route to best non-Claude capable backend
        capable = self.registry.get_capable(requires_tools=False)
        non_claude = [b for b in capable if b.name != "claude"]
        return non_claude[0] if non_claude else self.registry.get("claude")
