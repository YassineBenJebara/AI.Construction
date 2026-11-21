"""LLM access with a swappable provider and an on-disk cache.

Providers:
    "claude" – Anthropic API (needs ANTHROPIC_API_KEY). Used for the hackathon; data is anonymised.
    "ollama" – a local model via Ollama (http://localhost:11434). Same prompts; data never leaves the machine.

Every answer is cached by (provider, model, prompt), so re-running the demo costs nothing and is instant.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache" / "llm"
DEFAULT_CLAUDE_MODEL = os.environ.get("LV_CLAUDE_MODEL", "claude-haiku-5-5")
DEFAULT_OLLAMA_MODEL = os.environ.get("LV_OLLAMA_MODEL", "qwen2.5:7b")


class LLMError(RuntimeError):
    pass


def _cache_path(provider: str, model: str, system: str, prompt: str) -> Path:
    h = hashlib.sha256(f"{provider}|{model}|{system}|{prompt}".encode("utf-8")).hexdigest()[:32]
    return CACHE_DIR / f"{h}.json"


def extract_json(text: str):
    """Parse the first JSON object or array in a model answer (models sometimes add prose or ```json fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError(f"No valid JSON in model answer: {text[:200]}")


class LLM:
    def __init__(self, provider: str = "claude", model: Optional[str] = None, api_key: Optional[str] = None,
                 use_cache: bool = True, max_tokens: int = 4000):
        self.provider = provider
        self.model = model or (DEFAULT_CLAUDE_MODEL if provider == "claude" else DEFAULT_OLLAMA_MODEL)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.use_cache = use_cache
        self.max_tokens = max_tokens
        self.calls = 0          # real API calls (cache misses)
        self.cache_hits = 0
        self.input_tokens = 0
        self.output_tokens = 0

    # ------------------------------------------------------------------ public
    def available(self) -> tuple[bool, str]:
        if self.provider == "claude":
            if not self.api_key:
                return False, "No ANTHROPIC_API_KEY set."
            try:
                import anthropic  # noqa: F401
            except ImportError:
                return False, "Package 'anthropic' not installed (pip install anthropic)."
            return True, f"Claude ({self.model})"
        if self.provider == "ollama":
            try:
                import requests
                r = requests.get("http://localhost:11434/api/tags", timeout=2)
                return (r.ok, f"Ollama ({self.model})" if r.ok else "Ollama not reachable")
            except Exception:
                return False, "Ollama not running on localhost:11434."
        return False, f"Unknown provider {self.provider}"

    def ask_json(self, system: str, prompt: str):
        """Send a prompt, return parsed JSON. Uses the cache when possible."""
        path = _cache_path(self.provider, self.model, system, prompt)
        if self.use_cache and path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        text = self._call(system, prompt)
        data = extract_json(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return data

    # ------------------------------------------------------------------ providers
    def _call(self, system: str, prompt: str) -> str:
        self.calls += 1
        if self.provider == "claude":
            import anthropic

            client = anthropic.Anthropic(api_key=self.api_key)
            msg = client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            self.input_tokens += getattr(msg.usage, "input_tokens", 0)
            self.output_tokens += getattr(msg.usage, "output_tokens", 0)
            return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        if self.provider == "ollama":
            import requests

            r = requests.post(
                "http://localhost:11434/api/chat",
                json={"model": self.model, "stream": False, "format": "json",
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
                timeout=600,
            )
            if not r.ok:
                raise LLMError(f"Ollama error {r.status_code}: {r.text[:200]}")
            return r.json()["message"]["content"]
        raise LLMError(f"Unknown provider {self.provider}")
