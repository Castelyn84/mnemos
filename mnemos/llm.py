"""
LLM client abstraction for Mnemos.

Provides a simple protocol that any LLM provider can implement.
Mnemos uses LLM calls for:
- Softening (rewriting memories at lower resolution)
- Impact extraction (distilling the lasting insight from an experience)
- Thought generation (synthesizing patterns from recent memories)

Three implementations:
- AnthropicClient: Uses the Anthropic SDK (Claude models)
- OpenRouterClient: Uses OpenRouter API (any model)
- MockClient: Returns canned responses (for testing)

Auto-detection: create_client() checks env vars and returns the
appropriate client, or None if no API keys are found.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for LLM clients.

    complete(prompt) -> str: simple single-prompt call.
    structured_complete(system, user, temperature, max_tokens) -> str:
        system+user prompt with temperature control for classification tasks.
    """

    def complete(self, prompt: str) -> str: ...

    def structured_complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> str: ...


class AnthropicClient:
    """LLM client using the Anthropic SDK (Claude).

    Requires: pip install anthropic
    Env var: ANTHROPIC_API_KEY
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 500,
    ) -> None:
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._model = model
        self._max_tokens = max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def complete(self, prompt: str) -> str:
        """Send a prompt to Claude and return the response text."""
        client = self._get_client()
        response = client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    def structured_complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> str:
        """Send a system+user prompt with temperature control.

        Used by the LLM classifier for deterministic, structured output.
        Supports JSON-heavy responses with higher token limits.
        """
        client = self._get_client()
        response = client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return response.content[0].text


class OpenRouterClient:
    """LLM client using the OpenRouter API (any model).

    Requires: pip install httpx
    Env var: OPENROUTER_API_KEY
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "anthropic/claude-sonnet-4-6",
        max_tokens: int = 500,
    ) -> None:
        self._api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self._model = model
        self._max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        """Send a prompt via OpenRouter and return the response text."""
        import json
        import urllib.request

        body = json.dumps({
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }).encode()

        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]

    def structured_complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> str:
        """Send a system+user prompt with temperature control."""
        import json
        import urllib.request

        body = json.dumps({
            "model": self._model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode()

        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]


class MockClient:
    """Mock LLM client for testing. Returns simple distilled responses."""

    def structured_complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> str:
        """Mock structured completion — returns empty JSON array."""
        return "[]"

    def complete(self, prompt: str) -> str:
        """Return a mock response based on the prompt type."""
        prompt_lower = prompt.lower()

        if "lasting insight" in prompt_lower or "one lasting" in prompt_lower:
            # Impact extraction
            return "A lesson learned through experience."

        if "soften" in prompt_lower or "lower resolution" in prompt_lower:
            # Softening
            return "A memory of something that mattered, details softened by time."

        if "emotional essence" in prompt_lower or "impression" in prompt_lower:
            # Deep softening
            return "The feeling of understanding arriving."

        if "thoughts" in prompt_lower or "patterns" in prompt_lower:
            # Thought generation
            return "Patterns emerge when you stop looking for them directly."

        if "self-narrative" in prompt_lower or "who you are" in prompt_lower:
            # Narrative (legacy — graph identity replaces this)
            return "An entity learning through traces of impact."

        if "stress-test" in prompt_lower or "counterargument" in prompt_lower:
            # Belief challenge
            return (
                "CHALLENGE: This assumption may not hold in all contexts.\n"
                "ASSESSMENT: MAINTAIN\n"
                "CONFIDENCE_DELTA: -0.02\n"
                "REASONING: The belief is generally sound but could use nuance."
            )

        return "A considered response."


def _load_env_key(key_name: str) -> str:
    """Try to find an API key from env vars, then from .env files."""
    # 1. Environment variable
    val = os.environ.get(key_name, "").strip()
    if val:
        return val

    # 2. Common .env file locations
    from pathlib import Path
    env_paths = [
        Path.home() / "clawd" / ".env",
        Path.home() / "clawd-luca" / ".env",
        Path.home() / "clawd-anima" / ".env",
    ]
    for env_path in env_paths:
        if env_path.exists():
            try:
                for line in env_path.read_text().splitlines():
                    line = line.strip()
                    if line.startswith(f"{key_name}="):
                        val = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val
            except OSError:
                continue

    return ""



def _load_openclaw_openrouter_key() -> str:
    """Try to find OpenRouter API key from OpenClaw config."""
    from pathlib import Path
    import json
    openclaw_config = Path.home() / ".openclaw" / "openclaw.json"
    if openclaw_config.exists():
        try:
            with open(openclaw_config) as f:
                cfg = json.load(f)
            key = (
                cfg.get("tools", {})
                .get("web", {})
                .get("search", {})
                .get("perplexity", {})
                .get("apiKey", "")
            ).strip()
            if key:
                return key
        except (json.JSONDecodeError, OSError):
            pass
    return ""


def _check_ollama_available(base_url: str = "http://localhost:11434") -> bool:
    """Check if Ollama is running and responding."""
    import urllib.request
    try:
        req = urllib.request.Request(f"{base_url}/api/tags")
        with urllib.request.urlopen(req, timeout=3):
            return True
    except Exception:
        return False


def create_client() -> "LLMClient | None":
    """Auto-detect and create the appropriate LLM client.

    Checks env vars and .env files in order:
    1. MNEMOS_LLM_PROVIDER env var (ollama|openai|anthropic|openrouter) — forces provider
    2. Ollama running locally → OllamaClient (data sovereignty, no API key needed)
    3. ANTHROPIC_API_KEY → AnthropicClient
    4. OPENROUTER_API_KEY → OpenRouterClient
    5. OPENAI_API_KEY → OpenAIClient
    6. Neither → None (system uses rule-based fallbacks)

    Returns:
        LLMClient instance, or None if no API keys found.
    """
    # Check for model override (env var or .env file)
    model_override = os.environ.get("MNEMOS_MODEL", "").strip()
    if not model_override:
        model_override = _load_env_key("MNEMOS_MODEL")

    # Allow forcing a specific provider
    forced = os.environ.get("MNEMOS_LLM_PROVIDER", "").lower()
    if not forced:
        forced = _load_env_key("MNEMOS_LLM_PROVIDER").lower()

    if forced == "ollama":
        ollama_host = (
            os.environ.get("OLLAMA_HOST", "").strip()
            or _load_env_key("OLLAMA_HOST")
            or "http://localhost:11434"
        )
        return OllamaClient(
            model=model_override or os.environ.get("OLLAMA_MODEL", "gemma4:31b"),
            base_url=ollama_host,
        )
    elif forced == "openai":
        key = _load_env_key("OPENAI_API_KEY")
        if key:
            return OpenAIClient(api_key=key, model=model_override or "gpt-4o-mini")
    elif forced == "openrouter":
        key = _load_env_key("OPENROUTER_API_KEY")
        if not key:
            key = _load_openclaw_openrouter_key()
        if key:
            return OpenRouterClient(
                api_key=key,
                model=model_override or "anthropic/claude-sonnet-4-5",
            )
    # forced == "anthropic" or empty string → fall through to auto-detect

    # Auto-detect: check Ollama first (local-first, no API key needed)
    ollama_host = (
        os.environ.get("OLLAMA_HOST", "").strip()
        or _load_env_key("OLLAMA_HOST")
        or "http://localhost:11434"
    )
    if _check_ollama_available(ollama_host):
        return OllamaClient(
            model=model_override or os.environ.get("OLLAMA_MODEL", "gemma4:31b"),
            base_url=ollama_host,
        )

    anthropic_key = _load_env_key("ANTHROPIC_API_KEY")
    if anthropic_key:
        try:
            import anthropic  # noqa: F401
            return AnthropicClient(api_key=anthropic_key)
        except ImportError:
            pass

    openrouter_key = _load_env_key("OPENROUTER_API_KEY")
    if openrouter_key:
        return OpenRouterClient(api_key=openrouter_key)

    openai_key = _load_env_key("OPENAI_API_KEY")
    if openai_key:
        return OpenAIClient(api_key=openai_key, model="gpt-4o-mini")

    return None


class OllamaClient:
    """LLM client using a local Ollama instance.

    Ollama exposes an OpenAI-compatible API at localhost:11434/v1.
    No API key required — all data stays on-device.

    Env vars:
        OLLAMA_HOST: Override base URL (default: http://localhost:11434)
        OLLAMA_MODEL: Override model (default: gemma4:31b)
    """

    def __init__(
        self,
        model: str = "gemma4:31b",
        base_url: str | None = None,
        max_tokens: int = 2000,
    ) -> None:
        self._model = model or os.environ.get("OLLAMA_MODEL", "gemma4:31b")
        self._base_url = (
            base_url
            or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        ).rstrip("/")
        self._max_tokens = max_tokens

    def _call(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> str:
        """Make an OpenAI-compatible chat completion call to Ollama."""
        import json
        import urllib.request

        body = json.dumps({
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens or self._max_tokens,
            "stream": False,
        }).encode()

        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        # Ollama on local hardware can be slow for large models — generous timeout
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]

    def complete(self, prompt: str) -> str:
        """Send a prompt to Ollama and return the response text."""
        return self._call([{"role": "user", "content": prompt}])

    def structured_complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> str:
        """Send a system+user prompt with temperature control."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return self._call(messages, temperature=temperature, max_tokens=max_tokens)


class OpenAIClient:
    """LLM client using the OpenAI API directly.

    Requires: pip install httpx
    Env var: OPENAI_API_KEY
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        max_tokens: int = 500,
    ) -> None:
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._model = model
        self._max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        """Send a prompt via OpenAI and return the response text."""
        import httpx

        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._model,
                "max_tokens": self._max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60.0,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def structured_complete(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> str:
        """Send a system+user prompt with temperature control."""
        import httpx

        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=60.0,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
