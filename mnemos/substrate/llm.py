"""
llm.py — Shared LLM calling utility for the Mnemos substrate.

Single source of truth for API key resolution and model calls.
Reads configuration from SubstrateConfig or environment variables.
"""

import json
import os
import time
from pathlib import Path
from typing import Optional


def _check_ollama() -> tuple[str, str]:
    """Check if Ollama is running locally. Returns (base_url, model) or ("", "")."""
    base_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        req = urllib.request.Request(f"{base_url}/api/tags")
        with urllib.request.urlopen(req, timeout=3):
            model = os.environ.get("OLLAMA_MODEL", "gemma4:31b")
            return base_url, model
    except Exception:
        return "", ""


def get_api_key() -> tuple[str, str]:
    """Find API key from environment. Returns (key, provider).

    Checks in order:
    1. MNEMOS_LLM_PROVIDER=ollama → check Ollama is running
    2. OPENROUTER_API_KEY → openrouter
    3. ANTHROPIC_API_KEY → anthropic
    4. Config files → openrouter
    5. Ollama auto-detect (local-first fallback)
    """
    # Forced provider check
    forced = os.environ.get("MNEMOS_LLM_PROVIDER", "").lower().strip()
    if forced == "ollama":
        base_url, model = _check_ollama()
        if base_url:
            return f"ollama:{base_url}:{model}", "ollama"
        print("  Warning: MNEMOS_LLM_PROVIDER=ollama but Ollama not responding")
        return "", ""

    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key, "openrouter"

    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key, "anthropic"

    # Check common config file locations
    for config_path in [
        Path.home() / ".openclaw" / "openclaw.json",
        Path.home() / ".openclaw" / "config.json",
        Path.home() / ".mnemos" / "config.json",
    ]:
        if config_path.exists():
            try:
                with open(config_path) as f:
                    cfg = json.load(f)
                key = cfg.get("openRouterApiKey", "")
                if not key:
                    key = (cfg.get("tools", {}).get("web", {})
                           .get("search", {}).get("perplexity", {})
                           .get("apiKey", ""))
                if key:
                    return key, "openrouter"
            except Exception:
                pass

    # Auto-detect: try Ollama as local-first fallback before giving up
    base_url, model = _check_ollama()
    if base_url:
        return f"ollama:{base_url}:{model}", "ollama"

    return "", ""


MODEL_MAP = {
    "flash": "google/gemini-2.5-flash",
    "flash-lite": "google/gemini-2.5-flash-lite",
    "gemini-pro": "google/gemini-3.1-pro-preview",
    "deepseek": "deepseek/deepseek-v3.2",
    "minimax": "minimax/minimax-m2.5",
    "haiku": "anthropic/claude-haiku-4-5",
    "sonnet": "anthropic/claude-sonnet-4-6",
    "opus": "anthropic/claude-opus-4-6",
    "kimi": "moonshotai/kimi-k2.5",
}


def _call_ollama(
    base_url: str,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
) -> str:
    """Make an OpenAI-compatible call to a local Ollama instance."""
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode()

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    # Local models on M3 Ultra can take a while for large prompts
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"].strip()


def call_llm(prompt: str, system: str = "", temperature: float = 0.3,
             model_key: str = "extraction", max_tokens: int = 4000,
             retries: int = 2, models: dict | None = None) -> Optional[str]:
    """Call LLM with retry and fallback. Supports Ollama (local) and OpenRouter.

    Args:
        prompt: User prompt text.
        system: System prompt text.
        temperature: Sampling temperature.
        model_key: Key into the models dict (e.g. "extraction", "creative_association").
        max_tokens: Maximum response tokens.
        retries: Number of retry attempts.
        models: Model alias mapping (model_key -> alias). If None, uses "flash" default.

    Returns:
        Response text or None on failure.
    """
    key, provider = get_api_key()
    if not key:
        print("  Warning: No API key/provider found for substrate LLM calls")
        return None

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    # Ollama: local-first path — no model map, use the model directly
    if provider == "ollama":
        # key format: "ollama:{base_url}:{model}"
        _, base_url, ollama_model = key.split(":", 2)
        for attempt in range(retries + 1):
            if attempt > 0:
                wait = 2 ** (attempt - 1)
                print(f"  Attempt {attempt + 1}/{retries + 1}: retrying in {wait}s...")
                time.sleep(wait)
            try:
                return _call_ollama(
                    base_url, ollama_model, messages, temperature, max_tokens
                )
            except Exception as e:
                if attempt < retries:
                    print(f"  Ollama call failed (attempt {attempt + 1}): {e}")
                    continue
                print(f"  Ollama call failed after {retries + 1} attempts: {e}")
                return None

    # OpenRouter path (original behavior)
    models = models or {}
    model_alias = models.get(model_key, "flash")
    model = MODEL_MAP.get(model_alias, model_alias)
    fallback_model = MODEL_MAP.get("flash", "google/gemini-2.5-flash")

    for attempt in range(retries + 1):
        current_model = model if attempt < retries else fallback_model
        if attempt > 0:
            wait = 2 ** (attempt - 1)
            if current_model != model:
                print(f"  Attempt {attempt + 1}/{retries + 1}: falling back to {current_model}")
            else:
                print(f"  Attempt {attempt + 1}/{retries + 1}: retrying in {wait}s...")
            time.sleep(wait)

        body = json.dumps({
            "model": current_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode()

        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt < retries:
                print(f"  LLM call failed (attempt {attempt + 1}): {e}")
                continue
            print(f"  LLM call failed after {retries + 1} attempts: {e}")
            return None


def load_prompt(name: str) -> str:
    """Load a prompt template from the substrate prompts directory."""
    prompts_dir = Path(__file__).resolve().parent / "prompts"
    prompt_path = prompts_dir / name
    if prompt_path.exists():
        return prompt_path.read_text()
    return ""
