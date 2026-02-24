"""LLM client — OpenAI-compatible API wrapper."""

import os

from openai import OpenAI


class LLMClient:
    """Thin wrapper around OpenAI-compatible chat completion API."""

    # Models that require max_completion_tokens instead of max_tokens
    _NEW_PARAM_MODELS = {"gpt-5", "gpt-5.1", "gpt-5.2", "o1", "o3", "o4"}

    def __init__(self, base_url: str, model: str, api_key: str,
                 max_tokens: int = 4096, temperature: float = 0.1):
        # Resolve env var references like "$OPENAI_API_KEY"
        if api_key.startswith("$"):
            api_key = os.environ.get(api_key[1:], "")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = OpenAI(base_url=base_url, api_key=api_key or "dummy")

    def _uses_new_param(self) -> bool:
        """Check if the model uses max_completion_tokens instead of max_tokens."""
        return any(self.model.startswith(prefix) for prefix in self._NEW_PARAM_MODELS)

    def chat(self, messages: list[dict]) -> str:
        """Send messages and return assistant response text."""
        kwargs = {"model": self.model, "messages": messages}
        if self._uses_new_param():
            kwargs["max_completion_tokens"] = self.max_tokens
        else:
            kwargs["max_tokens"] = self.max_tokens
            kwargs["temperature"] = self.temperature
        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""

    def complete(self, prompt: str) -> str:
        """Simple single-prompt completion (wraps in user message)."""
        return self.chat([{"role": "user", "content": prompt}])
