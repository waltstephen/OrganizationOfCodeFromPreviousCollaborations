"""LLM backend: OpenAI-compatible llmproxy (LiteLLM) gateway. Every agent turn is a real chat-completion call and its
token usage is taken from the API's `usage` field.

Credentials are read at runtime from LLMPROXY_BASE_URL / LLMPROXY_API_KEY in the environment, falling back to
~/.llmproxy.env. They are never written anywhere or logged.
"""
from __future__ import annotations

import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import openai
import tiktoken

ENV_FILE = Path.home() / ".llmproxy.env"
RETRYABLE = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError)


def _credentials() -> tuple[str, str]:
    env = dict(os.environ)
    if not ("LLMPROXY_BASE_URL" in env and "LLMPROXY_API_KEY" in env) and ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip().removeprefix("export ").strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("'\""))
    missing = [k for k in ("LLMPROXY_BASE_URL", "LLMPROXY_API_KEY") if k not in env]
    if missing:
        raise RuntimeError(f"missing llmproxy credential(s) {', '.join(missing)}: set them in the environment "
                           f"or in {ENV_FILE} (see README.md)")
    return env["LLMPROXY_BASE_URL"].rstrip("/"), env["LLMPROXY_API_KEY"]


@dataclass
class Gen:
    texts: list[str]
    prompt_tokens: int
    completion_tokens: int  # summed over the n samples
    error: str | None = None  # non-retryable API refusal (e.g. content filter); texts are then empty


class ChatLLM:
    def __init__(self, model: str, concurrency: int = 16, max_retries: int = 8):
        base, key = _credentials()
        self.client = openai.OpenAI(base_url=f"{base}/v1", api_key=key, max_retries=0, timeout=180)
        self.model, self.concurrency, self.max_retries = model, concurrency, max_retries
        self.enc = tiktoken.encoding_for_model(model)
        self.calls = 0
        self.errors = 0

    def n_tokens(self, text: str) -> int:
        """Message length L(m) in the backbone's tokens (the unit of the communication budget)."""
        return len(self.enc.encode(text, disallowed_special=()))

    def _one(self, conv: list[dict], temperature: float, max_tokens: int, n: int, seed: int | None) -> Gen:
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.chat.completions.create(model=self.model, messages=conv, temperature=temperature,
                                                        max_tokens=max_tokens, n=n, seed=seed)
                texts = [(c.message.content or "") for c in r.choices]
                return Gen(texts, r.usage.prompt_tokens, r.usage.completion_tokens)
            except RETRYABLE as e:
                if attempt == self.max_retries:
                    raise
                wait = min(60.0, 2.0 ** attempt) * (0.5 + random.random())
                print(f"[llm] retry {attempt + 1} after {type(e).__name__}; sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
            except openai.BadRequestError as e:  # e.g. provider content filter: record, do not fabricate output
                self.errors += 1
                return Gen([""] * n, 0, 0, error=str(e)[:300])
        raise RuntimeError("unreachable")

    def chat(self, convs: list[list[dict]], *, temperature: float, max_tokens: int, n: int = 1,
             seeds: list[int] | None = None) -> list[Gen]:
        """Concurrent chat completions, results in input order. Prompt tokens are billed once per request."""
        if not convs:
            return []
        seeds = seeds or [None] * len(convs)
        with ThreadPoolExecutor(self.concurrency) as ex:
            out = list(ex.map(lambda k: self._one(convs[k], temperature, max_tokens, n, seeds[k]), range(len(convs))))
        self.calls += len(convs)
        return out
