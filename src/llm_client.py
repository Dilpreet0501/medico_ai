"""Unified OpenAI-compatible LLM client for Gemini, Groq, OpenAI, Ollama, and offline dummy mode."""

import time
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel

from src.config import settings

# Official OpenAI-compatible base URLs per provider (None uses OpenAI's default endpoint)
_PROVIDER_BASE_URLS: dict[str, str | None] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "openai": None,
}

# Instant failover chain when a Gemini model returns 503 or stalls
_GEMINI_FALLBACK_MODELS: dict[str, str] = {
    "gemini-3.1-flash-lite": "gemini-3.5-flash-lite",
    "gemini-3.5-flash-lite": "gemini-flash-lite-latest",
}

# Approximate USD cost per 1M tokens: (input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-flash-lite-latest": (0.10, 0.40),
    "gemini-3.5-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-oss-120b": (0.15, 0.75),
    "gpt-oss-20b": (0.075, 0.30),
    "qwen3.8-27b": (0.20, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class LLMResponse(BaseModel):
    """Structured LLM completion output with token and cost telemetry."""

    text: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost from token usage and known per-1M pricing."""
    key = model.split("/")[-1].lower()
    pricing = MODEL_PRICING_PER_1M.get(key)
    if pricing is None:
        return 0.0
    in_rate, out_rate = pricing
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)


class LLMClient:
    """Single OpenAI-SDK client routing across Gemini, Groq, OpenAI, Ollama, and dummy mode."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        base_url: str | None = None,
        max_retries: int = 1,
    ) -> None:
        self.provider = (provider or settings.llm_provider).lower().strip()
        self.model = model or settings.llm_model
        self.timeout = timeout if timeout is not None else settings.llm_timeout_seconds
        self.base_url = base_url if base_url is not None else settings.llm_base_url
        self.max_retries = max_retries

    def _resolve_client_config(self) -> tuple[str, str | None]:
        """Resolve `(api_key, base_url)` for the configured provider."""
        override_url = self.base_url.strip() or None

        if self.provider == "gemini":
            if not settings.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Add it to .env or set LLM_PROVIDER=dummy."
                )
            return settings.gemini_api_key, override_url or _PROVIDER_BASE_URLS["gemini"]

        if self.provider == "openai":
            if not settings.openai_api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Add it to .env or set LLM_PROVIDER=dummy."
                )
            return settings.openai_api_key, override_url or _PROVIDER_BASE_URLS["openai"]

        if self.provider == "groq":
            if not settings.groq_api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Add it to .env or set LLM_PROVIDER=dummy."
                )
            return settings.groq_api_key, override_url or _PROVIDER_BASE_URLS["groq"]

        if self.provider == "ollama":
            ollama_v1 = f"{settings.ollama_base_url.rstrip('/')}/v1"
            return "ollama", override_url or ollama_v1

        if override_url:
            fallback_key = (
                settings.openai_api_key
                or settings.gemini_api_key
                or settings.groq_api_key
                or "custom-key"
            )
            return fallback_key, override_url

        raise ValueError(
            f"Unsupported LLM provider '{self.provider}'. "
            "Choose one of: dummy, gemini, openai, groq, ollama (or set LLM_BASE_URL)."
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        """Return only the text response for clean caller ergonomics."""
        return self.generate_with_metrics(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_mode=json_mode,
            temperature=temperature,
        ).text

    def generate_with_metrics(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Call the configured OpenAI-compatible provider (or dummy mode) with token/cost telemetry."""
        t0 = time.perf_counter()

        if self.provider == "dummy":
            if json_mode:
                text = '{"results": []}'
            else:
                preview = user_prompt.strip().splitlines()[0][:120] if user_prompt.strip() else ""
                text = (
                    "[DUMMY LLM RESPONSE] External API calls are disabled (`LLM_PROVIDER=dummy`). "
                    f"Prompt received: {preview}"
                )
            return LLMResponse(
                text=text,
                model="dummy",
                provider="dummy",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        api_key, base_url = self._resolve_client_config()
        request_kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        resp, used_model = self._create_completion_with_failover(
            api_key=api_key,
            base_url=base_url,
            request_kwargs=request_kwargs,
        )
        return self._build_llm_response(resp, used_model=used_model, t0=t0)

    def _gemini_model_chain(self, primary_model: str) -> list[str]:
        """Return ordered unique fallback model chain starting at `primary_model`."""
        chain: list[str] = [primary_model]
        cur = primary_model
        while cur in _GEMINI_FALLBACK_MODELS:
            nxt = _GEMINI_FALLBACK_MODELS[cur]
            if nxt in chain:
                break
            chain.append(nxt)
            cur = nxt
        return chain

    def _create_completion_with_failover(
        self,
        api_key: str,
        base_url: str | None,
        request_kwargs: dict[str, object],
    ) -> tuple[object, str]:
        """Run chat completion with multi-hop Gemini failover and bounded retries."""
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout,
            max_retries=0,
        )
        current_model = str(request_kwargs["model"])

        if self.provider == "gemini":
            model_chain = self._gemini_model_chain(current_model)
            rounds = max(1, self.max_retries + 1)
            last_exc: Exception | None = None
            for round_idx in range(rounds):
                for candidate_model in model_chain:
                    attempt_kwargs = dict(request_kwargs)
                    attempt_kwargs["model"] = candidate_model
                    try:
                        resp = client.chat.completions.create(**attempt_kwargs)
                        return resp, candidate_model
                    except (
                        APITimeoutError,
                        APIConnectionError,
                        InternalServerError,
                        RateLimitError,
                    ) as exc:
                        last_exc = exc
                        continue
                if round_idx + 1 < rounds:
                    time.sleep(1.5)
            assert last_exc is not None
            raise last_exc

        attempts = 0
        while True:
            try:
                resp = client.chat.completions.create(**request_kwargs)
                return resp, current_model
            except (APITimeoutError, APIConnectionError, InternalServerError):
                if attempts < self.max_retries:
                    attempts += 1
                    time.sleep(1.0)
                    continue
                raise
            except RateLimitError:
                if attempts < self.max_retries:
                    attempts += 1
                    time.sleep(2.0)
                    continue
                raise

    def _build_llm_response(self, resp: object, used_model: str, t0: float) -> LLMResponse:
        """Normalize OpenAI SDK response payload into an LLMResponse with token/cost metrics."""
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = resp.choices[0].message.content or ""  # type: ignore[attr-defined]
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
        cost_usd = _estimate_cost(used_model, prompt_tokens, completion_tokens)

        return LLMResponse(
            text=text,
            model=used_model,
            provider=self.provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )

    def supports_vision(self) -> bool:
        """Return True if the configured provider/model supports multimodal image inputs."""
        if self.provider == "dummy":
            return False
        if self.provider in ("gemini", "openai"):
            return True
        low_model = self.model.lower()
        if self.provider == "groq":
            return "vision" in low_model or "llama-4" in low_model
        if self.provider == "ollama":
            return any(tag in low_model for tag in ("vl", "vision", "llava", "minicpm", "gemma3"))
        return False

    def generate_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        image_b64_list: list[str],
        mime_type: str = "image/jpeg",
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        """Return only the text response for a multimodal vision prompt."""
        return self.generate_vision_with_metrics(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_b64_list=image_b64_list,
            mime_type=mime_type,
            json_mode=json_mode,
            temperature=temperature,
        ).text

    def generate_vision_with_metrics(
        self,
        system_prompt: str,
        user_prompt: str,
        image_b64_list: list[str],
        mime_type: str = "image/jpeg",
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Call a multimodal OpenAI-compatible vision model with base64 page images."""
        t0 = time.perf_counter()

        if self.provider == "dummy":
            text = '{"results": []}' if json_mode else "[DUMMY VISION RESPONSE]"
            return LLMResponse(
                text=text,
                model="dummy",
                provider="dummy",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if not image_b64_list:
            raise ValueError("generate_vision_with_metrics requires at least one image.")

        api_key, base_url = self._resolve_client_config()

        user_content: list[dict[str, object]] = [{"type": "text", "text": user_prompt}]
        for b64 in image_b64_list:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                }
            )

        request_kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
        }
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        resp, used_model = self._create_completion_with_failover(
            api_key=api_key,
            base_url=base_url,
            request_kwargs=request_kwargs,
        )
        return self._build_llm_response(resp, used_model=used_model, t0=t0)
