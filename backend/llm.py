import base64
import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from prompt_schema import (
    IMAGE_USER_PROMPT,
    SYSTEM_PROMPT,
    AnalyzeResponse,
    LLMOutput,
    build_user_prompt,
)


class LLMError(Exception):
    """Raised when both primary (with retry) and fallback LLM calls fail."""


@dataclass(frozen=True)
class ProviderConfig:
    api_url: str
    api_key: str
    model: str


def _is_mock_mode() -> bool:
    return os.getenv("MOCK_MODE", "false").strip().lower() in {"1", "true", "yes"}


def _get_timeout() -> float:
    raw = os.getenv("LLM_TIMEOUT_SECONDS", "15").strip()
    try:
        timeout = float(raw)
        return timeout if timeout > 0 else 15.0
    except ValueError:
        return 15.0


def _load_provider(prefix: str, vision: bool = False) -> ProviderConfig:
    model_key = f"{prefix}_VISION_MODEL" if vision else f"{prefix}_MODEL"
    return ProviderConfig(
        api_url=os.getenv(f"{prefix}_API_URL", "").strip(),
        api_key=os.getenv(f"{prefix}_API_KEY", "").strip(),
        model=os.getenv(model_key, "").strip(),
    )


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return text


async def _call_provider(
    provider: ProviderConfig,
    user_content: str | list[dict[str, Any]],
    timeout: float,
) -> LLMOutput:
    if not provider.api_url or not provider.api_key or not provider.model:
        raise LLMError("Provider URL, API key, or model is not configured")

    parsed_url = urlparse(provider.api_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise LLMError("Malformed provider API URL")

    headers = {
        "Authorization": f"Bearer {provider.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": provider.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
    }

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(provider.api_url, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
    except httpx.TimeoutException as exc:
        raise LLMError(f"Timed out after {timeout}s") from exc
    except httpx.HTTPStatusError as exc:
        raise LLMError(f"HTTP {exc.response.status_code}") from exc
    except (httpx.RequestError, httpx.InvalidURL, ValueError) as exc:
        raise LLMError(f"Request failed: {exc}") from exc

    try:
        if not isinstance(body, dict):
            raise LLMError("Empty or invalid LLM response body")
        content = body["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Empty LLM response")
        parsed = json.loads(_strip_code_fences(content))
        return LLMOutput.model_validate(parsed)
    except LLMError:
        raise
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError, ValidationError) as exc:
        raise LLMError(f"Invalid LLM JSON output: {exc}") from exc


async def _run_with_fallback(
    user_content: str | list[dict[str, Any]],
    vision: bool = False,
) -> AnalyzeResponse:
    timeout = _get_timeout()
    primary = _load_provider("PRIMARY", vision=vision)
    fallback = _load_provider("FALLBACK", vision=vision)

    primary_error: LLMError | None = None
    for _ in range(2):  # Initial attempt + 1 retry
        try:
            result = await _call_provider(primary, user_content, timeout)
            return AnalyzeResponse(summary=result.summary, items=result.items, source="primary")
        except LLMError as exc:
            primary_error = exc

    try:
        result = await _call_provider(fallback, user_content, timeout)
        return AnalyzeResponse(summary=result.summary, items=result.items, source="fallback")
    except LLMError as fallback_error:
        raise LLMError(
            f"Primary provider failed after 1 retry ({primary_error}); "
            f"fallback provider failed ({fallback_error})"
        ) from fallback_error


async def analyze_text(text: str) -> AnalyzeResponse:
    """Analyze text via mock mode or primary (1 retry) -> fallback LLM wrapper."""
    if _is_mock_mode():
        return AnalyzeResponse(
            summary="Mock analysis completed without calling an external LLM.",
            items=[
                f"Input length: {len(text)} characters",
                "Set MOCK_MODE=false in backend/.env to use live LLM providers",
            ],
            source="mock",
        )

    return await _run_with_fallback(build_user_prompt(text), vision=False)


async def analyze_image(image_bytes: bytes, mime_type: str) -> AnalyzeResponse:
    """Analyze an image via mock mode or primary (1 retry) -> fallback vision model."""
    if _is_mock_mode():
        return AnalyzeResponse(
            summary="Mock image analysis completed without calling an external LLM.",
            items=[
                f"Image type: {mime_type} ({len(image_bytes)} bytes)",
                "Set MOCK_MODE=false in backend/.env to use live LLM providers",
            ],
            source="mock",
        )

    encoded = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{encoded}"
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": IMAGE_USER_PROMPT},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]
    return await _run_with_fallback(user_content, vision=True)
