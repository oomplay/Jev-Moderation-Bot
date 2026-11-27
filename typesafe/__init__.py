"""OpenAI-compatible Chat Completions adapter module with Multi-Provider Fallback.

Provides AsyncTypeSafe, Choice, and Noul classes designed for asynchronous
evaluation against OpenAI-compatible Chat Completions API (such as custom moderation endpoints).

Supports fallback across up to 3 providers with in-memory cooldown tracking.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Union

import httpx

import config

logger = logging.getLogger("typesafe")


class TypeSafeError(Exception):
    """Base exception for TypeSafe API errors."""
    pass


class TypeSafeAPIError(TypeSafeError):
    """An unsuccessful HTTP response with status code."""
    def __init__(
        self,
        status: int = 0,
        body: Any = None,
        headers: Any = None,
        message: Optional[str] = None,
        endpoint: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        msg = message or f"HTTP status {status}"
        super().__init__(msg, *args)
        self.status = status
        self.body = body
        self.headers = headers
        self.endpoint = endpoint


class TypeSafeRateLimitError(TypeSafeAPIError):
    def __init__(
        self,
        status: int = 429,
        body: Any = None,
        headers: Any = None,
        message: Optional[str] = None,
        endpoint: Optional[str] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(status, body, headers, message, endpoint, *args, **kwargs)
        self.retry_after_ms: Optional[float] = None
        if headers and hasattr(headers, "get"):
            retry_header = headers.get("retry-after")
            if retry_header:
                try:
                    self.retry_after_ms = float(retry_header) * 1000.0
                except (ValueError, TypeError):
                    pass


class TypeSafeAuthenticationError(TypeSafeAPIError):
    pass


class TypeSafeBadRequestError(TypeSafeAPIError):
    pass


class TypeSafePermissionDeniedError(TypeSafeAPIError):
    pass


class TypeSafeNotFoundError(TypeSafeAPIError):
    pass


class TypeSafeUnprocessableEntityError(TypeSafeAPIError):
    pass


class TypeSafeInternalServerError(TypeSafeAPIError):
    pass


class TypeSafeAPIConnectionError(TypeSafeError):
    pass


class TypeSafeAPITimeoutError(TypeSafeAPIConnectionError):
    pass


@dataclass
class Choice:
    """Represents a discrete choice question for the moderation engine."""
    id: str
    options: List[str] = field(default_factory=list)
    description: str = ""
    criteria: Optional[Mapping[str, Any]] = None


@dataclass
class Noul:
    """Represents a yes/no probability evaluation question for the moderation engine."""
    id: str
    description: str = ""
    criteria: Optional[Mapping[str, Any]] = None


@dataclass
class ProviderConfig:
    """Configuration for a single OpenAI-compatible API provider (for multi-provider fallback)."""

    name: str
    base_url: str
    api_key: str
    model: str
    timeout: float


class QuestionResult:
    """Encapsulates the answer and confidence metrics for a single evaluated question."""

    def __init__(
        self,
        question_id: str,
        question_type: str,
        raw_data: Mapping[str, Any],
    ) -> None:
        self.id = question_id
        self.type = question_type
        self.raw_data = dict(raw_data)

        # Choice attributes
        self.choice: Optional[str] = raw_data.get("choice")
        self.confidence: float = float(raw_data.get("confidence", 0.0))
        self.probabilities: Dict[str, float] = {
            k: float(v) for k, v in raw_data.get("probabilities", {}).items()
        }

        # Noul attributes
        self.noul: float = float(raw_data.get("noul", 0.0))

        # If it's a Noul question and confidence isn't set, assign noul probability
        if self.type == "noul" and "confidence" not in raw_data:
            self.confidence = self.noul

    def __getitem__(self, item: str) -> Any:
        return self.raw_data.get(item)

    def get(self, item: str, default: Any = None) -> Any:
        return self.raw_data.get(item, default)

    def __repr__(self) -> str:
        if self.type == "choice":
            return (
                f"QuestionResult(id='{self.id}', type='choice', "
                f"choice='{self.choice}', confidence={self.confidence:.3f})"
            )
        return (
            f"QuestionResult(id='{self.id}', type='noul', "
            f"noul={self.noul:.3f})"
        )


class TypeSafeEvaluationResponse:
    """Encapsulates the full evaluation response from the moderation engine."""

    def __init__(
        self,
        model: str,
        questions: Dict[str, QuestionResult],
        usage: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.questions = questions
        self.answers = questions  # Alias for compatibility
        self.usage = usage or {}

    @property
    def choices(self) -> Dict[str, QuestionResult]:
        return {k: v for k, v in self.questions.items() if v.type == "choice"}

    @property
    def nouls(self) -> Dict[str, QuestionResult]:
        return {k: v for k, v in self.questions.items() if v.type == "noul"}

    def __getitem__(self, item: str) -> QuestionResult:
        return self.questions[item]

    def __repr__(self) -> str:
        return (
            f"TypeSafeEvaluationResponse(model='{self.model}', "
            f"questions={list(self.questions.keys())})"
        )


class AsyncTypeSafe:
    """Asynchronous client for interacting with OpenAI-compatible Chat Completions API.

    Supports multi-provider fallback: if the primary provider fails with a
    retryable error (timeout, connection error, HTTP 429, HTTP 5xx, or JSON
    parse failure), the client automatically tries the next configured provider.
    """

    # Providers that return 429 or 5xx are cooled down for this many seconds
    # unless a Retry-After header specifies a longer duration.
    DEFAULT_COOLDOWN_SECONDS = 60.0

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 10.0,
        providers: Optional[List[ProviderConfig]] = None,
    ) -> None:
        # Backward-compatible single-provider fields
        self.api_key = api_key or os.environ.get("CUSTOM_API_KEY", "") or os.environ.get("TYPESAFE_API_KEY", "")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

        # Multi-provider fallback list
        if providers is not None:
            self.providers: List[ProviderConfig] = providers
        else:
            # Build a single-provider list from legacy parameters for backward compatibility
            self.providers = [
                ProviderConfig(
                    name="primary",
                    base_url=self.base_url,
                    api_key=self.api_key,
                    model=self.model,
                    timeout=self.timeout,
                )
            ]

        # In-memory cooldown tracking: provider name -> timestamp when cooldown expires
        self._provider_cooldown_until: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Cooldown helpers
    # ------------------------------------------------------------------

    def _is_provider_cooled_down(self, provider: ProviderConfig) -> bool:
        """Return True if the provider is NOT in cooldown (available to use)."""
        until = self._provider_cooldown_until.get(provider.name, 0.0)
        return time.monotonic() >= until

    def _put_provider_on_cooldown(
        self, provider: ProviderConfig, retry_after_seconds: Optional[float] = None
    ) -> None:
        """Mark a provider as cooled down for retry_after_seconds (or default 60s)."""
        cooldown_seconds = retry_after_seconds if retry_after_seconds is not None else self.DEFAULT_COOLDOWN_SECONDS
        self._provider_cooldown_until[provider.name] = time.monotonic() + cooldown_seconds
        logger.warning(
            "Provider '%s' placed on cooldown for %.0f seconds (retry_after=%s)",
            provider.name,
            cooldown_seconds,
            retry_after_seconds,
        )

    def _all_providers_on_cooldown(self) -> bool:
        """Return True if every configured provider is currently in cooldown."""
        if not self.providers:
            return True
        return all(not self._is_provider_cooled_down(p) for p in self.providers)

    def _get_next_available_provider(
        self, start_index: int, last_exception: Optional[Exception]
    ) -> Optional[tuple[int, ProviderConfig, Optional[Exception]]]:
        """Find the next provider not in cooldown, starting from start_index.

        Returns (index, provider, last_exception) or None if all are on cooldown.
        If all are on cooldown, we still return the first provider so the caller
        can attempt it (fail-open behavior).
        """
        n = len(self.providers)
        if n == 0:
            return None

        # Try to find a non-cooled provider starting from start_index
        for offset in range(n):
            idx = (start_index + offset) % n
            provider = self.providers[idx]
            if self._is_provider_cooled_down(provider):
                return idx, provider, last_exception

        # All providers are on cooldown — attempt the first one anyway (fail-open)
        return 0, self.providers[0], last_exception

    # ------------------------------------------------------------------
    # Core evaluate with multi-provider fallback
    # ------------------------------------------------------------------

    async def evaluate(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: List[Union[Choice, Noul]],
        model: Optional[str] = None,
    ) -> TypeSafeEvaluationResponse:
        """Evaluate a state string or structured object against a list of questions.

        Tries providers in order. On retryable errors (timeout, connection error,
        HTTP 429, HTTP 5xx, JSON parse failure), logs a warning and moves to the
        next provider. If all providers fail, raises the last exception so the
        bot's fail-open logic can handle it.

        Args:
            state: Text content to evaluate (may include OCR-extracted text from images).
            questions: List of Choice or Noul questions.
            model: Optional model override.
        """
        target_model = model or self.model

        # Build system prompt and messages once (same for all providers)
        system_prompt = self._build_system_prompt(state, questions)

        # Build text-only user content
        user_content = state if isinstance(state, str) else str(state)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        last_exception: Optional[Exception] = None

        # Build the ordered list of providers to try.
        # If all providers are on cooldown, still include all of them (fail-open).
        available = [p for p in self.providers if self._is_provider_cooled_down(p)]
        if not available:
            available = list(self.providers)

        tried_names: set = set()

        for provider in available:
            if provider.name in tried_names:
                continue
            tried_names.add(provider.name)

            url = self._build_chat_completions_url_for(provider)
            headers: Dict[str, str] = {"Content-Type": "application/json"}
            if provider.api_key:
                headers["Authorization"] = f"Bearer {provider.api_key}"

            payload: Dict[str, Any] = {
                "model": provider.model or target_model,
                "messages": messages,
                "temperature": 0.1,
            }

            try:
                async with httpx.AsyncClient(timeout=provider.timeout) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                    status_code = getattr(resp, "status_code", 200)

                    # Retryable HTTP errors -> cooldown and try next provider
                    if isinstance(status_code, int) and status_code >= 400:
                        retry_after = self._extract_retry_after(resp)
                        exc = self._build_http_error(resp, url)
                        self._put_provider_on_cooldown(provider, retry_after)
                        last_exception = exc

                        # Non-retryable auth errors (401, 403) should not fall back
                        if status_code in (401, 403):
                            raise exc

                        # Continue to next provider
                        continue

                    if hasattr(resp, "raise_for_status") and callable(resp.raise_for_status):
                        resp.raise_for_status()

                    data = resp.json()
                    if hasattr(data, "__await__"):
                        data = await data

                # Success — parse and return
                return self._build_evaluation_response(
                    data, provider.model or target_model, questions
                )

            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
                logger.warning("Provider '%s' connection/timeout error: %s", provider.name, exc)
                self._put_provider_on_cooldown(provider)
                last_exception = exc
                continue

            except TypeSafeRateLimitError as exc:
                # 429 already handled above, but catch here too for safety
                self._put_provider_on_cooldown(provider, exc.retry_after_ms / 1000.0 if exc.retry_after_ms else None)
                last_exception = exc
                continue

            except TypeSafeInternalServerError as exc:
                # 5xx -> cooldown and try next
                self._put_provider_on_cooldown(provider)
                last_exception = exc
                continue

            except (json.JSONDecodeError, ValueError, KeyError) as exc:
                # JSON parse failure -> treat as retryable, try next provider
                logger.warning("Provider '%s' returned unparseable response: %s", provider.name, exc)
                self._put_provider_on_cooldown(provider)
                last_exception = exc
                continue

            except TypeSafeAuthenticationError:
                # 401/403 — do NOT fall back; authentication is provider-specific
                raise

            except TypeSafeAPIError as exc:
                # Other 4xx errors — do NOT fall back
                raise

        # All providers exhausted without success -> raise last exception for fail-open
        if last_exception is not None:
            raise last_exception
        raise TypeSafeError("All providers failed without returning a usable response")

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _build_chat_completions_url_for(self, provider: ProviderConfig) -> str:
        """Build the chat/completions URL for a specific provider."""
        base = provider.base_url
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def _extract_retry_after(self, resp: Any) -> Optional[float]:
        """Extract Retry-After header value in seconds, or None."""
        headers = getattr(resp, "headers", {})
        if headers and hasattr(headers, "get"):
            retry_header = headers.get("retry-after")
            if retry_header:
                try:
                    return float(retry_header)
                except (ValueError, TypeError):
                    pass
        return None

    def _build_http_error(self, resp: Any, url: str) -> TypeSafeAPIError:
        """Map HTTP error response to structured TypeSafe exception."""
        status = int(getattr(resp, "status_code", 500))
        headers = getattr(resp, "headers", {})
        body = None
        message = ""
        try:
            raw_json = resp.json()
            if not hasattr(raw_json, "__await__"):
                body = raw_json
                if isinstance(body, dict) and "error" in body:
                    err_obj = body["error"]
                    message = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                else:
                    message = str(body)
        except Exception:
            pass

        if not message:
            message = getattr(resp, "text", "") or f"HTTP status {status}"

        if status == 401:
            return TypeSafeAuthenticationError(status, body, headers, message=message, endpoint=url)
        elif status == 429:
            return TypeSafeRateLimitError(status, body, headers, message=message, endpoint=url)
        elif status == 400:
            return TypeSafeBadRequestError(status, body, headers, message=message, endpoint=url)
        elif status == 403:
            return TypeSafePermissionDeniedError(status, body, headers, message=message, endpoint=url)
        elif status == 404:
            return TypeSafeNotFoundError(status, body, headers, message=message, endpoint=url)
        elif status == 422:
            return TypeSafeUnprocessableEntityError(status, body, headers, message=message, endpoint=url)
        elif status >= 500:
            return TypeSafeInternalServerError(status, body, headers, message=message, endpoint=url)
        else:
            return TypeSafeAPIError(status, body, headers, message=message, endpoint=url)

    def _build_evaluation_response(
        self,
        data: Dict[str, Any],
        model: str,
        questions: List[Union[Choice, Noul]],
    ) -> TypeSafeEvaluationResponse:
        """Parse OpenAI response data into TypeSafeEvaluationResponse."""
        choices_data = data.get("choices", [])
        answers_data: Dict[str, Any] = {}
        if choices_data:
            content = choices_data[0].get("message", {}).get("content", "")
            answers_data = self._parse_json_content(content)

        # Build QuestionResult objects with validation
        results: Dict[str, QuestionResult] = {}
        for q in questions:
            qid = q.id
            ans = answers_data.get(qid, {})
            if isinstance(ans, dict):
                ans["type"] = "choice" if isinstance(q, Choice) else "noul"
                # Validate choice against options
                if isinstance(q, Choice) and "choice" in ans:
                    ans["choice"] = self._validate_choice(ans["choice"], q.options)
                # Clamp probabilities
                if "probabilities" in ans and isinstance(ans["probabilities"], dict):
                    clamped_probs: Dict[str, float] = {}
                    for k, v in ans["probabilities"].items():
                        clamped_probs[k] = self._clamp_probability(v)
                    ans["probabilities"] = clamped_probs
                # Clamp noul/confidence to 0.0-1.0
                if "noul" in ans:
                    ans["noul"] = self._clamp_probability(ans["noul"])
                if "confidence" in ans:
                    ans["confidence"] = self._clamp_probability(ans["confidence"])
            results[qid] = QuestionResult(
                qid,
                "choice" if isinstance(q, Choice) else "noul",
                ans or {},
            )

        # Map usage tokens
        usage = data.get("usage", {})
        mapped_usage = {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        }

        return TypeSafeEvaluationResponse(
            model=data.get("model", model),
            questions=results,
            usage=mapped_usage,
        )

    def _build_system_prompt(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: List[Union[Choice, Noul]],
    ) -> str:
        """Build a Thai system prompt instructing the model to answer as JSON."""
        state_str = state if isinstance(state, str) else str(state)
        lines: List[str] = [
            "คุณเป็นระบบตรวจจับคำพูดไม่สุภาพและก้าวร้าว (Politeness & Mood Moderation) สำหรับเซิร์ฟเวอร์ Discord",
            "โปรดวิเคราะห์ข้อความแชทที่ให้มาทั้งภาษาไทยและภาษาอังกฤษอย่างละเอียด",
            "ให้ความสำคัญกับบริบท คำแสลง การประชดประชัน การกวนประสาท และคำพูดที่ไม่ให้เกียรติผู้อื่น",
            "หากมีส่วน 'RECENT SERVER SAFE PRECEDENTS' ให้เคารพตัวอย่างเหล่านั้นอย่างเคร่งครัด",
            "หากข้อความตรงกับบริบทตัวอย่างที่เคยกด Pardon (false flag) ให้พิจารณาว่าเป็นการพูดเล่นตามบริบท ไม่ใช่การก้าวร้าว",
            "หากข้อความมาจาก '[ข้อความที่ระบบ OCR อ่านได้จากรูปภาพ/GIF]' เป็นคำสั้นๆ โดดๆ โดยไม่มีประโยคสนทนาประกอบ ให้ระวังกรณีฟอนต์กราฟิก 3 มิติหรือแสงเงาทำให้พยัญชนะไทยที่รูปคล้ายกันเพี้ยนไป 1 ตัวอักษรจากคำหยาบคายรุนแรง (เช่น ว เพี้ยนเป็น อ ในมีมคำด่าคำเดียวโดดๆ) ให้ประเมินเจตนาของมีมนั้นเป็น IMPOLITE หรือ SEVERE_TOXIC ได้ แต่หากเป็นประโยคสนทนาปกติที่มีบริบทสุภาพชัดเจน (เช่น \"รอคอยนานแล้ว\", \"คอยแป๊บนะ\") ให้ตัดสินเป็น POLITE ตามปกติ ห้ามเหมารวม",
        ]

        lines.extend([
            "ตอบกลับเป็น JSON เท่านั้นในโครงสร้างดังนี้:",
            '{ "answers": { "question_id": { "type": "choice", "choice": "...", "confidence": 0.0, "probabilities": {...} } } }',
            "หรือสำหรับประเภท noul:",
            '{ "answers": { "question_id": { "type": "noul", "noul": 0.0 } } }',
            "",
            "คำถามที่ต้องการให้ตอบ:",
        ])

        for q in questions:
            if isinstance(q, Choice):
                opts = ", ".join(q.options)
                lines.append(f'- {q.id} (type: choice): {q.description} ตัวเลือกที่อนุญาต: [{opts}]')
            elif isinstance(q, Noul):
                lines.append(f'- {q.id} (type: noul): {q.description} (ค่าความน่าจะเป็น 0.0-1.0)')

        lines.extend([
            "",
            "ข้อความที่ต้องประเมิน:",
            state_str,
            "",
            "โปรดตอบเฉพาะ JSON object เท่านั้น ห้ามมีข้อความอื่นนอกเหนือจาก JSON",
        ])

        return "\n".join(lines)

    def _parse_json_content(self, content: str) -> Dict[str, Any]:
        """Safely parse JSON from model response, handling markdown code fences."""
        if not content:
            return {}

        cleaned = content.strip()
        # Remove ```json ... ``` or ``` ... ``` fences
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE)
        cleaned = cleaned.strip()

        # Try direct parse first
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict) and "answers" in data:
                return data["answers"]
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

        # Try to extract JSON object using brace matching
        start = cleaned.find("{")
        if start == -1:
            return {}

        depth = 0
        end = -1
        for i, ch in enumerate(cleaned[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break

        if end == -1:
            return {}

        json_str = cleaned[start:end]
        try:
            data = json.loads(json_str)
            if isinstance(data, dict) and "answers" in data:
                return data["answers"]
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

        return {}

    @staticmethod
    def _clamp_probability(value: Any) -> float:
        """Clamp a numeric value to 0.0-1.0 range."""
        try:
            f = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, f))

    @staticmethod
    def _validate_choice(choice: Any, options: List[str]) -> str:
        """Ensure choice is one of the allowed options."""
        if choice is None:
            return options[0] if options else ""
        if choice in options:
            return choice
        # Try case-insensitive match
        for opt in options:
            if str(choice).lower() == opt.lower():
                return opt
        return options[0] if options else ""


__all__ = [
    "AsyncTypeSafe",
    "Choice",
    "Noul",
    "QuestionResult",
    "ProviderConfig",
    "TypeSafeEvaluationResponse",
    "TypeSafeError",
    "TypeSafeAPIError",
    "TypeSafeRateLimitError",
    "TypeSafeAuthenticationError",
    "TypeSafeBadRequestError",
    "TypeSafePermissionDeniedError",
    "TypeSafeNotFoundError",
    "TypeSafeUnprocessableEntityError",
    "TypeSafeInternalServerError",
    "TypeSafeAPIConnectionError",
    "TypeSafeAPITimeoutError",
]
