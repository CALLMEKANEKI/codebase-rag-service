from __future__ import annotations

import math
import os
import threading
import time
from typing import Any

import httpx

from rag.retrieval.dense import RetrievedChunk


class OpenRouterReranker:
    """OpenRouter rerank adapter implementing the Eval Runner reranker contract."""

    provider = "openrouter"

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 60.0,
        total_timeout: float | None = None,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("OpenRouter reranker model must not be empty")
        if (
            not math.isfinite(timeout)
            or timeout <= 0
            or (
                total_timeout is not None
                and (not math.isfinite(total_timeout) or total_timeout <= 0)
            )
            or max_retries < 0
        ):
            raise ValueError("timeout and retries are invalid")
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required for OpenRouter reranking"
            )
        self.model_name = model_name
        self._timeout = timeout
        self._total_timeout = total_timeout
        self._max_retries = max_retries
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )
        self._owns_client = client is None
        self._usage = {"requests": 0, "total_tokens": 0, "search_units": 0}
        self._usage_lock = threading.Lock()

    @property
    def usage(self) -> dict[str, int]:
        with self._usage_lock:
            return dict(self._usage)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        deadline = (
            time.monotonic() + self._total_timeout
            if self._total_timeout is not None
            else None
        )

        for attempt in range(self._max_retries + 1):
            timeout = self._timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("OpenRouter rerank exceeded its time budget")
                timeout = min(timeout, remaining)
            try:
                response = self._client.post(
                    "rerank",
                    json=payload,
                    timeout=timeout,
                )
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("OpenRouter rerank exceeded its time budget")

                # Retry transient errors: timeout, rate limit, server error.
                if response.status_code in (408, 429) or response.status_code >= 500:
                    response.raise_for_status()

                # Other errors (e.g. 400, 402, 403) fail without retry.
                response.raise_for_status()

                body = response.json()
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("OpenRouter rerank exceeded its time budget")

                if not isinstance(body, dict):
                    raise TypeError("OpenRouter rerank response must be an object")

                return body

            except (
                httpx.TimeoutException,
                httpx.TransportError,
                httpx.HTTPStatusError,
            ) as exc:
                last_error = exc

                status = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError)
                    else None
                )

                if isinstance(exc, httpx.HTTPStatusError):
                    error_body = exc.response.text[:3000]
                    error_message = f"HTTP {status}: {error_body}"
                else:
                    error_message = str(exc)

                retryable = (
                    status is None
                    or status in (408, 429)
                    or (status is not None and status >= 500)
                )

                if not retryable or attempt >= self._max_retries:
                    break

                delay = min(2**attempt, 8)
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "OpenRouter rerank exceeded its time budget"
                        ) from exc
                    delay = min(delay, remaining)
                time.sleep(delay)

        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("OpenRouter rerank exceeded its time budget") from (
                last_error
            )
        raise RuntimeError(
            f"OpenRouter rerank request failed: {error_message}"
        ) from last_error

    @staticmethod
    def _document(item: RetrievedChunk) -> str:
        chunk = item.chunk
        return " ".join(
            part
            for part in (
                str(chunk.get("file_path") or ""),
                str(chunk.get("qualname") or chunk.get("symbol_name") or ""),
                str(chunk.get("text") or ""),
            )
            if part
        )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []
        body = self._post(
            {
                "model": self.model_name,
                "query": query,
                "documents": [self._document(item) for item in candidates],
                "top_n": min(top_k, len(candidates)),
            }
        )
        results = body.get("results")
        if not isinstance(results, list):
            raise TypeError("OpenRouter rerank response is missing results")
        ranked: list[RetrievedChunk] = []
        seen: set[int] = set()
        for rank, result in enumerate(results, start=1):
            index = result.get("index")
            score = result.get("relevance_score")
            if (
                not isinstance(index, int)
                or isinstance(index, bool)
                or not 0 <= index < len(candidates)
                or index in seen
            ):
                raise ValueError("OpenRouter returned an invalid rerank document index")
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                raise TypeError("OpenRouter returned an invalid relevance score")
            seen.add(index)
            original = candidates[index]
            value = float(score)
            ranked.append(
                RetrievedChunk(
                    chunk=original.chunk,
                    score=value,
                    rank=rank,
                    relevance_score=value,
                    hybrid_score=(
                        original.hybrid_score
                        if original.hybrid_score is not None
                        else original.score
                    ),
                    rerank_score=value,
                    rerank_provider=self.provider,
                )
            )
        usage = body.get("usage") or {}
        with self._usage_lock:
            self._usage["requests"] += 1
            self._usage["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
            self._usage["search_units"] += int(usage.get("search_units", 0) or 0)
        return ranked[:top_k]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
