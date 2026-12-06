from __future__ import annotations

import os
import time
from typing import Any

import httpx

from rag.retrieval.dense import RetrievedChunk


class OpenRouterReranker:
    """OpenRouter rerank adapter implementing the Eval Runner reranker contract."""

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 60.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("OpenRouter reranker model must not be empty")
        if timeout <= 0 or max_retries < 0:
            raise ValueError("timeout and retries are invalid")
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required for OpenRouter reranking"
            )
        self.model_name = model_name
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

    @property
    def usage(self) -> dict[str, int]:
        return dict(self._usage)

    
    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post("rerank", json=payload)

                # Retry các lỗi tạm thời: timeout, rate limit, server error.
                if (
                    response.status_code in (408, 429)
                    or response.status_code >= 500
                ):
                    response.raise_for_status()

                # Với các lỗi khác (ví dụ 400, 402, 403),
                # raise_for_status sẽ đi vào exception handler.
                response.raise_for_status()

                body = response.json()

                if not isinstance(body, dict):
                    raise TypeError(
                        "OpenRouter rerank response must be an object"
                    )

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

                # Lấy response body để xác định nguyên nhân lỗi.
                if isinstance(exc, httpx.HTTPStatusError):
                    error_body = exc.response.text[:3000]
                    error_message = (
                        f"HTTP {status}: {error_body}"
                    )
                else:
                    error_message = str(exc)

                retryable = (
                    status is None
                    or status in (408, 429)
                    or (status is not None and status >= 500)
                )

                if not retryable or attempt >= self._max_retries:
                    break

                time.sleep(min(2**attempt, 8))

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
                or not 0 <= index < len(candidates)
                or index in seen
            ):
                raise ValueError("OpenRouter returned an invalid rerank document index")
            if not isinstance(score, (int, float)):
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
                )
            )
        usage = body.get("usage") or {}
        self._usage["requests"] += 1
        self._usage["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
        self._usage["search_units"] += int(usage.get("search_units", 0) or 0)
        return ranked[:top_k]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
