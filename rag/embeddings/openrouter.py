from __future__ import annotations

import math
import os
import time
from typing import Any

import httpx


class OpenRouterEmbedder:
    """OpenRouter embeddings adapter implementing the shared Embedder protocol.

    The model is deliberately supplied by the caller; this adapter does not
    select or silently substitute a model.
    """

    def __init__(
        self,
        model_name: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
        timeout: float = 60.0,
        max_retries: int = 3,
        batch_size: int = 32,
        dimension: int | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("OpenRouter embedding model must not be empty")
        if timeout <= 0 or max_retries < 0 or batch_size < 1:
            raise ValueError("timeout, retries, and batch size are invalid")
        key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required for OpenRouter embeddings"
            )
        self._model_name = model_name
        self._dimension = dimension
        self._timeout = timeout
        self._max_retries = max_retries
        self._batch_size = batch_size
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            timeout=timeout,
        )
        self._owns_client = client is None
        self._usage = {"requests": 0, "prompt_tokens": 0, "total_tokens": 0}

    @property
    def model_name(self) -> str:
        return f"openrouter:{self._model_name}"

    @property
    def dim(self) -> int:
        if self._dimension is None:
            probe = self._request_embeddings(["dimension probe"])
            self._dimension = len(probe[0])
        return self._dimension

    @property
    def usage(self) -> dict[str, int]:
        return dict(self._usage)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.post("embeddings", json=payload)
                if response.status_code in (408, 429) or response.status_code >= 500:
                    response.raise_for_status()
                response.raise_for_status()
                body = response.json()
                if not isinstance(body, dict):
                    raise TypeError("OpenRouter embeddings response must be an object")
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
                retryable = status is None or status in (408, 429) or status >= 500
                if not retryable or attempt >= self._max_retries:
                    break
                time.sleep(min(2**attempt, 8))
        raise RuntimeError(
            f"OpenRouter embeddings request failed: {last_error}"
        ) from last_error

    def _request_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = self._post({"model": self._model_name, "input": texts})
        data = body.get("data")
        if not isinstance(data, list) or len(data) != len(texts):
            raise ValueError("OpenRouter returned an unexpected number of embeddings")
        ordered: list[list[float] | None] = [None] * len(texts)
        for item in data:
            index = item.get("index")
            vector = item.get("embedding")
            if not isinstance(index, int) or not 0 <= index < len(texts):
                raise ValueError("OpenRouter returned an invalid embedding index")
            if not isinstance(vector, list) or not vector:
                raise ValueError("OpenRouter returned an empty embedding")
            values = [float(value) for value in vector]
            norm = math.sqrt(sum(value * value for value in values))
            if not math.isfinite(norm) or norm == 0:
                raise ValueError("OpenRouter returned an invalid embedding vector")
            ordered[index] = [value / norm for value in values]
        if any(vector is None for vector in ordered):
            raise ValueError("OpenRouter response omitted an embedding")
        vectors = [vector for vector in ordered if vector is not None]
        dimension = len(vectors[0])
        if any(len(vector) != dimension for vector in vectors):
            raise ValueError("OpenRouter returned inconsistent embedding dimensions")
        if self._dimension is not None and dimension != self._dimension:
            raise ValueError(
                f"Embedding dimension changed: expected {self._dimension}, received {dimension}"
            )
        self._dimension = dimension
        usage = body.get("usage") or {}
        self._usage["requests"] += 1
        self._usage["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
        self._usage["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self._batch_size):
            vectors.extend(
                self._request_embeddings(texts[offset : offset + self._batch_size])
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("query must not be empty")
        return self.embed_documents([text])[0]

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
