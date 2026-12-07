# Eval Runner: OpenRouter providers

The Eval Runner can use local SentenceTransformers or OpenRouter for each stage independently. The default remains local so existing benchmark commands retain their behavior. No embedding or reranker model is selected on behalf of the researcher.

## Configuration

Set the API key in the repository-root `.env` file (never commit the key):

```dotenv
OPENROUTER_API_KEY=your-key
OPENROUTER_EMBEDDING_MODEL=
OPENROUTER_RERANKER_MODEL=
```

Choose model IDs explicitly with CLI arguments or the corresponding environment variables. The runner rejects an OpenRouter configuration when its model ID is missing.

## Example: both stages through OpenRouter

```powershell
python -m eval.runner `
  --dataset eval/datasets/dev/E2_Dev_24.jsonl `
  --fastapi-root "C:\GitHub Project\rag-benchmark-repos\fastapi" `
  --flask-root "C:\GitHub Project\rag-benchmark-repos\flask" `
  --output "eval/results/openrouter/<embedding-model-key>/<reranker-model-key>/dev-vi" `
  --embedding-provider openrouter `
  --model "<embedding-model-id>" `
  --reranker-provider openrouter `
  --reranker-model "<reranker-model-id>" `
  --openrouter-timeout 60 `
  --openrouter-max-retries 3 `
  --embedding-api-batch-size 32
```

Use a distinct output directory for each embedding model/provider configuration. The directory contains the SQLite embedding cache and Qdrant collections; reusing it across different embedding models can mix incompatible index state. BM25 is independent of the embedding model, but is stored alongside the other artifacts.

## API behavior

- Embeddings are batched and normalized to unit length before indexing.
- If `--embedding-dimension` is omitted, the adapter makes one small probe request to discover the vector dimension before creating the Qdrant collection.
- Retry is bounded (default three retries) for network errors, timeouts, HTTP 408/429, and 5xx responses. Other 4xx errors fail immediately.
- Rerank results are mapped back to the original candidate objects using the API result index; invalid or duplicate indexes fail loudly.
- API usage counters and provider/model IDs are written to `retrieval_summary.json`.
- The first remote rerank call is included in the first question's measured rerank latency; unlike a local model, there is no unmeasured local model-load warm-up.
- The runner emits progress to stderr and creates `retrieval_raw.jsonl` before expensive indexing/warm-up stages. Each completed question is flushed to the raw file.

The API adapters implement the same contracts as the local providers. The RAG API also supports opt-in OpenRouter reranking with `RERANKER_PROVIDER=openrouter`; see the API configuration in the repository README. The default reranker remains local.
