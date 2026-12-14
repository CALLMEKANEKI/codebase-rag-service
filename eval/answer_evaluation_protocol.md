# WP8.3 — Answer, Citation and Oracle Evaluation

## Scope

The answer evaluation runner reuses the persistent WP8.2 retrieval index and the same embedding model. It runs Hybrid + Reranking, then invokes the configured LLM adapter. It does not change the public API response contract, production defaults, or local .env file.

The runner stores raw model text, the validated answer, citation metadata, exact source snippets, generation finish reason, truncation status, usage and latency in evaluation artifacts only. The configured generation output budget defaults to 6,000 tokens (`LLM_MAX_OUTPUT_TOKENS`) for both supported providers; it can be overridden in `.env`.

## Preconditions

1. Preserve the WP8.2 output directory. It must contain retrieval_summary.json, qdrant/, indexes/, and embedding_cache.sqlite.
2. The embedding model must exactly match the model recorded in retrieval_summary.json. The runner rejects a mismatch.
3. Configure the existing LLM settings in .env: LLM_PROVIDER and either OPENROUTER_API_KEY / OPENROUTER_MODELS or GEMINI_API_KEY / GEMINI_MODEL.
4. Use the selected retrieval configuration: Qwen3 Embedding 8B and Voyage Rerank 3 Lite. The runner does not modify API runtime defaults.

## A — Generation smoke test (Dev only)

Run a mixed smoke set containing four answerable and two unanswerable questions:

PowerShell command:

python -m eval.answer_runner `
  --dataset eval/datasets/dev/E2_Dev_24.jsonl `
  --fastapi-root E:\path\to\fastapi `
  --flask-root E:\path\to\flask `
  --retrieval-output eval/results/openrouter/qwen3-8b_voyage-rerank-3-lite/dev-vi `
  --output eval/results/answer-dev-smoke `
  --embedding-provider openrouter `
  --embedding-model qwen/qwen3-embedding-8b `
  --reranker-provider openrouter `
  --reranker-model voyageai/rerank-3-lite `
  --smoke

Inspect raw and validated answers, refusal behavior, citation IDs, selected source snippets, usage, latency, `generation_finish_reason` and `generation_truncated`. A provider finish reason of `length` / `MAX_TOKENS` marks the answer incomplete; the service suppresses citations and returns a fail-closed no-evidence answer rather than treating a partial completion as valid. Do not use Test for smoke testing or tuning.

## B — Full Dev Answer Evaluation

Remove --smoke to run the complete Dev split. The runner creates:

- answer_raw.jsonl: per-question raw answer, validated answer, citations, exact context sources, usage, latency, finish reason, truncation flag, and automatic citation-validity data.
- answer_summary.json: aggregate refusal, citation-validity and latency summaries, plus run metadata.
- manual_review.csv: scoring template for key-point coverage, citation support, hallucination and refusal correctness.

Scoring rules:

- Key-point coverage is the fraction of ground-truth key points present and correct.
- Citation validity only proves that each marker maps to a supplied source.
- Citation support requires checking that the cited source supports the claim it is attached to.
- Hallucination is a manual binary flag.
- Refusal detection in the summary is heuristic; manually score refusal correctness.

Do not infer citation support, key-point coverage or hallucination from citation validity.

## B.1 — Targeted retrieval diagnosis (Dev only)

The previous answer run showed missing primary source spans for `fl-xfile-001` and `fa-xfile-002`, plus a length-truncated `fa-flow-002`. After applying the 6,000-token generation budget, run these cases with a wider reranked output set before changing any retrieval defaults:

```powershell
python -m eval.answer_runner `
  --dataset eval/datasets/dev/E2_Dev_24.jsonl `
  --fastapi-root E:\path\to\fastapi `
  --flask-root E:\path\to\flask `
  --retrieval-output eval/results/openrouter/qwen3-8b_voyage-rerank-3-lite/dev-vi `
  --output eval/results/answer-dev-targeted-k15 `
  --embedding-provider openrouter `
  --embedding-model qwen/qwen3-embedding-8b `
  --reranker-provider openrouter `
  --reranker-model voyageai/rerank-3-lite `
  --top-k 15 `
  --candidate-multiplier 5 `
  --max-candidates 75 `
  --question-id fl-xfile-001 `
  --question-id fa-xfile-002 `
  --question-id fa-flow-002 `
  --oracle
```

For stage-level diagnosis, add `--retrieval-trace`. This writes `retrieval_trace.jsonl` with the dense top candidates, BM25 top candidates, fused Hybrid top candidates, the reranker candidate pool, and the final reranked order. Each entry includes chunk ID, file path, symbol, line range, rank, and available scores; it does not store source text.

Use a fresh output directory because the runner refuses to overwrite existing artifacts. First check whether each missing primary chunk appears in the Hybrid candidate pool:
- Missing from both dense/BM25 and Hybrid: candidate-generation or query-representation gap.
- Present in Hybrid but absent from final reranked top-k: reranker selection/ranking gap.
- Present in final reranked top-k but absent from `context_sources`: context assembly/budget gap.

The trace also makes it possible to distinguish the two target cases: the Flask answer retrieved one `Blueprint.register` window but missed the adjacent window containing deferred callbacks and nested-blueprint registration; the FastAPI answer retrieved `analyze_param` and `add_param_to_fields` but missed the `get_dependant` orchestration function. Do not change retrieval defaults until the trace identifies which stage drops those chunks.

## C — Oracle Context

Add --oracle to run the same LLM on ground-truth primary chunks for answerable questions. The runner matches chunks to ground-truth line ranges using the established >=50% line-coverage rule and retains code_flow primary order. Both normal retrieval and oracle results are written to answer_raw.jsonl.

Interpretation after manual scoring:

- Oracle correct + retrieved-context wrong: likely retrieval/context-selection failure.
- Both wrong: likely generation, prompt or model failure.
- Both correct: no observed failure for that question.

Oracle is not run for unanswerable questions. The held-out Test split remains locked during tuning. Its explicit unlock is reserved for the separately approved final evaluation.

## Limitations

- Refusal detection is a heuristic and must be reviewed.
- Key-point coverage, citation support and hallucination require manual scoring.
- LLM provider/model metadata is read from the local environment; keep it fixed between runs.
- The runner does not change .env, production defaults, or the WP8.2 retrieval index.