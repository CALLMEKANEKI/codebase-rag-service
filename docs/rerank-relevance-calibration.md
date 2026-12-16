# Rerank relevance calibration — Group B

## Score contract (B1)

A retrieved chunk may carry three distinct values:

- `hybrid_score`: the score produced by the pre-rerank retriever (or its original score fallback). It is retained for diagnostics and is never overwritten by the reranker.
- `rerank_score`: the raw score returned by the configured reranker.
- `relevance_score`: the normalized score used by the evidence gate. For OpenRouter's `mongodb/rerank-2.5-lite`, this is the API's `results[].relevance_score` copied unchanged. The API returns a numeric relevance value on a 0–1 scale in the observed integration.
- `rerank_provider`: identifies which provider produced the rerank score, so the gate can select the matching threshold.

OpenRouter scores are **not** passed through a sigmoid and are not replaced with `None`. The old implementation explicitly cleared `relevance_score` for OpenRouter; this caused rerank success to bypass the evidence gate.

For the local cross-encoder, the existing sigmoid-normalized relevance value is retained. The legacy dense/BM25/local gate remains `0.45`. The OpenRouter gate is a separate constant, also currently `0.45`; equal numeric values do not mean the score scales are interchangeable.

## Initial OpenRouter calibration (B2)

Source: Web E2E report `contract-v05-test-2026-12-15.md`, using `mongodb/rerank-2.5-lite`.

| Case | Repository / chunk | Score | Label |
|---|---|---:|---|
| R03 vi | A, `api/main.py:13-20` | 0.77 | relevant |
| R03 vi | A, `api/main.py:23-25` | 0.74 | relevant |
| R03 vi | A, `api/main.py:5-7` | 0.60 | relevant |
| R03 vi | B, `client/orders.py:4-9` | 0.43 | irrelevant to R03 |
| R03 vi | B, `client/orders.py:1-3` | 0.35 | irrelevant to R03 |
| VAT vi | A, four chunks | 0.25–0.29 | irrelevant |
| VAT vi | B, two chunks | 0.25–0.29 | irrelevant |
| Cross-repository vi | A, relevant chunk | 0.83 | relevant |
| Cross-repository vi | B, relevant chunk | 0.87 | relevant |

The selected OpenRouter threshold is **0.45**: it rejects the observed R03 false-positive scores (0.35, 0.43) and VAT negatives (0.25–0.29), while retaining the labelled positives (0.60–0.87). Scores exactly at the threshold pass; scores below it fail.

Threshold sweep on the labelled observations above (5 positive chunks, 8 negative chunks; threshold comparison is inclusive):

| Threshold | TP | FP | TN | FN | Precision | Recall | False-positive rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.35 | 5 | 2 | 6 | 0 | 71.4% | 100% | 25.0% |
| 0.40 | 5 | 1 | 7 | 0 | 83.3% | 100% | 12.5% |
| 0.45 | 5 | 0 | 8 | 0 | 100% | 100% | 0% |
| 0.60 | 5 | 0 | 8 | 0 | 100% | 100% | 0% |
| 0.65 | 4 | 0 | 8 | 1 | 100% | 80% | 0% |

This is a small, hand-labelled smoke-test sample, not a statistically representative benchmark. It does not establish production precision/recall. Re-run calibration with more labelled chunks, languages, repositories, and query types before tuning the threshold.

## Legacy hybrid/dense calibration limitation

R03 with rerank OFF has an unrelated B chunk at **0.62**, above the existing legacy threshold **0.45**. But the same E2E report contains relevant Scope chunks at **0.39** and **0.48** for F05b. A single global legacy threshold cannot both reject 0.62 and retain 0.39–0.48. Raising the old threshold to 0.63 would therefore create false negatives in F05b.

For this reason this PR does not silently change the legacy dense/hybrid threshold. The R03 rerank-OFF false positive remains an explicit calibration follow-up: collect a larger labelled set and evaluate whether a better calibrated score, query-relative gate, or another retrieval signal is needed. Do not claim Group B fully accepted until this case is resolved.

## Regression requirements (B4)

- Rerank OFF continues to use the legacy `0.45` gate.
- OpenRouter rerank ON uses its separate `0.45` gate.
- OpenRouter scores are preserved with provider provenance.
- R03's unrelated B chunks (0.43 and 0.35) are rejected; relevant A chunks pass.
- VAT negatives (0.25–0.29) are rejected.
- A relevant cross-repository result (0.83/0.87) passes.
- Boundary: 0.449 is rejected; 0.450 is accepted.
- A reranker-only score with no normalized/provider relevance value fails closed.
- A successful rerank request is not itself evidence of semantic relevance.
