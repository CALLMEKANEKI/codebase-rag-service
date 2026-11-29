# Web team local integration handoff

## Current delivery decision

Deployment is intentionally deferred. There is no hosted URL or production environment to integrate with yet.

The backend is available on the open branch `work/wp6-retrieval-reranking` in PR #10. It has not been merged into `main`. Until the project owner approves the merge, clone this branch explicitly. After the PR is merged, the web team can use the repository's default branch instead.

## 1. Clone and install (Windows PowerShell)

```powershell
git clone --branch work/wp6-retrieval-reranking https://github.com/CALLMEKANEKI/codebase-rag-service.git
cd codebase-rag-service

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt

# CPU setup; install only one PyTorch runtime (CPU or GPU).
python -m pip install -r requirements-torch-cpu.txt
python -m pip install -r requirements-ml.txt
```

The first embedding/query use downloads the configured SentenceTransformer model if it is not already cached. Allow sufficient disk space and network access. GPU setup is optional; use the repository's GPU requirements instead of the CPU requirements, never both.

## 2. Configure local environment

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally:
- Set a random, private `RAG_API_KEY`.
- Set `OPENROUTER_API_KEY` for the default OpenRouter provider, or set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY` for Gemini.
- Keep `OPENROUTER_MODELS` as a comma-separated fallback list. The default is `openrouter/free`.

Never commit `.env`, put provider keys in frontend code, or expose `RAG_API_KEY` in a browser bundle. For browser-based integration, have the web application's server-side route/proxy call this backend and attach `X-API-Key` server-side.

## 3. Start the backend

```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Health check (does not require an API key):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/v1/health
```

Use `http://127.0.0.1:8000` as the local backend base URL. Keep the backend running while the web application is in use.

## 4. Create an index and query it

Open another PowerShell terminal in the repository and activate the same virtual environment.

```powershell
$base = 'http://127.0.0.1:8000'
$headers = @{ 'X-API-Key' = $env:RAG_API_KEY }
```

Create an index for a public GitHub repository:

```powershell
$create = @{
  repo_url = 'https://github.com/pallets/flask'
  ref = 'd086db856be187255b8ec61ef409357393020f32'
} | ConvertTo-Json

$created = Invoke-RestMethod -Method Post -Uri "$base/v1/indexes" -Headers $headers -ContentType 'application/json' -Body $create
$indexId = $created.index_id
```

Indexing is asynchronous. Poll until `status` is `ready` before querying:

```powershell
Invoke-RestMethod -Method Get -Uri "$base/v1/indexes/$indexId" -Headers $headers
```

Query using Hybrid retrieval (recommended candidate, not a claim that it wins every Dev metric):

```powershell
$query = @{
  index_id = $indexId
  question = 'How does Flask dispatch a request?'
  top_k = 5
  options = @{
    mode = 'hybrid'
    rerank = $false
  }
  debug = $false
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$base/v1/query" -Headers $headers -ContentType 'application/json' -Body $query
```

Supported retrieval modes are `dense` and `hybrid`. Reranking is optional, requires `mode=hybrid`, and is off by default. It loads a cross-encoder model and adds substantial latency; do not enable it in the normal web flow without a separate product decision.

## 5. API endpoints available to the web team

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/health` | Health check |
| POST | `/v1/indexes` | Start indexing a public GitHub repository |
| GET | `/v1/indexes/{id}` | Poll index status |
| DELETE | `/v1/indexes/{id}` | Cancel/delete an index |
| GET | `/v1/indexes/{id}/files` | Read a bounded source-file line range |
| POST | `/v1/query` | Ask a question and receive answer/citations |

The API contract source remains `contracts/openapi.yaml`. Do not change it as part of frontend integration without a separate approval.

## 6. Integration constraints to account for

- The backend currently has API-key authentication but no configured CORS middleware. A browser calling port 8000 directly from a different origin may be blocked by the browser. Prefer a same-origin web-server proxy for local integration, or agree on explicit local CORS origins before adding CORS support.
- Do not put `RAG_API_KEY`, OpenRouter keys, or Gemini keys in client-side JavaScript.
- Only public GitHub repositories are accepted for server-side indexing.
- Indexing is a single in-process worker. Keep one backend process for local development; multi-worker coordination and durable external queues are not implemented.
- Index data, vector data, registry, and embedding cache are local files under `storage/`. They are not shared between team members.
- The backend is a local development integration target, not a public deployment. No uptime, public URL, or production security guarantee is implied.
- The current Dev benchmark used 24 Vietnamese questions. The held-out Test split has not been evaluated.

## 7. Request timeout budget

Use a nested timeout budget so the caller does not cancel before the downstream component finishes:

| Hop | Timeout |
|---|---:|
| OpenRouter generation in RAG | 60 seconds total across all configured model fallbacks |
| Web Backend → RAG `POST /v1/query` | 65 seconds |
| Frontend → Web Backend message request | 75 seconds |

The 60-second RAG value is a total deadline for the whole OpenRouter fallback sequence, not 60 seconds per model. Each fallback attempt must use only the remaining time. Do not multiply 60 seconds by the number of configured models.

Verify actual timeout settings in the Web HTTP client, reverse proxy/nginx, and frontend. Environment defaults alone are not proof that the full chain honors the budget. Do not automatically retry a query POST after it may have reached RAG.

## 8. Local handoff checklist

- [ ] Web developer can clone the documented branch and install dependencies.
- [ ] Backend starts and `GET /v1/health` returns `{"status":"ok"}`.
- [ ] A public repository can be indexed and reaches `ready`.
- [ ] Hybrid query returns an answer and citations.
- [ ] Web integration uses a server-side proxy for API-key handling, or an explicitly approved CORS design.
- [ ] Frontend and backend agree on request/response fields from `contracts/openapi.yaml`.

Deployment remains deferred until the project owner chooses a hosting target, budget, public-access policy, and secret-management approach.


## 9. D40 multi-repository conversation behavior — final decisions

The final owner decisions and detailed acceptance matrix are in the [D40 implementation handoff and test plan](web-team-d40-implementation-and-test-plan.md).

- **Conversation Scope (S1):** user-managed persistent set of READY repositories. It is the hard boundary: RAG must never search a repository outside this scope.
- **New repository:** do not auto-add it to existing conversations. Show a notification/suggestion and wait for explicit user confirmation.
- **Repository Focus (F2):** arbitrary multi-select beside the composer, applied only to the current message. It is a **soft preference**, not a hard filter. Focused repositories receive retrieval priority; if their evidence is insufficient, RAG may expand to the remaining repositories already in Conversation Scope.
- If fallback finds evidence outside the selected focus, disclose exactly where it was found and that the focused repositories were insufficient. If no evidence exists anywhere in scope, give a grounded no-evidence response and ask the user to verify selection or clarify whether the question is outside the indexed codebase.
- **Architecture B:** RAG owns a Multi-Index Orchestrator: retrieve from focused indexes first, conditionally expand within the authorized scope, fuse evidence with provenance, and perform one final generation. Do not concatenate independently generated single-index answers.
- Web Backend owns authorization, Conversation Scope, trusted repository→index resolution, and H2 per-message snapshots (scope, selected focus, actual searched indexes, outcomes and citations). Never trust client-supplied index IDs.
- **H2:** preserve immutable message/citation snapshots after scope removal or repository deletion. Live source navigation may report the source unavailable.
- **E2:** partial results are allowed when useful evidence exists, but unavailable/failed sources must be explicitly reported and distinguished from “searched, no evidence”.
- Legacy `POST /v1/query` remains single-index. The approved additive `POST /v1/query/multi` is implemented on this branch.
- **Consolidated Web Backend + Frontend review (2026-11-24):** [D40 Multi-Index API Contract Review v2](d40-multi-index-api-contract-review-v2.md). The project owner approved this contract on 2026-11-25. It adopts Scope cap 5, browser-safe DTOs without `index_id`, Python-only fixtures, explicit per-source outcomes/reasons, and the total 60/65/75-second timeout chain.

- **Owner UX decisions (2026-11-25):** dismissing a repository-ready suggestion persists in browser storage per user + conversation + repository; dismissal never changes Scope. The Chat Header / Scope bar must always show a persistent **+ Add repository** button, even when suggestions are dismissed or Scope is full. It opens the Scope manager; at the 5-repository cap the manager explains the limit and blocks adding a sixth, but the + button remains visible/clickable. See §12 of the consolidated v2 contract.
- The project owner approved Contract v2 on 2026-11-25; `contracts/openapi.yaml` is aligned to the approved contract on this branch.

The 2026-11-21 E2E report remains a historical baseline, not a D40 acceptance report. The RAG multi-index endpoint has an initial implementation on this branch; unit tests are added but have not been run. Web implementation and D40 acceptance remain pending.


## 5. Multi-index query (D40 Contract v2)

The approved additive endpoint is `POST /v1/query/multi`. Keep using `POST /v1/query` for the legacy single-index flow.

Web Backend must send only the repositories in the authorized Conversation Scope. Resolve each Web Repository ID to its current READY RAG `index_id` server-side; never accept `index_id` from the browser.

Example server-to-server request:

```json
{
  "question": "Trace how an order response is produced and consumed.",
  "scope": [
    {
      "repository_id": "web-repository-guid-a",
      "index_id": "idx_backend_a",
      "display_name": "orders-api"
    },
    {
      "repository_id": "web-repository-guid-b",
      "index_id": "idx_client_b",
      "display_name": "orders-client"
    }
  ],
  "focus_repository_ids": ["web-repository-guid-a"],
  "top_k": 8,
  "options": {
    "mode": "hybrid",
    "rerank": false
  },
  "debug": false
}
```

Contract behavior:
- `scope` contains 1–5 unique repositories/indexes; RAG rejects duplicates and never truncates Scope.
- `focus_repository_ids` must be a subset of Scope. Empty or omitted Focus means search all Scope repositories.
- Focus is a soft priority. RAG searches Focus first; its initial deterministic heuristic requires at least two non-empty chunks across Focus to skip fallback. Otherwise it searches the remaining Scope repositories.
- RAG fuses retrieved evidence, preserves repository/index/commit provenance, and makes one final generation.
- Each Scope repository has one `repository_outcomes` entry: `searched_with_evidence`, `searched_no_evidence`, `unavailable`, `failed`, or `not_searched`.
- HTTP 200 can represent completed or partial execution. HTTP 503 `ALL_INDEXES_UNAVAILABLE` means no supplied index could be queried. HTTP 504 `TIMEOUT` means the shared 60-second RAG deadline elapsed.
- The browser-facing Web DTO must replace RAG index IDs with Web repository IDs and display names. Do not expose `index_id` in browser responses, history, or citations.

This branch contains the initial RAG implementation only. Do not treat it as D40 acceptance: the added unit tests and Web/RAG E2E have not yet been run.

## 10. RAG D40 validation update — 2026-11-29

The earlier statements above that the multi-index unit tests had not been run are historical and are superseded by this update.

- RAG branch `work/wp6-retrieval-reranking`, validated commit `d87da955fce3367c22cef1090614752ce3726d9d`.
- CI run [#241](https://github.com/CALLMEKANEKI/codebase-rag-service/actions/runs/46234973123) passed: OpenAPI validation, Ruff lint/format, **181 pytest tests passed (1 warning)**, dataset validation, and pinned Flask ingestion smoke test.
- A deterministic two-repository API/client fixture now covers overlapping function names, one final generation, repository/index/commit citation provenance, and HTTP 502/504 provider failure/timeout mapping.
- Contract v2 §4.5 clarifies Web-side snapshot-only `unknown / request_failed` and `unknown / outcome_missing`; RAG does not emit these values.

This does **not** constitute live ingestion/query against two independent hosted repositories, real LLM provider validation, or browser-driven Web↔RAG E2E. No Eval Runner, Test-set evaluation or retrieval benchmark was run. PR #10 remains open/unmerged; no deployment.

### D40 two-repository smoke update — 2026-11-29

CI [#249](https://github.com/CALLMEKANEKI/codebase-rag-service/actions/runs/46235414446) passed. In addition to 181 passing pytest tests, lint/format/OpenAPI validation and existing dataset checks, CI now:
- Creates two independent temporary local Git repositories from the Python API and client fixtures.
- Runs the real RAG ingestion CLI for each repository, producing 4 API chunks and 2 client chunks.
- Feeds the ingested chunks through `run_multi_query` using deterministic retrieval/model adapters.
- Confirms 2 repository-aware citations, 6 context sources and one final generation call.

Fixture commit SHAs from this run: API `0bb5edb75a93f5addb40f36040126ae1e405c790`; client `6e943eba29630dd56467ede776896da3904f9b2a`.

This is a RAG service integration smoke, not live dense-vector retrieval, real LLM provider validation or browser-driven Web↔RAG E2E. No Test-set evaluation was run. The Dev retrieval-evaluation workflow's push-triggered result is not currently accessible through the available workflow lookup, so no benchmark metrics are claimed.



## 11. D40 follow-up findings — 2026-11-29 (after PR #11 E2E rerun)

### Validation caveat
The post-PR #11 rerun used a stub LLM because the OpenRouter free-model daily quota was exhausted. Retrieval, relevance scores, Focus fallback decisions, per-repository outcomes and evidence counts were produced by the real RAG implementation. Generated answer text and citation selection came from the stub; do not treat answer-quality or citation correctness in this run as real-LLM validation. Re-run the E2E suite with a real LLM after quota reset.

### Relevance / Focus findings
- The initial fixed relevance threshold of 0.45 is not a reliable global separator between relevant and irrelevant chunks.
- On the small A/B fixture, lowering a preliminary filter to 0.30 retains 93% of labelled relevant chunks and filters the VAT query (maximum observed relevance 0.277).
- On Smart-Journaling-System (218 chunks), the same threshold retains only 57% of labelled relevant chunks. At 0.45 it retains 43%, while irrelevant chunks still pass. Some general/conceptual questions have relevant chunks below the highest irrelevant score; no single fixed threshold separates all cases.
- Do not merge PR #11's 0.45 hard-gate behavior as the final evidence-sufficiency policy without further work.
- Separate retrieval filtering from evidence sufficiency. Track raw retrieved candidates, filtered candidates, and the sufficiency decision as distinct concepts. A non-zero evidence count must not automatically mean Focus is sufficient.
- Evaluate a low relevance floor (0.30 is an experiment, not an approved final constant) to remove only clearly weak candidates. Use a stronger relative signal/reranker or an evidence assessment step to decide whether Focus is sufficient and whether the answer is grounded. Preserve one final fused generation; do not concatenate per-repository answers.
- Re-run F02, F05/F05b, F05-topK1, R03 and out-of-scope VAT in both Vietnamese and English. Include a larger repository and a real LLM. Record Hit@5/Recall@5 and false-positive/false-negative examples before choosing thresholds.

### Vietnamese vs English retrieval
The Smart-Journaling sample showed 3/6 Vietnamese vs 5/6 English answer/citation proxy results under a stub LLM. The gap appeared in retrieval coverage for some questions, not simply threshold rejection. This is a small six-question diagnostic, not a statistically stable language benchmark. Run the paired Vietnamese and English Dev datasets against the same pinned corpora, embedding model, retrieval mode, top_k and reranker setting; report Hit@5 by language and category. Do not infer translation or embedding causes without that controlled run.

### Repositories with no supported source files
The current indexer supports Python files only. A repository containing only unsupported extensions can produce zero files/chunks and currently fails later during indexing with a generic internal error. Desired behavior: fail the indexing job explicitly with `INVALID_REPO` and a clear message such as `Repository contains no supported source files (.py)`. This should be reflected in the index status response (`status=failed`, `error.code=INVALID_REPO`) because indexing is asynchronous and the initial create request has already returned 202. Do not imply JavaScript/TypeScript indexing is supported.

### 503 response example
The OpenAPI 503 example has been expanded to include the fields observed in the real RAG response for each repository outcome: `repository_id`, `index_id`, `commit_sha` (nullable), `outcome`, `reason`, `evidence_count`, and `latency_ms`. Web must continue to keep internal `index_id` out of browser-facing DTOs.

### Cold-start latency
The first query after restarting RAG was observed to take approximately 8 seconds longer than subsequent queries. Model/embedding warm-up is a plausible explanation but has not been proven. Treat this as a cold-start observation, not a guaranteed fixed overhead or a correctness failure.
