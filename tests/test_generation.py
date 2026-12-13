from dataclasses import dataclass

from rag.generation.base import GenerationResult
from rag.generation.citations import validate_citations
from rag.generation.context import build_context
from rag.generation.service import QueryService
from rag.retrieval.dense import RetrievedChunk


@dataclass
class FakeRetriever:
    results: list

    def retrieve(self, index_id, query, top_k=5):
        return self.results[:top_k]


class FakeLLM:
    def __init__(self, text, finish_reason=None):
        self.text = text
        self.finish_reason = finish_reason
        self.calls = 0

    def generate(self, *, question, context):
        self.calls += 1
        return GenerationResult(self.text, 12, 5, self.finish_reason)


def chunk(chunk_id="c1", text="def dispatch_request(): pass"):
    return {
        "chunk_id": chunk_id,
        "file_path": "src/app.py",
        "qualname": "dispatch_request",
        "symbol_kind": "function",
        "start_line": 10,
        "end_line": 11,
        "text": text,
    }


def test_context_assigns_stable_refs_and_source_metadata():
    results = [
        RetrievedChunk(chunk(), 0.91, 1),
        RetrievedChunk(chunk("c2", "return response"), 0.82, 2),
    ]
    context = build_context(results)

    assert "[1] src/app.py:10-11 (dispatch_request)" in context.text
    assert "[2] src/app.py:10-11 (dispatch_request)" in context.text
    assert [source.ref_id for source in context.sources] == [1, 2]


def test_citation_validator_discards_unknown_refs_and_builds_contract_shape():
    source = build_context([RetrievedChunk(chunk(), 0.9, 1)]).sources
    answer, citations = validate_citations("Found here [1], not [99].", source)

    assert answer == "Found here [1], not ."
    assert len(citations) == 1
    assert set(citations[0]) == {
        "ref_id",
        "file_path",
        "symbol",
        "symbol_kind",
        "start_line",
        "end_line",
        "snippet",
        "score",
    }


def test_uncited_or_only_invalid_answer_fails_closed():
    source = build_context([RetrievedChunk(chunk(), 0.9, 1)]).sources
    answer, citations = validate_citations(
        "Unsupported answer [42].", source, question="Explain Session.request"
    )

    assert "not find enough evidence" in answer
    assert citations == []


def test_refusal_never_returns_retrieved_citations_even_if_model_adds_markers():
    sources = build_context(
        [RetrievedChunk(chunk(f"c{i}"), 0.9 - i / 100, i) for i in range(1, 9)]
    ).sources

    answer, citations = validate_citations(
        "I can only answer questions about the indexed repository. [1] [2] [3]",
        sources,
        question="Write me a short poem about the sea.",
    )

    assert answer == (
        "I could not find enough evidence in the indexed repository to answer that question."
    )
    assert citations == []


def test_vietnamese_refusal_is_normalized_to_vietnamese_without_citations():
    sources = build_context([RetrievedChunk(chunk(), 0.9, 1)]).sources

    answer, citations = validate_citations(
        "I cannot answer this question based on the excerpts. [1]",
        sources,
        question="Hôm nay thời tiết Hà Nội thế nào?",
    )

    assert answer.startswith("Tôi không tìm thấy đủ bằng chứng")
    assert citations == []


def test_vietnamese_no_evidence_response_when_model_omits_markers():
    sources = build_context([RetrievedChunk(chunk(), 0.9, 1)]).sources

    answer, citations = validate_citations(
        "I do not have enough information to answer.",
        sources,
        question="Session.request hoạt động như thế nào?",
    )

    assert answer.startswith("Tôi không tìm thấy đủ bằng chứng")
    assert citations == []


def test_query_service_uses_dense_retrieval_and_reports_usage_and_debug():
    retriever = FakeRetriever([RetrievedChunk(chunk(), 0.9, 1)])
    llm = FakeLLM("The function dispatches the request [1].")
    result = QueryService(retriever, llm).query(
        "idx_demo", "What does it do?", debug=True
    )

    assert result.answer.endswith("[1].")
    assert result.citations[0]["ref_id"] == 1
    assert result.usage == {"input_tokens": 12, "output_tokens": 5}
    assert result.debug["mode"] == "dense"
    assert result.debug["retrieved"][0]["used_in_context"] is True


def test_empty_retrieval_does_not_call_llm():
    llm = FakeLLM("should not be called")
    result = QueryService(FakeRetriever([]), llm).query("idx_demo", "question")

    assert llm.calls == 0
    assert result.citations == []


def test_context_never_partially_truncates_citable_chunks():
    results = [RetrievedChunk(chunk(text="x" * 500), 0.9, 1)]
    context = build_context(results, max_chars=80)

    assert context.text == ""
    assert context.sources == ()


def test_context_header_can_be_disabled_without_losing_citation_markers():
    item = chunk()
    item["doc_first_line"] = "Dispatches an incoming request."
    context = build_context(
        [RetrievedChunk(item, 0.9, 1)],
        include_header=False,
    )

    assert context.text.startswith("[1]\ndef dispatch_request")
    assert "src/app.py" not in context.text
    assert "dispatch_request (" not in context.text
    assert context.sources[0].ref_id == 1


def test_context_reports_sources_truncated_by_character_budget():
    results = [
        RetrievedChunk(chunk("c1", "x" * 100), 0.9, 1),
        RetrievedChunk(chunk("c2", "y" * 100), 0.8, 2),
    ]
    context = build_context(results, max_chars=80, include_header=False)

    assert context.sources == ()
    assert context.truncated_sources == 2


def test_query_service_preserves_raw_generation_and_context_sources_for_evaluation():
    retriever = FakeRetriever([RetrievedChunk(chunk(), 0.9, 1)])
    llm = FakeLLM("The function dispatches the request [1].")
    result = QueryService(retriever, llm).query(
        "idx_demo", "What does it do?", debug=False
    )

    assert result.raw_answer == "The function dispatches the request [1]."
    assert result.context_sources[0]["ref_id"] == 1
    assert result.context_sources[0]["file_path"] == "src/app.py"
    assert result.context_sources[0]["snippet"] == "def dispatch_request(): pass"



def test_query_service_fails_closed_when_generation_hits_output_limit():
    retriever = FakeRetriever([RetrievedChunk(chunk(), 0.9, 1)])
    llm = FakeLLM(
        "The function begins dispatching but stops mid-sentence [1].",
        finish_reason="length",
    )

    result = QueryService(retriever, llm).query(
        "idx_demo", "Explain the function", debug=True
    )

    assert result.generation_truncated is True
    assert result.finish_reason == "length"
    assert result.raw_answer.endswith("[1].")
    assert result.citations == []
    assert "không tìm thấy đủ bằng chứng" in result.answer.casefold() or (
        "could not find enough evidence" in result.answer.casefold()
    )
    assert result.debug["generation_truncated"] is True
