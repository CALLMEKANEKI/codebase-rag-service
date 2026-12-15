from pathlib import Path

import pytest
import yaml
from openapi_spec_validator import validate

OPENAPI_PATH = Path(__file__).parents[1] / "contracts" / "openapi.yaml"
HTTP_METHODS = {"get", "post", "put", "patch", "delete", "options", "head", "trace"}
EXPECTED_OPERATIONS = {
    ("GET", "/v1/health"),
    ("POST", "/v1/indexes"),
    ("GET", "/v1/indexes/{id}"),
    ("DELETE", "/v1/indexes/{id}"),
    ("GET", "/v1/indexes/{id}/files"),
    ("POST", "/v1/query"),
    ("POST", "/v1/query/multi"),
}
EXPECTED_CITATION_FIELDS = {
    "ref_id",
    "file_path",
    "symbol",
    "symbol_kind",
    "start_line",
    "end_line",
    "snippet",
    "score",
}


@pytest.fixture(scope="module")
def openapi_spec():
    with OPENAPI_PATH.open(encoding="utf-8") as contract_file:
        return yaml.safe_load(contract_file)


def test_openapi_yaml_parses(openapi_spec):
    assert isinstance(openapi_spec, dict)


def test_openapi_spec_is_valid(openapi_spec):
    validate(openapi_spec)


def test_openapi_has_exactly_the_expected_operations(openapi_spec):
    operations = {
        (method.upper(), path)
        for path, path_item in openapi_spec["paths"].items()
        for method in path_item
        if method.lower() in HTTP_METHODS
    }

    assert operations == EXPECTED_OPERATIONS


def test_health_endpoint_does_not_require_api_key(openapi_spec):
    assert openapi_spec["paths"]["/v1/health"]["get"]["security"] == []


def test_other_endpoints_require_api_key(openapi_spec):
    global_security = openapi_spec.get("security", [])
    for path, path_item in openapi_spec["paths"].items():
        for method, operation in path_item.items():
            if method.lower() not in HTTP_METHODS or (
                path == "/v1/health" and method.lower() == "get"
            ):
                continue

            security = operation.get("security", global_security)
            assert any("ApiKeyAuth" in requirement for requirement in security), (
                f"{method.upper()} {path} does not require ApiKeyAuth"
            )


def test_citation_schema_requires_all_expected_fields(openapi_spec):
    required = set(openapi_spec["components"]["schemas"]["Citation"]["required"])

    assert EXPECTED_CITATION_FIELDS <= required


def test_multi_query_fallback_reason_enum_covers_runtime_reasons(openapi_spec):
    schema = openapi_spec["components"]["schemas"]["MultiQueryFocus"]["properties"][
        "fallback_reason"
    ]
    assert {
        "focused_evidence_insufficient",
        "focused_sources_unavailable",
        "focused_generation_no_evidence",
        None,
    } == set(schema["enum"])


def test_contract_version_is_050(openapi_spec):
    assert openapi_spec["info"]["version"] == "0.5.0"


def test_multi_citation_schema_requires_repository_provenance(openapi_spec):
    required = set(openapi_spec["components"]["schemas"]["MultiCitation"]["required"])

    assert {
        "repository_id",
        "index_id",
        "commit_sha",
        "file_path",
        "start_line",
        "end_line",
    } <= required


def test_error_response_requires_details(openapi_spec):
    required = set(
        openapi_spec["components"]["schemas"]["ErrorResponse"]["properties"]["error"][
            "required"
        ]
    )

    assert required == {"code", "message", "details"}


def test_error_response_examples_include_details(openapi_spec):
    def resolve_response(response):
        while "$ref" in response:
            response_ref = response["$ref"]
            assert response_ref.startswith("#/components/responses/")
            response_name = response_ref.rsplit("/", 1)[-1]
            response = openapi_spec["components"]["responses"][response_name]
        return response

    def iter_examples(response):
        for media_type in response.get("content", {}).values():
            if "example" in media_type:
                yield media_type["example"]
            for example in media_type.get("examples", {}).values():
                if "value" in example:
                    yield example["value"]

    error_responses = []
    for path, path_item in openapi_spec["paths"].items():
        for method, operation in path_item.items():
            if method.lower() not in HTTP_METHODS:
                continue
            for status, response in operation.get("responses", {}).items():
                if status.isdigit() and int(status) >= 400:
                    error_responses.append(
                        (f"{method.upper()} {path} response {status}", response)
                    )

    error_responses.extend(
        (f"components.responses.{name}", response)
        for name, response in openapi_spec["components"]["responses"].items()
    )

    for location, response in error_responses:
        for example in iter_examples(resolve_response(response)):
            assert "details" in example.get("error", {}), (
                f"{location} example is missing error.details"
            )
