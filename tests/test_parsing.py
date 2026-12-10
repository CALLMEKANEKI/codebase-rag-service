from __future__ import annotations

import pytest

from rag.parsing.chunking import CHUNKER_VERSION, chunk_python_source
from rag.parsing.models import ParsedSource, ParsedSymbol, ParserDiagnostic
from rag.parsing.python_ast import PythonASTParser, symbols_for_source
from rag.parsing.registry import (
    ParserRegistry,
    default_parser_registry,
)


def _by_qualified_name(result: ParsedSource) -> dict[str, ParsedSymbol]:
    return {symbol.qualified_name: symbol for symbol in result.symbols}


def test_python_ast_adapter_normalizes_symbols_and_preserves_legacy_output():
    source = "# café\nclass Outer:\n    def run(self):\n        pass\n"
    parsed = PythonASTParser().parse(
        source,
        file_path="pkg/example.py",
        content_kind="test",
    )
    by_name = _by_qualified_name(parsed)
    legacy = symbols_for_source(source, repo="", file_path="pkg/example.py")

    assert parsed.status == "clean"
    assert parsed.content_kind == "test"
    assert by_name["Outer"].symbol_kind == "class"
    assert by_name["Outer.run"].symbol_kind == "method"
    assert by_name["Outer.run"].parent_symbol == "Outer"
    assert by_name["Outer.run"].raw_kind == "method"
    assert legacy[1]["qualname"] == "Outer"
    assert legacy[2]["qualname"] == "Outer.run"
    assert "qualified_name" not in legacy[1]

    pyw = PythonASTParser().parse("value = 1", file_path="pkg/window.pyw")
    assert pyw.symbols[0].qualified_name == "pkg.window"


def test_python_adapter_handles_empty_and_invalid_source():
    adapter = PythonASTParser()

    assert adapter.parse("", file_path="empty.py").status == "clean"
    invalid = adapter.parse("def broken(:\n", file_path="broken.py")

    assert invalid.status == "failed"
    assert invalid.diagnostics[0].code == "syntax_error"
    assert invalid.diagnostics[0].start_line == 1


def test_javascript_parser_normalizes_nested_declarations_and_comments():
    result = default_parser_registry().parse(
        "// café\nclass Box { value = 1; method() {} constructor() {} } "
        "function run() {} const make = () => {};",
        file_path="sample.JS",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert result.language == "javascript"
    assert symbols["Box"].symbol_kind == "class"
    assert symbols["Box.value"].symbol_kind == "property"
    assert symbols["Box.method"].parent_symbol == "Box"
    assert symbols["Box.constructor"].symbol_kind == "constructor"
    assert symbols["run"].symbol_kind == "function"
    assert symbols["make"].symbol_kind == "function"


def test_javascript_parser_extracts_class_expressions_and_nested_members():
    result = default_parser_registry().parse(
        "const Box = class { value = 1; method() {} }; "
        "export const Derived = class Named extends Box { run() {} };",
        file_path="classes.js",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert symbols["Box"].symbol_kind == "class"
    assert symbols["Box.value"].symbol_kind == "property"
    assert symbols["Box.method"].symbol_kind == "method"
    assert symbols["Derived"].symbol_kind == "class"
    assert symbols["Derived.run"].symbol_kind == "method"


def test_typescript_parser_extracts_class_expressions_and_generic_members():
    result = default_parser_registry().parse(
        "const Store = class<T> { value: T; get(): T { return this.value; } };",
        file_path="store.ts",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert symbols["Store"].symbol_kind == "class"
    assert symbols["Store.value"].symbol_kind == "property"
    assert symbols["Store.get"].symbol_kind == "method"


def test_javascript_and_typescript_parsers_extract_class_expressions():
    registry = default_parser_registry()
    javascript = registry.parse(
        "const Service = class { run() {} }; "
        "const Factory = function () {};",
        file_path="service.js",
    )
    typescript = registry.parse(
        "interface Runnable { run(): void } "
        "const Service = class implements Runnable { run(): void {} };",
        file_path="service.ts",
    )

    js_symbols = _by_qualified_name(javascript)
    ts_symbols = _by_qualified_name(typescript)

    assert javascript.status == "clean"
    assert js_symbols["Service"].symbol_kind == "class"
    assert js_symbols["Service.run"].symbol_kind == "method"
    assert js_symbols["Factory"].symbol_kind == "function"

    assert typescript.status == "clean"
    assert ts_symbols["Runnable"].symbol_kind == "interface"
    assert ts_symbols["Service"].symbol_kind == "class"
    assert ts_symbols["Service.run"].symbol_kind == "method"


def test_typescript_parser_supports_namespaces_interfaces_aliases_enums_and_members():
    result = default_parser_registry().parse(
        "namespace N { interface I {} type T = string; enum E { A } "
        "class C { p: string; m() {} constructor() {} } }",
        file_path="sample.ts",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert symbols["N"].symbol_kind == "namespace"
    assert symbols["N.I"].symbol_kind == "interface"
    assert symbols["N.T"].symbol_kind == "type_alias"
    assert symbols["N.E"].symbol_kind == "enum"
    assert symbols["N.C.p"].symbol_kind == "property"
    assert symbols["N.C.m"].symbol_kind == "method"
    assert symbols["N.C.constructor"].symbol_kind == "constructor"


def test_typescript_parser_extracts_ambient_function_signatures():
    result = default_parser_registry().parse(
        "declare function createStore<T>(value: T): Store<T>;\n"
        "declare namespace API { function request(path: string): void; }\n"
        "interface Store<T> { get(): T; }",
        file_path="index.d.ts",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert symbols["createStore"].symbol_kind == "function"
    assert symbols["API"].symbol_kind == "namespace"
    assert symbols["API.request"].symbol_kind == "function"
    assert symbols["Store.get"].symbol_kind == "method"


def test_tsx_parser_handles_jsx_and_tsx_extension():
    result = default_parser_registry().parse(
        "interface Props { value: string }\n"
        "function View(props: Props) { return <div>{props.value}</div>; }\n",
        file_path="View.tsx",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert result.language == "tsx"
    assert symbols["Props"].symbol_kind == "interface"
    assert symbols["Props.value"].symbol_kind == "property"
    assert symbols["View"].symbol_kind == "function"


def test_java_parser_qualifies_package_and_extracts_class_members():
    result = default_parser_registry().parse(
        "package a.b; class C { int x; C() {} void m() {} "
        "interface I {} enum E { A } }",
        file_path="C.java",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert symbols["a.b"].symbol_kind == "namespace"
    assert symbols["a.b.C"].symbol_kind == "class"
    assert symbols["a.b.C.x"].symbol_kind == "property"
    assert symbols["a.b.C.C"].symbol_kind == "constructor"
    assert symbols["a.b.C.m"].symbol_kind == "method"
    assert symbols["a.b.C.I"].symbol_kind == "interface"
    assert symbols["a.b.C.E"].symbol_kind == "enum"


def test_csharp_parser_normalizes_namespace_types_and_members():
    result = default_parser_registry().parse(
        "namespace N { interface I {} enum E { A } "
        "delegate void Handler(); class C { int X { get; set; } "
        "int field; C() {} void M() {} } }",
        file_path="Example.cs",
    )
    symbols = _by_qualified_name(result)

    assert result.status == "clean"
    assert symbols["N.I"].symbol_kind == "interface"
    assert symbols["N.E"].symbol_kind == "enum"
    assert symbols["N.Handler"].symbol_kind == "type_alias"
    assert symbols["N.C.X"].symbol_kind == "property"
    assert symbols["N.C.field"].symbol_kind == "property"
    assert symbols["N.C.C"].symbol_kind == "constructor"
    assert symbols["N.C.M"].symbol_kind == "method"


def test_registry_resolves_extensions_and_rejects_duplicate_registration():
    registry = default_parser_registry()
    assert registry.parser_for("src/VIEW.TSX").language == "tsx"

    with pytest.raises(ValueError, match=r"\.py"):
        registry.register(PythonASTParser())


def test_registry_accepts_a_new_parser_without_dispatch_changes():
    class ExampleParser:
        language = "example"
        extensions = frozenset({".example"})

        def parse(self, source, *, file_path, content_kind="source"):
            return ParsedSource(
                language=self.language,
                status="clean",
                content_kind=content_kind,
                symbols=(
                    ParsedSymbol(
                        name=source,
                        qualified_name=source,
                        symbol_kind="function",
                        parent_symbol=None,
                        start_line=1,
                        end_line=1,
                        raw_kind="test_node",
                    ),
                ),
            )

    registry = ParserRegistry()
    registry.register(ExampleParser())
    parsed = registry.parse("sample", file_path="source.example")

    assert parsed.language == "example"
    assert parsed.symbols[0].qualified_name == "sample"


def test_registry_reports_unknown_extension_and_unavailable_grammar_as_unsupported(
    monkeypatch,
):
    registry = ParserRegistry()
    result = registry.parse("x", file_path="file.unknown")
    assert result.status == "unsupported"
    assert result.diagnostics[0].code == "unsupported_language"
    with pytest.raises(ValueError, match="content_kind"):
        registry.parse("x", file_path="file.unknown", content_kind="unknown")

    from rag.parsing import tree_sitter

    parser = tree_sitter.JavaScriptTreeSitterParser()

    import importlib

    original_import = importlib.import_module

    def missing_grammar(name: str):
        if name == "tree_sitter_javascript":
            raise ModuleNotFoundError(f"missing grammar: {name}")
        return original_import(name)

    monkeypatch.setattr(tree_sitter.importlib, "import_module", missing_grammar)
    registry.register(parser)
    unavailable = registry.parse("function f() {}", file_path="file.js")

    assert unavailable.status == "unsupported"
    assert unavailable.diagnostics[0].code == "parser_unavailable"


def test_tree_sitter_recovery_collects_error_and_missing_diagnostics():
    registry = default_parser_registry()
    recovered = registry.parse(
        "function good() {}\nfunction broken( {\n",
        file_path="recovered.js",
    )
    missing = registry.parse(
        "function good() {}\nclass Broken {\n",
        file_path="missing.js",
    )
    failed = registry.parse("function broken( {\n", file_path="failed.js")

    assert recovered.status == "recovered"
    assert "good" in _by_qualified_name(recovered)
    assert "broken" not in _by_qualified_name(recovered)
    assert any(
        item.code == "ERROR" and item.start_line == 2 for item in recovered.diagnostics
    )
    syntax_diagnostic = next(
        item for item in recovered.diagnostics if item.code == "ERROR"
    )
    assert syntax_diagnostic.start_column is not None
    assert syntax_diagnostic.end_line is not None
    assert missing.status == "recovered"
    assert any(item.code == "MISSING" for item in missing.diagnostics)
    assert failed.status == "failed"
    assert not failed.symbols


def _symbol_pairs(result: ParsedSource) -> list[tuple[str, str]]:
    return [(symbol.qualified_name, symbol.symbol_kind) for symbol in result.symbols]


def _diagnostic_pairs(result: ParsedSource) -> list[tuple[str, str | None]]:
    return [(item.code, item.raw_kind) for item in result.diagnostics]


@pytest.mark.parametrize(
    ("source", "file_path", "status", "expected_diagnostics", "expected_symbols"),
    [
        ("class Broken {", "Broken.java", "failed", [("MISSING", "}")], []),
        (
            "class Broken { void nested() {}",
            "Nested.java",
            "failed",
            [("MISSING", "}")],
            [],
        ),
        (
            "class Good {} class Broken {",
            "Sibling.java",
            "recovered",
            [("MISSING", "}")],
            [("Sibling", "module"), ("Good", "class")],
        ),
        (
            "class Good {} class Broken extends { }",
            "Recovery.java",
            "recovered",
            [("ERROR", "ERROR")],
            [("Recovery", "module"), ("Good", "class")],
        ),
        (
            "class C { void good() {} void broken( { } }",
            "Method.java",
            "recovered",
            [("MISSING", ")")],
            [("Method", "module"), ("C", "class"), ("C.good", "method")],
        ),
        (
            "function Broken() {",
            "Broken.js",
            "failed",
            [("MISSING", "}")],
            [],
        ),
        (
            "class Broken {",
            "Broken.ts",
            "failed",
            [("MISSING", "}")],
            [],
        ),
        (
            "namespace N { class Good {} } class Broken {",
            "Broken.cs",
            "recovered",
            [("ERROR", "ERROR")],
            [("Broken", "module"), ("N", "namespace"), ("N.Good", "class")],
        ),
        (
            "class C { void Good() {} void Broken(int x { } }",
            "CSharp.cs",
            "recovered",
            [("MISSING", ")")],
            [
                ("CSharp", "module"),
                ("C", "class"),
                ("C.Good", "method"),
            ],
        ),
        (
            "class C { void good() {} void broken( } }",
            "ErrorMethod.java",
            "recovered",
            [("ERROR", "ERROR")],
            [
                ("ErrorMethod", "module"),
                ("C", "class"),
                ("C.good", "method"),
            ],
        ),
    ],
)
def test_malformed_declarations_are_omitted_and_valid_symbols_retained(
    source,
    file_path,
    status,
    expected_diagnostics,
    expected_symbols,
):
    result = default_parser_registry().parse(source, file_path=file_path)

    assert result.status == status
    assert _diagnostic_pairs(result) == expected_diagnostics
    assert _symbol_pairs(result) == expected_symbols


def test_empty_tree_sitter_source_is_clean_and_content_kind_is_transmitted():
    parsed = default_parser_registry().parse(
        "",
        file_path="empty.ts",
        content_kind="documentation",
    )
    chunks = chunk_python_source(
        "value = 1\n",
        index_id="idx_test",
        commit_sha="a" * 40,
        file_path="example.py",
        content_kind="documentation",
    )

    assert parsed.status == "clean"
    assert parsed.content_kind == "documentation"
    assert chunks[0].content_kind == "documentation"
    assert chunks[0].to_dict()["content_kind"] == "documentation"
    assert CHUNKER_VERSION == "python-ast-v1"


def test_parser_diagnostic_contract_fields_are_explicit():
    diagnostic = ParserDiagnostic(
        code="ERROR",
        message="unexpected token",
        start_line=2,
        start_column=4,
        end_line=2,
        end_column=7,
        raw_kind="ERROR",
    )
    assert (
        diagnostic.start_line,
        diagnostic.start_column,
        diagnostic.end_line,
        diagnostic.end_column,
    ) == (2, 4, 2, 7)
