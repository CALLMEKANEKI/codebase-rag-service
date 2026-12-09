"""Shared Python source decoding and AST symbol extraction."""

import ast
import io
import re
import tokenize
from typing import Any, cast

from rag.parsing.models import (
    ContentKind,
    ParsedSource,
    ParsedSymbol,
    ParserDiagnostic,
    SymbolKind,
    validate_content_kind,
)


class SourceError(ValueError):
    pass


def count_lines(text: str) -> int:
    if not text:
        return 0
    separators = len(re.findall(r"\r\n|\r|\n", text))
    return separators if text.endswith(("\r", "\n")) else separators + 1


def decode_source(data: bytes, path: str = "<memory>") -> str:
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        return data.decode(encoding)
    except (SyntaxError, UnicodeDecodeError) as exc:
        raise SourceError(f"{path}: cannot decode Python source: {exc}") from exc


def module_name(file_path: str) -> str:
    if file_path.endswith(".pyw"):
        file_path = file_path[:-1]
    module = file_path[:-3].replace("/", ".")
    module = module.removeprefix("src.").removesuffix(".__init__")
    if not module:
        module = "__init__"
    return module


def first_doc_line(node: ast.AST) -> str | None:
    docstring = ast.get_docstring(node, clean=True)
    if docstring is None:
        return None
    for line in docstring.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return None


def symbols_for_source(source: str, repo: str, file_path: str) -> list[dict[str, Any]]:
    line_count = count_lines(source)
    if line_count == 0:
        return []
    try:
        tree = ast.parse(source, filename=file_path)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise SourceError(f"{file_path}: cannot parse Python source: {exc}") from exc

    module_qualname = module_name(file_path)
    records: list[dict[str, Any]] = [
        {
            "repo": repo,
            "file_path": file_path,
            "kind": "module",
            "name": module_qualname.rsplit(".", 1)[-1],
            "qualname": module_qualname,
            "parent": None,
            "start_line": 1,
            "end_line": line_count,
            "doc_first_line": first_doc_line(tree),
        }
    ]

    symbol_types = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)

    def visit(node: ast.AST, parent_name: str | None, parent_kind: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, symbol_types):
                kind = (
                    "class"
                    if isinstance(child, ast.ClassDef)
                    else "method"
                    if parent_kind == "class"
                    else "function"
                )
                qualname = f"{parent_name}.{child.name}" if parent_name else child.name
                decorators = getattr(child, "decorator_list", [])
                start_line = min(
                    [child.lineno, *(decorator.lineno for decorator in decorators)]
                )
                records.append(
                    {
                        "repo": repo,
                        "file_path": file_path,
                        "kind": kind,
                        "name": child.name,
                        "qualname": qualname,
                        "parent": parent_name,
                        "start_line": start_line,
                        "end_line": child.end_lineno,
                        "doc_first_line": first_doc_line(child),
                    }
                )
                visit(child, qualname, kind)
            else:
                visit(child, parent_name, parent_kind)

    visit(tree, None, None)
    return records


class PythonASTParser:
    language = "python"
    extensions = frozenset({".py", ".pyw"})

    def parse(
        self,
        source: str,
        *,
        file_path: str,
        content_kind: ContentKind = "source",
    ) -> ParsedSource:
        content_kind = validate_content_kind(content_kind)
        try:
            records = symbols_for_source(source, repo="", file_path=file_path)
        except SourceError as exc:
            cause = exc.__cause__
            syntax_error = cause if isinstance(cause, SyntaxError) else None
            diagnostic = ParserDiagnostic(
                code="syntax_error",
                message=str(exc),
                start_line=syntax_error.lineno if syntax_error else None,
                start_column=syntax_error.offset if syntax_error else None,
                end_line=syntax_error.end_lineno if syntax_error else None,
                end_column=syntax_error.end_offset if syntax_error else None,
                raw_kind=type(cause).__name__ if cause else type(exc).__name__,
            )
            return ParsedSource(
                language=self.language,
                status="failed",
                content_kind=content_kind,
                diagnostics=(diagnostic,),
            )

        symbols = tuple(
            ParsedSymbol(
                name=record["name"],
                qualified_name=record["qualname"],
                symbol_kind=cast(SymbolKind, record["kind"]),
                parent_symbol=record["parent"],
                start_line=record["start_line"],
                end_line=record["end_line"],
                raw_kind=record["kind"],
            )
            for record in records
        )
        return ParsedSource(
            language=self.language,
            status="clean",
            content_kind=content_kind,
            symbols=symbols,
        )


__all__ = [
    "PythonASTParser",
    "SourceError",
    "count_lines",
    "decode_source",
    "first_doc_line",
    "module_name",
    "symbols_for_source",
]
