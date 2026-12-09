from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

ContentKind = Literal["source", "test", "documentation"]
ParseStatus = Literal["clean", "recovered", "failed", "unsupported"]
SymbolKind = Literal[
    "module",
    "namespace",
    "class",
    "interface",
    "enum",
    "function",
    "method",
    "constructor",
    "property",
    "type_alias",
]


@dataclass(frozen=True)
class ParsedSymbol:
    name: str
    qualified_name: str
    symbol_kind: SymbolKind
    parent_symbol: str | None
    start_line: int
    end_line: int
    raw_kind: str | None = None


@dataclass(frozen=True)
class ParserDiagnostic:
    code: str
    message: str
    start_line: int | None = None
    start_column: int | None = None
    end_line: int | None = None
    end_column: int | None = None
    raw_kind: str | None = None


@dataclass(frozen=True)
class ParsedSource:
    language: str | None
    status: ParseStatus
    content_kind: ContentKind
    symbols: tuple[ParsedSymbol, ...] = ()
    diagnostics: tuple[ParserDiagnostic, ...] = ()


def validate_content_kind(value: str) -> ContentKind:
    if value not in {"source", "test", "documentation"}:
        raise ValueError("content_kind must be 'source', 'test', or 'documentation'")
    return cast(ContentKind, value)
