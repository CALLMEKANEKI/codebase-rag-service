from __future__ import annotations

from pathlib import Path
from typing import Protocol

from rag.parsing.models import (
    ContentKind,
    ParsedSource,
    ParserDiagnostic,
    validate_content_kind,
)


class SourceParser(Protocol):
    language: str
    extensions: frozenset[str]

    def parse(
        self,
        source: str,
        *,
        file_path: str,
        content_kind: ContentKind = "source",
    ) -> ParsedSource: ...


class ParserUnavailableError(RuntimeError):
    """Raised when a registered parser's grammar cannot be loaded."""


class ParserRegistry:
    def __init__(self) -> None:
        self._by_extension: dict[str, SourceParser] = {}

    def register(self, parser: SourceParser) -> None:
        extensions = {extension.lower() for extension in parser.extensions}
        if not extensions or any(
            not extension.startswith(".") for extension in extensions
        ):
            raise ValueError("parser extensions must be non-empty dotted suffixes")
        duplicates = extensions.intersection(self._by_extension)
        if duplicates:
            raise ValueError(
                f"Parser extensions already registered: {', '.join(sorted(duplicates))}"
            )
        self._by_extension.update({extension: parser for extension in extensions})

    def parser_for(self, file_path: str | Path) -> SourceParser | None:
        return self._by_extension.get(Path(file_path).suffix.lower())

    def parse(
        self,
        source: str,
        *,
        file_path: str,
        content_kind: ContentKind = "source",
    ) -> ParsedSource:
        content_kind = validate_content_kind(content_kind)
        parser = self.parser_for(file_path)
        if parser is None:
            extension = Path(file_path).suffix.lower() or "<no extension>"
            return ParsedSource(
                language=None,
                status="unsupported",
                content_kind=content_kind,
                diagnostics=(
                    ParserDiagnostic(
                        code="unsupported_language",
                        message=f"No parser is registered for {extension}",
                    ),
                ),
            )
        try:
            return parser.parse(
                source,
                file_path=file_path,
                content_kind=content_kind,
            )
        except ParserUnavailableError as exc:
            return ParsedSource(
                language=parser.language,
                status="unsupported",
                content_kind=content_kind,
                diagnostics=(
                    ParserDiagnostic(
                        code="parser_unavailable",
                        message=str(exc),
                    ),
                ),
            )


def default_parser_registry() -> ParserRegistry:
    from rag.parsing.python_ast import PythonASTParser
    from rag.parsing.tree_sitter import (
        CSharpTreeSitterParser,
        JavaScriptTreeSitterParser,
        JavaTreeSitterParser,
        TSXTreeSitterParser,
        TypeScriptTreeSitterParser,
    )

    registry = ParserRegistry()
    for parser in (
        PythonASTParser(),
        JavaScriptTreeSitterParser(),
        TypeScriptTreeSitterParser(),
        TSXTreeSitterParser(),
        JavaTreeSitterParser(),
        CSharpTreeSitterParser(),
    ):
        registry.register(parser)
    return registry
