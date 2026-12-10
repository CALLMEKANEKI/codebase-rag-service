from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from rag.parsing.models import (
    ContentKind,
    ParsedSource,
    ParsedSymbol,
    ParserDiagnostic,
    ParseStatus,
    SymbolKind,
    validate_content_kind,
)
from rag.parsing.registry import ParserUnavailableError


@dataclass(frozen=True)
class _Grammar:
    language: str
    extensions: frozenset[str]
    module: str
    factory: str
    declaration_kinds: dict[str, str]
    constructor_nodes: frozenset[str] = frozenset()
    field_nodes: frozenset[str] = frozenset()
    namespace_nodes: frozenset[str] = frozenset()
    type_alias_nodes: frozenset[str] = frozenset()
    java_field_declarations: bool = False
    csharp_field_declarations: bool = False
    callable_variable_declarations: bool = False


class TreeSitterParser:
    def __init__(self, grammar: _Grammar) -> None:
        self.language = grammar.language
        self.extensions = grammar.extensions
        self._grammar = grammar
        self._language: Any | None = None
        self._language_lock = threading.Lock()

    def _get_language(self) -> Any:
        if self._language is None:
            with self._language_lock:
                if self._language is None:
                    try:
                        tree_sitter = importlib.import_module("tree_sitter")
                        module = importlib.import_module(self._grammar.module)
                        factory = getattr(module, self._grammar.factory)
                        self._language = tree_sitter.Language(factory())
                    except (ImportError, AttributeError, TypeError, ValueError) as exc:
                        raise ParserUnavailableError(
                            f"{self.language} grammar is unavailable: {exc}"
                        ) from exc
        return self._language

    @staticmethod
    def _position(point: Any) -> tuple[int, int]:
        return point.row + 1, point.column + 1

    def _diagnostics(self, root: Any) -> tuple[ParserDiagnostic, ...]:
        diagnostics = []
        stack = [root]
        while stack:
            node = stack.pop()
            if node.is_error or node.is_missing:
                start_line, start_column = self._position(node.start_point)
                end_line, end_column = self._position(node.end_point)
                code = "MISSING" if node.is_missing else "ERROR"
                diagnostics.append(
                    ParserDiagnostic(
                        code=code,
                        message=(
                            f"{self.language} parser found {code.lower()} "
                            f"node {node.type!r}"
                        ),
                        start_line=start_line,
                        start_column=start_column,
                        end_line=end_line,
                        end_column=end_column,
                        raw_kind=node.type,
                    )
                )
            stack.extend(reversed(node.children))
        return tuple(diagnostics)

    def _is_declaration_node(self, node: Any) -> bool:
        grammar = self._grammar
        return (
            node.type in grammar.declaration_kinds
            or node.type in grammar.constructor_nodes
            or node.type in grammar.field_nodes
            or node.type in grammar.namespace_nodes
            or node.type in grammar.type_alias_nodes
            or (
                grammar.callable_variable_declarations
                and node.type == "variable_declarator"
            )
            or (grammar.java_field_declarations and node.type == "field_declaration")
            or (grammar.csharp_field_declarations and node.type == "field_declaration")
        )

    def _has_direct_syntax_error(self, node: Any) -> bool:
        if self._has_missing_token(node):
            return True
        container_kinds = {"class", "interface", "enum"}
        is_container = (
            self._grammar.declaration_kinds.get(node.type) in container_kinds
            or node.type in self._grammar.namespace_nodes
        )
        body = node.child_by_field_name("body") if is_container else None
        stack = [(node, False)]
        while stack:
            current, in_body = stack.pop()
            if current is not node and self._is_declaration_node(current):
                continue
            if current.is_error:
                if not in_body:
                    return True
                continue
            for child in current.children:
                child_in_body = in_body or (body is not None and child.id == body.id)
                stack.append((child, child_in_body))
        return False

    def _has_missing_token(self, node: Any) -> bool:
        stack = [(node, True)]
        while stack:
            current, is_root = stack.pop()
            if current.is_missing:
                return True
            if not is_root and self._is_declaration_node(current):
                continue
            stack.extend((child, False) for child in current.children)
        return False

    @staticmethod
    def _text(source: bytes, node: Any | None) -> str | None:
        if node is None:
            return None
        return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def _node_name(self, source: bytes, node: Any) -> str | None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            name_node = next(iter(node.named_children), None)
        name = self._text(source, name_node)
        if name is None:
            return None
        return name.strip().strip("`")

    def _kind(self, node: Any, parent_kind: str | None, source: bytes) -> str | None:
        grammar = self._grammar
        if (
            grammar.callable_variable_declarations
            and node.type == "variable_declarator"
        ):
            value = node.child_by_field_name("value")
            if value is not None and value.type in {
                "arrow_function",
                "function_expression",
            }:
                return "function"
            if value is not None and value.type in {"class", "class_expression"}:
                return "class"
        if node.type in grammar.namespace_nodes:
            return "namespace"
        if node.type in grammar.type_alias_nodes:
            return "type_alias"
        if node.type in grammar.constructor_nodes:
            return "constructor"
        if node.type in grammar.field_nodes or (
            grammar.java_field_declarations and node.type == "field_declaration"
        ):
            return "property"
        kind = grammar.declaration_kinds.get(node.type)
        if kind == "function" and parent_kind in {"class", "interface"}:
            return "method"
        if kind == "method" and self._node_name(source, node) == "constructor":
            return "constructor"
        return kind

    def _append_declarations(
        self,
        node: Any,
        source: bytes,
        symbols: list[ParsedSymbol],
        *,
        parent_name: str | None = None,
        parent_kind: str | None = None,
    ) -> None:
        kind = (
            self._kind(node, parent_kind, source)
            if self._is_declaration_node(node)
            else None
        )
        name = self._node_name(source, node) if kind else None
        if (
            kind == "property"
            and node.type == "field_declaration"
            and (
                self._grammar.java_field_declarations
                or self._grammar.csharp_field_declarations
            )
        ):
            variables = []
            stack = list(reversed(node.named_children))
            while stack:
                child = stack.pop()
                if child.type == "variable_declarator":
                    variables.append(child)
                else:
                    stack.extend(reversed(child.named_children))
            for variable in variables:
                variable_name = self._node_name(source, variable)
                if variable_name and not self._has_direct_syntax_error(node):
                    self._append_symbol(
                        symbols,
                        node,
                        name=variable_name,
                        kind=kind,
                        parent_name=parent_name,
                    )
            return

        emitted_parent = parent_name
        emitted_kind = parent_kind
        if kind and name:
            if self._has_direct_syntax_error(node):
                return
            self._append_symbol(
                symbols,
                node,
                name=name,
                kind=kind,
                parent_name=parent_name,
            )
            emitted_parent = f"{parent_name}.{name}" if parent_name else name
            emitted_kind = kind

        for child in node.named_children:
            self._append_declarations(
                child,
                source,
                symbols,
                parent_name=emitted_parent,
                parent_kind=emitted_kind,
            )

    @staticmethod
    def _append_symbol(
        symbols: list[ParsedSymbol],
        node: Any,
        *,
        name: str,
        kind: str,
        parent_name: str | None,
    ) -> None:
        qualified_name = f"{parent_name}.{name}" if parent_name else name
        start_line = node.start_point.row + 1
        end_line = max(start_line, node.end_point.row + (node.end_point.column > 0))
        symbols.append(
            ParsedSymbol(
                name=name,
                qualified_name=qualified_name,
                symbol_kind=cast(SymbolKind, kind),
                parent_symbol=parent_name,
                start_line=start_line,
                end_line=end_line,
                raw_kind=node.type,
            )
        )

    def parse(
        self,
        source: str,
        *,
        file_path: str,
        content_kind: ContentKind = "source",
    ) -> ParsedSource:
        content_kind = validate_content_kind(content_kind)
        language = self._get_language()
        parser_module = importlib.import_module("tree_sitter")
        parser = parser_module.Parser(language)
        source_bytes = source.encode("utf-8")
        tree = parser.parse(source_bytes)
        diagnostics = self._diagnostics(tree.root_node)
        symbols: list[ParsedSymbol] = []
        package_node = (
            next(
                (
                    child
                    for child in tree.root_node.named_children
                    if child.type == "package_declaration"
                ),
                None,
            )
            if self._grammar.language == "java"
            else None
        )
        parent_name = None
        parent_kind = None
        if (
            package_node is not None
            and not self._has_direct_syntax_error(package_node)
            and (package_name := self._node_name(source_bytes, package_node))
        ):
            self._append_symbol(
                symbols,
                package_node,
                name=package_name,
                kind="namespace",
                parent_name=None,
            )
            parent_name = package_name
            parent_kind = "namespace"
        for child in tree.root_node.named_children:
            if child.type == "package_declaration":
                continue
            if (
                self._grammar.language == "c_sharp"
                and child.type == "file_scoped_namespace_declaration"
            ):
                self._append_declarations(
                    child,
                    source_bytes,
                    symbols,
                    parent_name=parent_name,
                    parent_kind=parent_kind,
                )
                if not self._has_direct_syntax_error(child):
                    namespace_name = self._node_name(source_bytes, child)
                    if namespace_name:
                        parent_name = (
                            f"{parent_name}.{namespace_name}"
                            if parent_name
                            else namespace_name
                        )
                        parent_kind = "namespace"
                continue
            self._append_declarations(
                child,
                source_bytes,
                symbols,
                parent_name=parent_name,
                parent_kind=parent_kind,
            )

        if tree.root_node.has_error:
            if not symbols:
                status: str = "failed"
            else:
                status = "recovered"
        else:
            status = "clean"

        if status != "failed":
            module_name = Path(file_path).stem or "<module>"
            module = ParsedSymbol(
                name=module_name,
                qualified_name=module_name,
                symbol_kind="module",
                parent_symbol=None,
                start_line=1,
                end_line=max(1, len(source.splitlines())),
                raw_kind=tree.root_node.type,
            )
            symbols.insert(0, module)

        return ParsedSource(
            language=self.language,
            status=cast(ParseStatus, status),
            content_kind=content_kind,
            symbols=tuple(symbols),
            diagnostics=diagnostics,
        )


class JavaScriptTreeSitterParser(TreeSitterParser):
    def __init__(self) -> None:
        super().__init__(
            _Grammar(
                language="javascript",
                extensions=frozenset({".js", ".jsx", ".mjs", ".cjs"}),
                module="tree_sitter_javascript",
                factory="language",
                declaration_kinds={
                    "class_declaration": "class",
                    "function_declaration": "function",
                    "generator_function_declaration": "function",
                    "method_definition": "method",
                },
                field_nodes=frozenset({"field_definition"}),
                callable_variable_declarations=True,
            )
        )


class TypeScriptTreeSitterParser(TreeSitterParser):
    def __init__(self) -> None:
        super().__init__(
            _Grammar(
                language="typescript",
                extensions=frozenset({".ts", ".mts", ".cts"}),
                module="tree_sitter_typescript",
                factory="language_typescript",
                declaration_kinds={
                    "class_declaration": "class",
                    "function_declaration": "function",
                    "generator_function_declaration": "function",
                    "function_signature": "function",
                    "interface_declaration": "interface",
                    "enum_declaration": "enum",
                    "method_definition": "method",
                    "method_signature": "method",
                },
                field_nodes=frozenset(
                    {"public_field_definition", "property_signature"}
                ),
                namespace_nodes=frozenset({"internal_module", "module"}),
                type_alias_nodes=frozenset({"type_alias_declaration"}),
                callable_variable_declarations=True,
            )
        )


class TSXTreeSitterParser(TreeSitterParser):
    def __init__(self) -> None:
        super().__init__(
            _Grammar(
                language="tsx",
                extensions=frozenset({".tsx"}),
                module="tree_sitter_typescript",
                factory="language_tsx",
                declaration_kinds={
                    "class_declaration": "class",
                    "function_declaration": "function",
                    "generator_function_declaration": "function",
                    "function_signature": "function",
                    "interface_declaration": "interface",
                    "enum_declaration": "enum",
                    "method_definition": "method",
                    "method_signature": "method",
                },
                field_nodes=frozenset(
                    {"public_field_definition", "property_signature"}
                ),
                namespace_nodes=frozenset({"internal_module", "module"}),
                type_alias_nodes=frozenset({"type_alias_declaration"}),
                callable_variable_declarations=True,
            )
        )


class JavaTreeSitterParser(TreeSitterParser):
    def __init__(self) -> None:
        super().__init__(
            _Grammar(
                language="java",
                extensions=frozenset({".java"}),
                module="tree_sitter_java",
                factory="language",
                declaration_kinds={
                    "class_declaration": "class",
                    "interface_declaration": "interface",
                    "enum_declaration": "enum",
                    "method_declaration": "method",
                },
                constructor_nodes=frozenset({"constructor_declaration"}),
                namespace_nodes=frozenset({"package_declaration"}),
                java_field_declarations=True,
            )
        )


class CSharpTreeSitterParser(TreeSitterParser):
    def __init__(self) -> None:
        super().__init__(
            _Grammar(
                language="c_sharp",
                extensions=frozenset({".cs"}),
                module="tree_sitter_c_sharp",
                factory="language",
                declaration_kinds={
                    "class_declaration": "class",
                    "record_declaration": "class",
                    "interface_declaration": "interface",
                    "enum_declaration": "enum",
                    "method_declaration": "method",
                },
                constructor_nodes=frozenset({"constructor_declaration"}),
                field_nodes=frozenset({"property_declaration", "field_declaration"}),
                namespace_nodes=frozenset(
                    {"namespace_declaration", "file_scoped_namespace_declaration"}
                ),
                type_alias_nodes=frozenset({"delegate_declaration"}),
                csharp_field_declarations=True,
            )
        )
