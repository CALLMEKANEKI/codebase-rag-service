# Parser architecture

This document describes the parser layer. It does not enable multi-language
repository enumeration, file filtering, snapshotting, or indexing; those are
separate ingestion work.

## Registry and language support

`ParserRegistry` selects one parser by the lower-cased file extension. It does
not try another parser when parsing fails. Unknown extensions and unavailable
grammars return `unsupported` with a diagnostic.

| Language | Parser | Extensions |
| --- | --- | --- |
| Python | Python `ast` adapter | `.py`, `.pyw` |
| JavaScript | Tree-sitter JavaScript | `.js`, `.jsx`, `.mjs`, `.cjs` |
| TypeScript | Tree-sitter TypeScript | `.ts`, `.mts`, `.cts` |
| TSX | Tree-sitter TSX | `.tsx` |
| Java | Tree-sitter Java | `.java` |
| C# | Tree-sitter C# | `.cs` |

The default registry is created by `default_parser_registry()`. Grammar
bindings are loaded lazily when their parser is first used.

## Normalized parse result

Each parser returns a `ParsedSource` containing:

- `language`: the registered language identifier, or `None` when no parser is
  registered for the extension.
- `status`: `clean`, `recovered`, `failed`, or `unsupported`.
- `content_kind`: `source`, `test`, or `documentation`. The caller supplies
  this metadata; the parser does not infer it from a path.
- `symbols`: immutable `ParsedSymbol` records.
- `diagnostics`: immutable `ParserDiagnostic` records.

Each normalized symbol has `name`, `qualified_name`, `symbol_kind`,
`parent_symbol`, one-based inclusive `start_line` and `end_line`, and optional
`raw_kind` (the Python record kind or Tree-sitter node type). Normalized kinds
are `module`, `namespace`, `class`, `interface`, `enum`, `function`, `method`,
`constructor`, `property`, and `type_alias`.

Tree-sitter diagnostic columns are one-based byte columns, matching the
Tree-sitter source positions. Diagnostics retain the parser's `ERROR` or
`MISSING` code, source span, message, and raw node type.

## Parse states and recovery

- `clean`: parsing completed without syntax diagnostics. Empty input is clean.
- `recovered`: syntax diagnostics exist, but at least one well-formed
  declaration was retained. Malformed declarations are not emitted.
- `failed`: syntax diagnostics exist and no useful declaration was retained.
- `unsupported`: there is no parser for the extension, or its grammar cannot
  be loaded. This is not a parse failure and does not trigger a fallback.

The Tree-sitter adapters retain declarations outside error regions and collect
`ERROR` and `MISSING` nodes as diagnostics. The Python AST adapter preserves
the existing strict Python parsing behavior: invalid Python source returns a
failed parse result with a syntax diagnostic. The legacy
`symbols_for_source()` dictionary shape remains unchanged for existing callers.

## Adding a parser

1. Implement the `SourceParser` protocol with a stable language name,
   dotted extension set, and `parse()` method.
2. Return `ParsedSource` and normalized `ParsedSymbol` records; preserve useful
   raw node kinds and source positions.
3. Return `unsupported` with a diagnostic if the grammar is unavailable. Do
   not silently invoke another parser.
4. Register the parser in `default_parser_registry()` and reject extension
   collisions.
5. Add output-based tests for symbols, nested qualified names, diagnostics,
   recovery, empty and malformed source, and extension dispatch.
6. Update this language table and add a pinned grammar dependency when one is
   required.

## Ingestion boundary

`CodeChunk` carries the `content_kind` contract and defaults it to `source`.
The parser/chunker accepts an explicit value but does not classify paths.
Current repository enumeration and indexing remain Python-only; the parser
registry is not yet wired into multi-language ingestion.
