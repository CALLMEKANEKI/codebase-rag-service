from pathlib import Path
from typing import Any

from rag.parsing.python_ast import (
    SourceError,
    count_lines,
    decode_source,
    first_doc_line,
    module_name,
    symbols_for_source,
)

__all__ = [
    "SourceError",
    "build_symbols",
    "count_lines",
    "decode_source",
    "first_doc_line",
    "module_name",
    "symbols_for_source",
]


def build_symbols(repo_root: str | Path, repo: str, file_paths: list[str]):
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    empty_files: list[str] = []
    records_by_file: dict[str, list[dict[str, Any]]] = {}
    for file_path in file_paths:
        try:
            source = decode_source(
                (Path(repo_root) / file_path).read_bytes(), file_path
            )
            file_records = symbols_for_source(source, repo, file_path)
        except (OSError, SourceError) as exc:
            errors.append(str(exc))
            continue
        if count_lines(source) == 0:
            empty_files.append(file_path)
        records.extend(file_records)
        records_by_file[file_path] = file_records
    return records, records_by_file, empty_files, errors
