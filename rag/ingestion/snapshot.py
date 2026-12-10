from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from rag.ingestion.clone import resolve_commit_sha
from rag.ingestion.filters import (
    FilterReport,
    RepositoryLimitError,
    SourceFileChangedError,
    enumerate_source_files,
    matches_file_fingerprint,
    open_source_file,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_snapshot(
    source_root: str | Path,
    index_root: str | Path,
    *,
    repo_url: str | None = None,
    commit_sha: str | None = None,
    report: FilterReport | None = None,
) -> dict:
    """Copy the filtered source corpus and write a content-hash manifest."""
    source = Path(source_root).resolve(strict=True)
    destination = Path(index_root).resolve()
    if source == destination or source in destination.parents:
        raise ValueError(
            "Snapshot destination must not be inside the source repository"
        )
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Index directory is not empty: {destination}")
    report = report or enumerate_source_files(source)
    commit_sha = commit_sha or resolve_commit_sha(source)
    snapshot_root = destination / "snapshot"
    snapshot_root.mkdir(parents=True, exist_ok=True)

    entries = []
    snapshotted_by_language: dict[str, int] = {}
    copied_total = 0
    report.snapshotted_by_language = {}
    for relative in report.files:
        metadata = report.file_metadata.get(relative)
        fingerprint = metadata.fingerprint if metadata is not None else None
        if fingerprint is None:
            raise SourceFileChangedError(
                f"Missing filtering fingerprint for source file: {relative}"
            )
        if fingerprint.size_bytes > report.limits.max_file_bytes:
            raise RepositoryLimitError(
                f"Repository exceeds max_file_bytes={report.limits.max_file_bytes}"
            )
        if copied_total + fingerprint.size_bytes > report.limits.max_total_bytes:
            raise RepositoryLimitError(
                f"Repository exceeds max_total_bytes={report.limits.max_total_bytes}"
            )
        target = snapshot_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        copied_size = 0
        target_created = False
        try:
            with open_source_file(
                source, relative, expected=fingerprint
            ) as source_stream:
                before = os.fstat(source_stream.fileno())
                with target.open("xb") as target_stream:
                    target_created = True
                    while True:
                        chunk = source_stream.read(1024 * 1024)
                        if not chunk:
                            break
                        copied_size += len(chunk)
                        if copied_size > report.limits.max_file_bytes:
                            raise RepositoryLimitError(
                                "Source file grew beyond max_file_bytes during snapshot"
                            )
                        if copied_total + copied_size > report.limits.max_total_bytes:
                            raise RepositoryLimitError(
                                "Repository grew beyond max_total_bytes during snapshot"
                            )
                        digest.update(chunk)
                        target_stream.write(chunk)
                after = os.fstat(source_stream.fileno())
                if (
                    not matches_file_fingerprint(before, fingerprint)
                    or not matches_file_fingerprint(after, fingerprint)
                    or copied_size != fingerprint.size_bytes
                    or digest.hexdigest() != fingerprint.sha256
                ):
                    raise SourceFileChangedError(
                        f"Source file changed while snapshotting: {relative}"
                    )
        except BaseException:
            if target_created:
                target.unlink(missing_ok=True)
            raise

        copied_total += copied_size
        if metadata is not None and metadata.language is not None:
            language = metadata.language
            snapshotted_by_language[language] = (
                snapshotted_by_language.get(language, 0) + 1
            )
            report.snapshotted_by_language[language] = (
                report.snapshotted_by_language.get(language, 0) + 1
            )
        entry: dict[str, str | int | None] = {
            "path": relative,
            "size_bytes": copied_size,
            "sha256": digest.hexdigest(),
        }
        if metadata is not None:
            entry["language"] = metadata.language
            entry["content_kind"] = metadata.content_kind
        entries.append(entry)

    manifest = {
        "version": 1,
        "repo_url": repo_url,
        "commit_sha": commit_sha,
        "files": entries,
        "stats": {
            "files": len(entries),
            "selected_by_language": report.selected_by_language,
            "snapshotted_by_language": snapshotted_by_language,
            "chunked_by_language": report.chunked_by_language,
            "total_bytes": copied_total,
            "skipped": report.skipped,
            "processed_by_language": report.processed_by_language,
            "skipped_by_language": report.skipped_by_language,
            "processed_by_kind": report.processed_by_kind,
            "skipped_by_kind": report.skipped_by_kind,
        },
    }
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
    return manifest
