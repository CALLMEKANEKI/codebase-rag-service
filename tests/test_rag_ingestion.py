import argparse
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager

import pytest

from rag.cli import ingest
from rag.ingestion.clone import validate_repo_url
from rag.ingestion.filters import (
    FilterLimits,
    RepositoryLimitError,
    SourceFileChangedError,
    SourceFileTooLargeError,
    UnsafeSourcePathError,
    classify_file,
    enumerate_python_files,
    enumerate_source_files,
)
from rag.ingestion.snapshot import create_snapshot
from rag.parsing.chunking import chunk_python_source


def _create_windows_junction(link, target):
    link_path = str(link).replace("'", "''")
    target_path = str(target).replace("'", "''")
    command = (
        f"New-Item -ItemType Junction -Path '{link_path}' "
        f"-Target '{target_path}' -ErrorAction Stop | Out-Null"
    )
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        capture_output=True,
        check=False,
        text=True,
    )


def _create_windows_file_symlink(link, target):
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_symlink = kernel32.CreateSymbolicLinkW
    create_symlink.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
    create_symlink.restype = ctypes.c_ubyte
    if not create_symlink(str(link), str(target), 0x2):
        raise ctypes.WinError(ctypes.get_last_error())


def test_repo_url_only_accepts_canonical_public_github_url():
    assert validate_repo_url("https://github.com/pallets/flask") == (
        "https://github.com/pallets/flask"
    )
    for value in (
        "git@github.com:pallets/flask.git",
        "https://github.com/pallets/flask.git",
        "https://github.com/pallets/flask/",
        "https://example.com/pallets/flask",
        "https://github.com/pallets/flask/tree/main",
    ):
        with pytest.raises(ValueError):
            validate_repo_url(value)


def test_filter_includes_only_safe_python_files(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "app.py").write_text("def app():\n    return 1\n")
    (tmp_path / "src" / ".env").write_text("TOKEN=secret\n")
    (tmp_path / "src" / "private.pem").write_text("private\n")
    (tmp_path / "tests" / "test_app.py").write_text("def test_app():\n    pass\n")
    (tmp_path / "docs" / "example.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("# docs\n")

    report = enumerate_python_files(tmp_path)

    assert report.files == ["src/app.py", "tests/test_app.py"]
    assert report.file_metadata["tests/test_app.py"].category == "test"
    assert report.file_metadata["tests/test_app.py"].content_kind == "test"
    assert report.skipped["sensitive_name"] == 2
    assert report.skipped["extension"] == 1


def test_filter_skips_oversized_files_and_enforces_repository_limits(tmp_path):
    (tmp_path / "small.py").write_text("x = 1\n")
    (tmp_path / "large.py").write_text("x" * 20)
    report = enumerate_python_files(
        tmp_path, FilterLimits(max_file_bytes=10, max_total_bytes=10)
    )
    assert report.files == ["small.py"]
    assert report.skipped["file_too_large"] == 1

    with pytest.raises(RepositoryLimitError):
        enumerate_python_files(
            tmp_path, FilterLimits(max_file_bytes=100, max_total_bytes=2)
        )

    with pytest.raises(RepositoryLimitError, match="max_files=1"):
        enumerate_source_files(
            tmp_path,
            FilterLimits(max_files=1, max_file_bytes=100, max_total_bytes=100),
        )


@pytest.mark.parametrize(
    ("filename", "language"),
    [
        ("app.py", "python"),
        ("app.pyw", "python"),
        ("app.js", "javascript"),
        ("app.jsx", "javascript"),
        ("app.mjs", "javascript"),
        ("app.cjs", "javascript"),
        ("app.ts", "typescript"),
        ("app.mts", "typescript"),
        ("app.cts", "typescript"),
        ("app.tsx", "tsx"),
        ("App.java", "java"),
        ("App.cs", "c_sharp"),
    ],
)
def test_filter_accepts_registered_language_extensions(tmp_path, filename, language):
    source = tmp_path / filename
    source.write_text("source code\n", encoding="utf-8")

    report = enumerate_source_files(tmp_path)

    assert report.files == [filename]
    assert report.file_metadata[filename].language == language
    assert report.file_metadata[filename].category == "source"
    assert report.file_metadata[filename].content_kind == "source"
    assert report.processed_by_language == {language: 1}


def test_filter_classifies_test_documentation_and_unsupported_files(tmp_path):
    (tmp_path / "helper_test.py").write_text("def helper():\n    pass\n")
    (tmp_path / "README.md").write_text("# docs\n")
    (tmp_path / "notes.markdown").write_text("# notes\n")
    (tmp_path / "payload.go").write_text("package main\n")

    report = enumerate_source_files(tmp_path)

    assert report.files == ["helper_test.py"]
    assert report.file_metadata["helper_test.py"].category == "test"
    assert report.file_metadata["helper_test.py"].content_kind == "test"
    assert classify_file("README.md").category == "documentation"
    assert classify_file("payload.go").category == "unsupported"
    assert report.skipped == {"extension": 3}
    assert report.processed_by_kind == {"test": 1}
    assert report.skipped_by_kind == {"documentation": 2, "unsupported": 1}
    assert report.processed_by_language == {"python": 1}
    assert report.skipped_by_language == {"documentation": 2, "unknown": 1}


def test_filter_skips_binary_and_sensitive_source_files(tmp_path):
    binary = tmp_path / "binary.js"
    binary.write_bytes(b" " * 8192 + b"\x00" + b" " * 8192)
    (tmp_path / "id_rsa.py").write_text("token = 'private'\n", encoding="utf-8")
    (tmp_path / ".env").write_text("TOKEN=secret\n", encoding="utf-8")
    (tmp_path / "safe.cs").write_text("class Safe {}\n", encoding="utf-8")

    report = enumerate_source_files(tmp_path)

    assert report.files == ["safe.cs"]
    assert report.skipped == {"binary": 1, "sensitive_name": 2}
    assert report.skipped_by_language == {
        "javascript": 1,
        "python": 1,
        "unknown": 1,
    }


def test_filter_skips_file_symlinks_and_prunes_symlinked_directories(
    tmp_path,
):
    source = tmp_path / "source.py"
    source.write_text("value = 1\n", encoding="utf-8")
    linked_source = tmp_path / "linked.py"
    linked_source.write_text("value = 2\n", encoding="utf-8")
    linked_dir = tmp_path / "linked-dir"
    linked_dir.mkdir()
    (linked_dir / "hidden.py").write_text("value = 3\n", encoding="utf-8")
    external = tmp_path.parent / f"{tmp_path.name}-external.py"
    external.write_text("value = 4\n", encoding="utf-8")
    try:
        linked_source.unlink()
        linked_source.symlink_to(external)
        (linked_dir / "hidden.py").unlink()
        linked_dir.rmdir()
        linked_dir.symlink_to(external.parent, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Symlink creation is unavailable: {exc}")

    report = enumerate_source_files(tmp_path)

    assert report.files == ["source.py"]
    assert report.skipped == {"symlink": 1}


def test_python_compatibility_enumerator_excludes_other_languages(tmp_path):
    (tmp_path / "module.py").write_text("value = 1\n", encoding="utf-8")
    (tmp_path / "module.js").write_text("export const value = 1;\n", encoding="utf-8")
    (tmp_path / "module.ts").write_text("export const value = 1;\n", encoding="utf-8")
    (tmp_path / "Module.java").write_text("class Module {}\n", encoding="utf-8")
    (tmp_path / "Module.cs").write_text("class Module {}\n", encoding="utf-8")

    report = enumerate_python_files(tmp_path)

    assert report.files == ["module.py"]
    assert report.selected_by_language == {"python": 1}


@pytest.mark.parametrize("directory", ["tests", "Tests", "TESTS", "test", "Test"])
def test_filter_includes_test_directory_names_case_insensitively(tmp_path, directory):
    test_directory = tmp_path / directory
    test_directory.mkdir()
    (test_directory / "module.py").write_text("value = 1\n", encoding="utf-8")

    report = enumerate_source_files(tmp_path)

    relative_path = f"{directory}/module.py"
    assert report.files == [relative_path]
    assert report.file_metadata[relative_path].category == "test"
    assert report.file_metadata[relative_path].content_kind == "test"


@pytest.mark.parametrize("directory", ["docs", "Docs", "DOCS"])
def test_filter_still_excludes_documentation_directories(tmp_path, directory):
    docs_directory = tmp_path / directory
    docs_directory.mkdir()
    (docs_directory / "module.py").write_text("value = 1\n", encoding="utf-8")

    report = enumerate_source_files(tmp_path)

    assert report.files == []
    assert report.skipped == {}


def test_classification_normalizes_windows_path_separators():
    assert classify_file(r"src\helperTest.py").content_kind == "test"


@pytest.mark.parametrize(
    ("filename", "expected_kind"),
    [
        ("helperTest.py", "test"),
        ("helperTests.cs", "test"),
        ("latest.py", "source"),
        ("regular.py", "source"),
    ],
)
def test_test_file_classification_outside_excluded_directories(
    tmp_path, filename, expected_kind
):
    (tmp_path / filename).write_text("value = 1\n", encoding="utf-8")

    report = enumerate_source_files(tmp_path)

    assert report.file_metadata[filename].content_kind == expected_kind


def test_filter_accepts_empty_and_short_source_files(tmp_path):
    (tmp_path / "empty.py").write_bytes(b"")
    (tmp_path / "short.py").write_bytes(b"x")

    report = enumerate_source_files(tmp_path)

    assert report.files == ["empty.py", "short.py"]
    assert report.total_bytes == 1


@pytest.mark.parametrize(
    ("payload", "included"),
    [
        (b"a" * 99 + b"\x01", True),
        (b"a" * 98 + b"\x01\x02", False),
        (b"source\x00code", False),
    ],
)
def test_filter_binary_control_threshold_and_nul_detection(tmp_path, payload, included):
    (tmp_path / "source.py").write_bytes(payload)

    report = enumerate_source_files(tmp_path)

    assert ("source.py" in report.files) is included
    if not included:
        assert report.skipped == {"binary": 1}


def test_binary_scan_rejects_oversized_file_before_reading(tmp_path):
    from rag.ingestion.filters import _scan_source_file, open_source_file

    source = tmp_path / "large.py"
    source.write_bytes(b"x" * 20)
    with (
        open_source_file(tmp_path, "large.py") as stream,
        pytest.raises(SourceFileTooLargeError),
    ):
        _scan_source_file(stream, max_file_bytes=10)


def test_binary_scan_stops_at_max_file_bytes_when_file_grows(tmp_path):
    from rag.ingestion.filters import _scan_source_file

    source = tmp_path / "growing.py"
    source.write_bytes(b"x")
    bytes_read = 0

    class GrowingStream:
        def __init__(self, stream):
            self.stream = stream
            self.grew = False

        def fileno(self):
            return self.stream.fileno()

        def read(self, size):
            nonlocal bytes_read
            chunk = self.stream.read(size)
            bytes_read += len(chunk)
            if not self.grew:
                self.grew = True
                with source.open("ab") as append_stream:
                    append_stream.write(b"y" * 100)
            return chunk

    with (
        source.open("rb") as stream,
        pytest.raises(SourceFileTooLargeError),
    ):
        _scan_source_file(GrowingStream(stream), max_file_bytes=4)

    assert bytes_read == 5


def test_snapshot_rejects_replaced_source_file(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    path = source / "app.py"
    path.write_text("value = 1\n", encoding="utf-8")
    report = enumerate_source_files(source)
    replacement = source / "replacement.py"
    replacement.write_text("value = 2\nreplacement\n", encoding="utf-8")
    os.replace(replacement, path)

    with pytest.raises(SourceFileChangedError):
        create_snapshot(source, tmp_path / "index", commit_sha="a" * 40, report=report)

    assert not (tmp_path / "index" / "snapshot" / "app.py").exists()


@pytest.mark.parametrize(
    ("max_file_bytes", "max_total_bytes", "appended_bytes"),
    [(4, 20, 10), (20, 4, 8)],
)
def test_snapshot_enforces_limits_when_source_grows(
    tmp_path, monkeypatch, max_file_bytes, max_total_bytes, appended_bytes
):
    import rag.ingestion.snapshot as snapshot_module

    source = tmp_path / "repo"
    source.mkdir()
    path = source / "app.py"
    path.write_bytes(b"x")
    report = enumerate_source_files(
        source,
        FilterLimits(
            max_file_bytes=max_file_bytes,
            max_total_bytes=max_total_bytes,
        ),
    )

    @contextmanager
    def growing_open(root, relative, expected=None):
        source_stream = (root / relative).open("rb")

        class GrowingStream:
            grew = False

            def fileno(self):
                return source_stream.fileno()

            def read(self, size):
                chunk = source_stream.read(size)
                if not self.grew:
                    self.grew = True
                    with path.open("ab") as append_stream:
                        append_stream.write(b"y" * appended_bytes)
                return chunk

        try:
            yield GrowingStream()
        finally:
            source_stream.close()

    monkeypatch.setattr(snapshot_module, "open_source_file", growing_open)

    with pytest.raises(RepositoryLimitError):
        create_snapshot(
            source,
            tmp_path / "index",
            commit_sha="a" * 40,
            report=report,
        )

    assert not (tmp_path / "index" / "snapshot" / "app.py").exists()


def test_snapshot_rejects_symlink_replacement(tmp_path):
    source = tmp_path / "repo"
    source.mkdir()
    path = source / "app.py"
    path.write_text("value = 1\n", encoding="utf-8")
    external = tmp_path / "external.py"
    external.write_text("value = 2\n", encoding="utf-8")
    report = enumerate_source_files(source)
    path.unlink()
    try:
        path.symlink_to(external)
    except OSError as exc:
        pytest.skip(f"Symlink creation is unavailable: {exc}")

    with pytest.raises(UnsafeSourcePathError):
        create_snapshot(source, tmp_path / "index", commit_sha="a" * 40, report=report)

    assert not (tmp_path / "index" / "snapshot" / "app.py").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows file-symlink coverage")
def test_windows_rejects_file_symlink_to_outside_repository(tmp_path):
    from rag.ingestion.filters import open_source_file

    repository = tmp_path / "repo"
    repository.mkdir()
    external = tmp_path / "external.py"
    external.write_text("outside = True\n", encoding="utf-8")
    link = repository / "linked.py"
    try:
        _create_windows_file_symlink(link, external)
    except OSError as exc:
        pytest.skip(f"Windows file symlink creation unavailable: {exc}")

    with (
        pytest.raises(UnsafeSourcePathError),
        open_source_file(repository, "linked.py"),
    ):
        pass

    report = enumerate_source_files(repository)
    assert report.files == []
    assert report.skipped == {"symlink": 1}


@pytest.mark.skipif(os.name != "nt", reason="Windows junction coverage")
def test_windows_rejects_intermediate_junction_to_outside_repository(tmp_path):
    from rag.ingestion.filters import open_source_file

    repository = tmp_path / "repo"
    repository.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (external / "secret.py").write_text("outside = True\n", encoding="utf-8")
    junction = repository / "linked"
    result = _create_windows_junction(junction, external)
    if result.returncode:
        pytest.skip(f"Windows junction creation unavailable: {result.stderr}")

    with (
        pytest.raises(UnsafeSourcePathError),
        open_source_file(repository, "linked/secret.py"),
    ):
        pass

    excluded = repository / "tests"
    excluded.mkdir()
    (excluded / "secret.py").write_text("excluded = True\n", encoding="utf-8")
    internal_junction = repository / "internal-link"
    result = _create_windows_junction(internal_junction, excluded)
    if result.returncode:
        pytest.skip(f"Windows junction creation unavailable: {result.stderr}")
    with (
        pytest.raises(UnsafeSourcePathError),
        open_source_file(repository, "internal-link/secret.py"),
    ):
        pass

    report = enumerate_source_files(repository)
    assert report.files == ["tests/secret.py"]


@pytest.mark.skipif(os.name != "nt", reason="Windows junction coverage")
def test_windows_rejects_junction_replacement_between_filter_and_snapshot(tmp_path):
    repository = tmp_path / "repo"
    repository.mkdir()
    source_directory = repository / "src"
    source_directory.mkdir()
    (source_directory / "app.py").write_text("inside = True\n", encoding="utf-8")
    report = enumerate_source_files(repository)

    external = tmp_path / "external"
    external.mkdir()
    (external / "app.py").write_text("outside = True\n", encoding="utf-8")
    source_directory.rename(tmp_path / "original-src")
    result = _create_windows_junction(source_directory, external)
    if result.returncode:
        pytest.skip(f"Windows junction creation unavailable: {result.stderr}")

    with pytest.raises(UnsafeSourcePathError):
        create_snapshot(
            repository,
            tmp_path / "index",
            commit_sha="a" * 40,
            report=report,
        )

    assert not (tmp_path / "index" / "snapshot" / "src" / "app.py").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows junction coverage")
def test_windows_rejects_in_repository_junction_replacement(tmp_path):
    repository = tmp_path / "repo"
    repository.mkdir()
    source_directory = repository / "src"
    source_directory.mkdir()
    (source_directory / "app.py").write_text("inside = True\n", encoding="utf-8")
    report = enumerate_source_files(repository)

    excluded = repository / "tests"
    excluded.mkdir()
    (excluded / "app.py").write_text("excluded = True\n", encoding="utf-8")
    source_directory.rename(tmp_path / "original-src")
    result = _create_windows_junction(source_directory, excluded)
    if result.returncode:
        pytest.skip(f"Windows junction creation unavailable: {result.stderr}")

    with pytest.raises(UnsafeSourcePathError):
        create_snapshot(
            repository,
            tmp_path / "index",
            commit_sha="a" * 40,
            report=report,
        )

    assert not (tmp_path / "index" / "snapshot" / "src" / "app.py").exists()


def test_code_chunk_keeps_small_function_intact_and_exact_lines():
    source = (
        '"""module docs"""\n'
        "import os\n"
        "\n"
        "def small():\n"
        "    value = 1\n"
        "    return value\n"
    )
    chunks = chunk_python_source(
        source,
        index_id="idx_test",
        commit_sha="a" * 40,
        file_path="src/app.py",
    )
    function = next(chunk for chunk in chunks if chunk.qualname == "small")
    assert (function.start_line, function.end_line) == (4, 6)
    assert function.text == "".join(source.splitlines(keepends=True)[3:6])
    assert function.content_hash == hashlib.sha256(function.text.encode()).hexdigest()


def test_long_function_uses_overlapping_windows_and_stable_ids():
    body = "\n".join(f"    value_{i} = {i}" for i in range(140))
    source = f"def long_function():\n{body}\n    return value_139\n"
    kwargs = {
        "index_id": "idx_test",
        "commit_sha": "b" * 40,
        "file_path": "src/long.py",
    }
    first = chunk_python_source(source, **kwargs)
    second = chunk_python_source(source, **kwargs)
    windows = [chunk for chunk in first if chunk.qualname == "long_function"]
    assert len(windows) >= 3
    assert windows[0].end_line - windows[1].start_line + 1 == 10
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert all(
        chunk.text
        == "".join(
            source.splitlines(keepends=True)[chunk.start_line - 1 : chunk.end_line]
        )
        for chunk in first
    )


def test_fixed_chunking_uses_sixty_lines_with_ten_line_overlap():
    source = "".join(f"value_{i} = {i}\n" for i in range(130))
    chunks = chunk_python_source(
        source,
        index_id="idx_test",
        commit_sha="c" * 40,
        file_path="src/fixed.py",
        strategy="fixed",
    )
    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [
        (1, 60),
        (51, 110),
        (101, 130),
    ]


def test_large_class_is_split_into_header_and_methods():
    method_a = "\n".join(f"        a_{i} = {i}" for i in range(65))
    method_b = "\n".join(f"        b_{i} = {i}" for i in range(65))
    source = (
        "class Large:\n"
        "    category = 'large'\n"
        "    def first(self):\n"
        f"{method_a}\n"
        "        return a_64\n"
        "    def second(self):\n"
        f"{method_b}\n"
        "        return b_64\n"
    )
    chunks = chunk_python_source(
        source,
        index_id="idx_test",
        commit_sha="d" * 40,
        file_path="src/large.py",
    )
    assert any(chunk.symbol_kind == "class" for chunk in chunks)
    assert any(chunk.qualname == "Large.first" for chunk in chunks)
    assert any(chunk.qualname == "Large.second" for chunk in chunks)
    assert not any(
        chunk.symbol_kind == "class" and chunk.end_line == len(source.splitlines())
        for chunk in chunks
    )


def test_local_ingest_cli_writes_snapshot_manifest_and_chunks(tmp_path, capsys):
    repository = tmp_path / "repo"
    repository.mkdir()
    subprocess.run(["git", "-C", str(repository), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.name", "RAG Test"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repository), "config", "user.email", "rag@example.invalid"],
        check=True,
    )
    source_file = repository / "src" / "app.py"
    source_file.parent.mkdir()
    source_file.write_text("def answer():\n    return 42\n", encoding="utf-8")
    (repository / "module.ts").write_text(
        "export const answer = 42;\n", encoding="utf-8"
    )
    (repository / "README.md").write_text("# documentation\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "."], check=True)
    subprocess.run(
        ["git", "-C", str(repository), "commit", "-m", "fixture", "-q"],
        check=True,
    )

    output = tmp_path / "index"
    args = argparse.Namespace(
        index_id="idx_test",
        output=str(output),
        local_path=str(repository),
        repo_url=None,
        ref=None,
        strategy="code",
        max_files=2_000,
        max_file_bytes=256 * 1024,
        max_total_bytes=50 * 1024 * 1024,
    )

    assert ingest(args) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    chunks = [
        json.loads(line)
        for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert manifest["stats"]["files"] == 2
    assert manifest["stats"]["chunks"] == len(chunks)
    assert manifest["stats"]["processed_by_language"] == {
        "python": 1,
        "typescript": 1,
    }
    assert manifest["stats"]["selected_by_language"] == {
        "python": 1,
        "typescript": 1,
    }
    assert manifest["stats"]["snapshotted_by_language"] == {
        "python": 1,
        "typescript": 1,
    }
    assert manifest["stats"]["chunked_by_language"] == {
        "python": 1,
        "typescript": 1,
    }
    cli_output = json.loads(capsys.readouterr().out)
    assert (
        cli_output["selected_by_language"] == manifest["stats"]["selected_by_language"]
    )
    assert (
        cli_output["snapshotted_by_language"]
        == manifest["stats"]["snapshotted_by_language"]
    )
    assert cli_output["chunked_by_language"] == manifest["stats"]["chunked_by_language"]
    assert manifest["stats"]["skipped_by_language"] == {"documentation": 1}
    assert (output / "snapshot" / "module.ts").is_file()
    assert not (output / "snapshot" / "README.md").exists()
    assert manifest["commit_sha"] == chunks[0]["commit_sha"]
    python_chunks = [chunk for chunk in chunks if chunk["file_path"] == "src/app.py"]
    assert python_chunks
    normalized_text = python_chunks[0]["text"].replace("\r\n", "\n").replace("\r", "\n")
    assert normalized_text == "def answer():\n    return 42\n"


def test_local_ingest_cli_reports_partial_parser_failures(
    tmp_path, monkeypatch, capsys
):
    from rag.cli import ingest

    repository = tmp_path / "partial-repo"
    repository.mkdir()
    (repository / "broken.py").write_text(
        "def broken(:\n    return 1\n", encoding="utf-8"
    )
    (repository / "good.ts").write_text(
        "export function answer() { return 42; }\n", encoding="utf-8"
    )
    monkeypatch.setattr("rag.cli.resolve_commit_sha", lambda _root: "a" * 40)

    output = tmp_path / "partial-index"
    args = argparse.Namespace(
        index_id="idx_partial",
        output=str(output),
        local_path=str(repository),
        repo_url=None,
        ref=None,
        strategy="code",
        max_files=2_000,
        max_file_bytes=256 * 1024,
        max_total_bytes=50 * 1024 * 1024,
    )

    assert ingest(args) == 0
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    chunks = [
        json.loads(line)
        for line in (output / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    cli_output = json.loads(capsys.readouterr().out)

    assert manifest["stats"]["parse_failures"] == 1
    assert manifest["stats"]["failed_by_language"] == {"python": 1}
    assert manifest["stats"]["failure_samples"] == [
        {"path": "broken.py", "language": "python", "code": "PARSER_ERROR"}
    ]
    assert manifest["stats"]["chunks_by_language"] == {"typescript": 2}
    assert chunks and all(chunk["file_path"] == "good.ts" for chunk in chunks)
    assert cli_output["parse_failures"] == 1
    assert cli_output["failed_by_language"] == {"python": 1}
