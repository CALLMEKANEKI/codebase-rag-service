from __future__ import annotations

import errno
import hashlib
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Literal

from rag.parsing.models import ContentKind
from rag.parsing.registry import ParserRegistry, default_parser_registry

EXCLUDED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "vendor",
    "tests",
    "test",
    "docs",
    "examples",
    "docs_src",
}
_EXCLUDED_DIRS_CASEFOLD = frozenset(name.casefold() for name in EXCLUDED_DIRS)
SENSITIVE_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    "id_rsa",
    "id_ed25519",
    "credentials.json",
    "secrets.json",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore"}
_BINARY_SCAN_BYTES = 8192
_BINARY_CONTROL_THRESHOLD = 0.01
_SUPPORTED_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyw",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".ts",
        ".mts",
        ".cts",
        ".tsx",
        ".java",
        ".cs",
    }
)

FileCategory = Literal["source", "test", "documentation", "unsupported"]


class RepositoryLimitError(ValueError):
    """Raised when a repository exceeds a configured ingestion limit."""


class UnsafeSourcePathError(OSError):
    """Raised when a source path resolves through a symlink or reparse point."""


class SourceFileChangedError(OSError):
    """Raised when a source file changes after its validated inspection."""


class SourceFileTooLargeError(OSError):
    """Raised when a source file exceeds its configured byte limit."""


class BinarySourceFileError(OSError):
    """Raised when a source file contains a NUL byte."""


class NonRegularSourcePathError(OSError):
    """Raised when a candidate path is not a regular file."""


@dataclass(frozen=True)
class FilterLimits:
    max_files: int = 2_000
    max_file_bytes: int = 256 * 1024
    max_total_bytes: int = 50 * 1024 * 1024
    allowed_extensions: frozenset[str] | None = None


@dataclass(frozen=True)
class FileClassification:
    category: FileCategory
    language: str | None
    content_kind: ContentKind | None
    fingerprint: FileFingerprint | None = None


@dataclass(frozen=True)
class FileFingerprint:
    device: int
    inode: int
    size_bytes: int
    mtime_ns: int
    ctime_ns: int
    sha256: str


@dataclass
class FilterReport:
    files: list[str] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    total_bytes: int = 0
    file_metadata: dict[str, FileClassification] = field(default_factory=dict)
    # Legacy processed counters remain aliases for files selected by filtering.
    processed_by_language: dict[str, int] = field(default_factory=dict)
    skipped_by_language: dict[str, int] = field(default_factory=dict)
    processed_by_kind: dict[str, int] = field(default_factory=dict)
    skipped_by_kind: dict[str, int] = field(default_factory=dict)
    selected_by_language: dict[str, int] = field(default_factory=dict)
    snapshotted_by_language: dict[str, int] = field(default_factory=dict)
    chunked_by_language: dict[str, int] = field(default_factory=dict)
    limits: FilterLimits = field(default_factory=FilterLimits)

    def skip(
        self,
        reason: str,
        *,
        language: str | None = None,
        category: FileCategory = "unsupported",
    ) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1
        language_key = language or "unknown"
        self.skipped_by_language[language_key] = (
            self.skipped_by_language.get(language_key, 0) + 1
        )
        self.skipped_by_kind[category] = self.skipped_by_kind.get(category, 0) + 1

    def include(
        self,
        relative: str,
        classification: FileClassification,
        fingerprint: FileFingerprint,
    ) -> None:
        classification = replace(classification, fingerprint=fingerprint)
        self.files.append(relative)
        self.file_metadata[relative] = classification
        language_key = classification.language or "unknown"
        self.selected_by_language[language_key] = (
            self.selected_by_language.get(language_key, 0) + 1
        )
        self.processed_by_language[language_key] = (
            self.processed_by_language.get(language_key, 0) + 1
        )
        self.processed_by_kind[classification.category] = (
            self.processed_by_kind.get(classification.category, 0) + 1
        )


def is_sensitive_name(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered in SENSITIVE_NAMES
        or lowered.startswith((".env.", "id_rsa", "id_ed25519"))
        or lowered.endswith(tuple(SENSITIVE_SUFFIXES))
        or "secret" in lowered
        and lowered.endswith((".json", ".yaml", ".yml", ".toml"))
    )


def _portable_path(path: str | Path) -> PurePosixPath:
    return PurePosixPath(os.fspath(path).replace("\\", "/"))


def _is_test_path(path: PurePosixPath) -> bool:
    lowered_parts = {part.casefold() for part in path.parts[:-1]}
    if lowered_parts.intersection({"test", "tests"}):
        return True

    name = path.name.casefold()
    stem = path.stem.casefold()
    return (
        name.startswith("test_")
        or stem.endswith(("_test", ".test", ".spec"))
        or path.stem.endswith(("Test", "Tests"))
    )


def classify_file(
    file_path: str | Path, registry: ParserRegistry | None = None
) -> FileClassification:
    path = _portable_path(file_path)
    lowered_name = path.name.casefold()
    if (
        path.suffix.casefold() in {".md", ".markdown"}
        or lowered_name == "readme"
        or lowered_name == "readme.md"
    ):
        return FileClassification("documentation", "documentation", "documentation")

    parser = (registry or default_parser_registry()).parser_for(path)
    if parser is None:
        return FileClassification("unsupported", None, None)

    if _is_test_path(path):
        return FileClassification("test", parser.language, "test")
    return FileClassification("source", parser.language, "source")


def _is_reparse_point(info: os.stat_result) -> bool:
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(info, "st_file_attributes", 0) & reparse_flag)


def _is_symlink_or_reparse(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return True
    return stat.S_ISLNK(info.st_mode) or _is_reparse_point(info)


def _is_regular_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and not _is_reparse_point(info)


def _same_file_state(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        stat.S_ISREG(left.st_mode)
        and stat.S_ISREG(right.st_mode)
        and not _is_reparse_point(left)
        and not _is_reparse_point(right)
        and left.st_dev == right.st_dev
        and left.st_ino == right.st_ino
        and left.st_size == right.st_size
        and left.st_mtime_ns == right.st_mtime_ns
        and left.st_ctime_ns == right.st_ctime_ns
    )


def _matches_fingerprint(info: os.stat_result, fingerprint: FileFingerprint) -> bool:
    return (
        _is_regular_file(info)
        and info.st_dev == fingerprint.device
        and info.st_ino == fingerprint.inode
        and info.st_size == fingerprint.size_bytes
        and info.st_mtime_ns == fingerprint.mtime_ns
        and info.st_ctime_ns == fingerprint.ctime_ns
    )


def matches_file_fingerprint(
    info: os.stat_result, fingerprint: FileFingerprint
) -> bool:
    """Check that an open file handle still matches its inspected identity."""
    return _matches_fingerprint(info, fingerprint)


def _unsafe_path_error(message: str) -> UnsafeSourcePathError:
    return UnsafeSourcePathError(errno.ELOOP, message)


def _not_regular_file_error() -> OSError:
    return NonRegularSourcePathError(errno.EINVAL, "Source path is not a regular file")


def _open_posix_source_file(root: Path, parts: tuple[str, ...]) -> BinaryIO:
    directory_flags = (
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    )
    file_flags = (
        os.O_RDONLY
        | os.O_NOFOLLOW
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    directory_fds: list[int] = []
    file_fd: int | None = None
    try:
        current_fd = os.open(root, directory_flags)
        directory_fds.append(current_fd)
        for component in parts[:-1]:
            current_fd = os.open(component, directory_flags, dir_fd=current_fd)
            directory_fds.append(current_fd)
        file_fd = os.open(parts[-1], file_flags, dir_fd=current_fd)
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise _unsafe_path_error("Source path contains a symlink") from exc
        raise
    finally:
        for directory_fd in reversed(directory_fds):
            os.close(directory_fd)
    assert file_fd is not None
    try:
        return os.fdopen(file_fd, "rb")
    except BaseException:
        os.close(file_fd)
        raise


def _windows_final_path(handle: int) -> str:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_final_path = kernel32.GetFinalPathNameByHandleW
    get_final_path.argtypes = [
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    get_final_path.restype = ctypes.c_uint
    buffer = ctypes.create_unicode_buffer(32768)
    length = get_final_path(handle, buffer, len(buffer), 0)
    if length == 0 or length >= len(buffer):
        raise ctypes.WinError(ctypes.get_last_error())
    path = buffer.value
    if path.startswith("\\\\?\\UNC\\"):
        path = "\\\\" + path[8:]
    elif path.startswith("\\\\?\\"):
        path = path[4:]
    return os.path.normcase(os.path.abspath(path))


def _windows_handle_file_attributes(handle: int) -> int:
    import ctypes

    class FileTime(ctypes.Structure):
        _fields_ = [("low", ctypes.c_uint32), ("high", ctypes.c_uint32)]

    class ByHandleFileInformation(ctypes.Structure):
        _fields_ = [
            ("attributes", ctypes.c_uint32),
            ("creation_time", FileTime),
            ("access_time", FileTime),
            ("write_time", FileTime),
            ("volume_serial", ctypes.c_uint32),
            ("size_high", ctypes.c_uint32),
            ("size_low", ctypes.c_uint32),
            ("links", ctypes.c_uint32),
            ("file_index_high", ctypes.c_uint32),
            ("file_index_low", ctypes.c_uint32),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_info = kernel32.GetFileInformationByHandle
    get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ByHandleFileInformation),
    ]
    get_info.restype = ctypes.c_int
    info = ByHandleFileInformation()
    if not get_info(handle, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    return info.attributes


def _windows_nt_open_relative(
    parent_handle: int,
    name: str,
    *,
    directory: bool,
    disallow_reparse: bool = True,
) -> int:
    import ctypes

    class UnicodeString(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ushort),
            ("maximum_length", ctypes.c_ushort),
            ("buffer", ctypes.c_wchar_p),
        ]

    class ObjectAttributes(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("root_directory", ctypes.c_void_p),
            ("object_name", ctypes.POINTER(UnicodeString)),
            ("attributes", ctypes.c_uint32),
            ("security_descriptor", ctypes.c_void_p),
            ("security_quality_of_service", ctypes.c_void_p),
        ]

    class IoStatusBlock(ctypes.Structure):
        _fields_ = [
            ("status", ctypes.c_void_p),
            ("information", ctypes.c_void_p),
        ]

    name_buffer = ctypes.create_unicode_buffer(name)
    unicode_name = UnicodeString(
        len(name) * 2,
        ctypes.sizeof(name_buffer),
        ctypes.cast(name_buffer, ctypes.c_wchar_p),
    )
    attributes = ObjectAttributes(
        ctypes.sizeof(ObjectAttributes),
        parent_handle,
        ctypes.pointer(unicode_name),
        0x0040 | (0x1000 if disallow_reparse else 0),
        None,
        None,
    )
    io_status = IoStatusBlock()
    file_handle = ctypes.c_void_p()
    nt_create_file = ctypes.WinDLL("ntdll").NtCreateFile
    nt_create_file.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_uint32,
        ctypes.POINTER(ObjectAttributes),
        ctypes.POINTER(IoStatusBlock),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    nt_create_file.restype = ctypes.c_long
    desired_access = 0x001000A0 if directory else 0x00100081
    create_options = (0x00000001 if directory else 0x00000040) | 0x20 | 0x00200000
    status = nt_create_file(
        ctypes.byref(file_handle),
        desired_access,
        ctypes.byref(attributes),
        ctypes.byref(io_status),
        None,
        0x00000080,
        0x00000001,
        0x00000001,
        create_options,
        None,
        0,
    )
    if status < 0:
        unsigned_status = status & 0xFFFFFFFF
        if unsigned_status in {
            0x8000002D,
            0xC0000279,
            0xC000050B,
        }:
            raise _unsafe_path_error("Source path contains a reparse point")
        status_to_error = ctypes.WinDLL("ntdll").RtlNtStatusToDosError
        status_to_error.argtypes = [ctypes.c_long]
        status_to_error.restype = ctypes.c_uint32
        raise ctypes.WinError(
            status_to_error(status),
            f"NtCreateFile failed with NTSTATUS 0x{unsigned_status:08X}",
        )
    if not file_handle.value:
        raise OSError("NtCreateFile returned an empty handle")
    return file_handle.value


def _windows_open_component(parent_handle: int, name: str, *, directory: bool) -> int:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.c_void_p]
    close_handle.restype = ctypes.c_int
    try:
        return _windows_nt_open_relative(parent_handle, name, directory=directory)
    except FileNotFoundError:
        handle = _windows_nt_open_relative(
            parent_handle,
            name,
            directory=directory,
            disallow_reparse=False,
        )
        try:
            attributes = _windows_handle_file_attributes(handle)
        finally:
            close_handle(handle)
        if attributes & 0x400:
            raise _unsafe_path_error("Source path contains a reparse point")
        raise


def _open_windows_source_file(root: Path, parts: tuple[str, ...]) -> BinaryIO:
    import ctypes
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [ctypes.c_void_p]
    close_handle.restype = ctypes.c_int
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    create_file.restype = ctypes.c_void_p
    invalid_handle = ctypes.c_void_p(-1).value
    root_handle = create_file(
        str(root),
        0x001000A0,
        0x00000001,
        None,
        3,
        0x00200000 | 0x02000000,
        None,
    )
    if root_handle in {None, invalid_handle}:
        raise ctypes.WinError(ctypes.get_last_error())

    directory_handles = [root_handle]
    current_handle = root_handle
    file_handle: int | None = None
    file_descriptor: int | None = None
    try:
        root_attributes = _windows_handle_file_attributes(root_handle)
        if root_attributes & 0x400 or not root_attributes & 0x10:
            raise _unsafe_path_error(
                "Repository root is a reparse point or not a directory"
            )
        root_path = os.path.normcase(os.path.abspath(root))
        if _windows_final_path(root_handle) != root_path:
            raise _unsafe_path_error("Repository root changed while opening")

        for component in parts[:-1]:
            next_handle = _windows_open_component(
                current_handle, component, directory=True
            )
            directory_handles.append(next_handle)
            attributes = _windows_handle_file_attributes(next_handle)
            if attributes & 0x400 or not attributes & 0x10:
                raise _unsafe_path_error(
                    "Source path contains a reparse point or non-directory"
                )
            current_handle = next_handle

        file_handle = _windows_open_component(
            current_handle, parts[-1], directory=False
        )
        if _windows_handle_file_attributes(file_handle) & 0x400:
            raise _unsafe_path_error("Source file is a reparse point")
        final_path = _windows_final_path(file_handle)
        try:
            contained = os.path.commonpath((root_path, final_path)) == root_path
        except ValueError:
            contained = False
        if not contained:
            raise _unsafe_path_error("Resolved source path escapes repository root")
        file_descriptor = msvcrt.open_osfhandle(
            file_handle, os.O_RDONLY | getattr(os, "O_BINARY", 0)
        )
        file_handle = None
        stream = os.fdopen(file_descriptor, "rb")
        file_descriptor = None
        return stream
    finally:
        if file_handle is not None:
            close_handle(file_handle)
        if file_descriptor is not None:
            os.close(file_descriptor)
        for directory_handle in reversed(directory_handles):
            close_handle(directory_handle)


def _open_fallback_source_file(root: Path, parts: tuple[str, ...]) -> BinaryIO:
    path = root.joinpath(*parts)
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or _is_reparse_point(before):
        raise _unsafe_path_error("Source path contains a symlink")
    if not _is_regular_file(before):
        raise _not_regular_file_error()
    file_descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        stream = os.fdopen(file_descriptor, "rb")
    except BaseException:
        os.close(file_descriptor)
        raise
    try:
        opened = os.fstat(stream.fileno())
        after = path.lstat()
        if not _same_file_state(opened, after):
            raise SourceFileChangedError("Source path changed while opening")
        return stream
    except BaseException:
        stream.close()
        raise


@contextmanager
def open_source_file(
    root: str | Path,
    relative: str,
    expected: FileFingerprint | None = None,
) -> Iterator[BinaryIO]:
    """Open one repository file without following its final symlink."""
    root_path = Path(root).resolve(strict=True)
    portable = _portable_path(relative)
    parts = portable.parts
    if (
        portable.is_absolute()
        or not parts
        or (os.name == "nt" and any(":" in part for part in parts))
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise _unsafe_path_error("Unsafe relative source path")

    if os.name == "nt":
        stream = _open_windows_source_file(root_path, parts)
    elif (
        os.name == "posix"
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
    ):
        stream = _open_posix_source_file(root_path, parts)
    else:
        stream = _open_fallback_source_file(root_path, parts)

    try:
        info = os.fstat(stream.fileno())
        if _is_reparse_point(info):
            raise _unsafe_path_error("Source path is a reparse point")
        if not stat.S_ISREG(info.st_mode):
            raise _not_regular_file_error()
        if expected is not None and not _matches_fingerprint(info, expected):
            raise SourceFileChangedError("Source file changed after filtering")
        yield stream
    finally:
        stream.close()


def _scan_source_file(
    stream: BinaryIO, max_file_bytes: int
) -> tuple[bool, FileFingerprint]:
    initial = os.fstat(stream.fileno())
    if not _is_regular_file(initial):
        raise _not_regular_file_error()
    if initial.st_size > max_file_bytes:
        raise SourceFileTooLargeError("Source file exceeds max_file_bytes")

    digest = hashlib.sha256()
    total_bytes = 0
    control_bytes = 0
    while True:
        remaining = max_file_bytes + 1 - total_bytes
        if remaining <= 0:
            raise SourceFileTooLargeError("Source file grew beyond max_file_bytes")
        chunk = stream.read(min(_BINARY_SCAN_BYTES, remaining))
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_file_bytes:
            raise SourceFileTooLargeError("Source file grew beyond max_file_bytes")
        digest.update(chunk)
        if b"\x00" in chunk:
            raise BinarySourceFileError(errno.EILSEQ, "Source file contains a NUL")
        control_bytes += sum(
            byte < 32 and byte not in {8, 9, 10, 12, 13} for byte in chunk
        )

    final = os.fstat(stream.fileno())
    if not _same_file_state(initial, final) or total_bytes != initial.st_size:
        raise SourceFileChangedError("Source file changed during inspection")
    binary = total_bytes > 0 and control_bytes / total_bytes > _BINARY_CONTROL_THRESHOLD
    fingerprint = FileFingerprint(
        device=final.st_dev,
        inode=final.st_ino,
        size_bytes=total_bytes,
        mtime_ns=final.st_mtime_ns,
        ctime_ns=final.st_ctime_ns,
        sha256=digest.hexdigest(),
    )
    return binary, fingerprint


def enumerate_source_files(
    repo_root: str | Path,
    limits: FilterLimits | None = None,
    registry: ParserRegistry | None = None,
) -> FilterReport:
    """Return safe source paths and a filtering summary."""
    root = Path(repo_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Repository root is not a directory: {root}")
    limits = limits or FilterLimits()
    registry = registry or default_parser_registry()
    supported_extensions = {
        extension
        for extension in _SUPPORTED_EXTENSIONS
        if registry.parser_for(f"source{extension}") is not None
    }
    if limits.allowed_extensions is not None:
        allowed_extensions = {
            extension.lower() for extension in limits.allowed_extensions
        }.intersection(supported_extensions)
    else:
        allowed_extensions = supported_extensions
    report = FilterReport(limits=limits)

    for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(
            name
            for name in dirs
            if name.casefold() not in _EXCLUDED_DIRS_CASEFOLD
            and not _is_symlink_or_reparse(current_path / name)
        )
        for name in sorted(names):
            path = current_path / name
            classification = classify_file(path, registry)
            if is_sensitive_name(name):
                report.skip(
                    "sensitive_name",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            if (
                classification.category in {"documentation", "unsupported"}
                or path.suffix.lower() not in allowed_extensions
            ):
                report.skip(
                    "extension",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            relative = path.relative_to(root).as_posix()
            relative_parts = PurePosixPath(relative).parts
            if relative.startswith("/") or ".." in relative_parts:
                report.skip(
                    "unsafe_path",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            try:
                with open_source_file(root, relative) as stream:
                    binary, fingerprint = _scan_source_file(
                        stream, limits.max_file_bytes
                    )
            except UnsafeSourcePathError:
                report.skip(
                    "symlink",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            except NonRegularSourcePathError:
                report.skip(
                    "unsafe_path",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            except BinarySourceFileError:
                report.skip(
                    "binary",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            except SourceFileTooLargeError:
                report.skip(
                    "file_too_large",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            except SourceFileChangedError:
                report.skip(
                    "file_changed",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            except OSError:
                report.skip(
                    "read_error",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            if binary:
                report.skip(
                    "binary",
                    language=classification.language,
                    category=classification.category,
                )
                continue
            if len(report.files) + 1 > limits.max_files:
                raise RepositoryLimitError(
                    f"Repository exceeds max_files={limits.max_files}"
                )
            if report.total_bytes + fingerprint.size_bytes > limits.max_total_bytes:
                raise RepositoryLimitError(
                    f"Repository exceeds max_total_bytes={limits.max_total_bytes}"
                )
            report.include(relative, classification, fingerprint)
            report.total_bytes += fingerprint.size_bytes

    report.files.sort()
    return report


def enumerate_python_files(
    repo_root: str | Path, limits: FilterLimits | None = None
) -> FilterReport:
    """Return only Python files while preserving the original helper contract."""
    limits = limits or FilterLimits()
    python_limits = replace(
        limits,
        allowed_extensions=(
            frozenset({".py"})
            if limits.allowed_extensions is None
            else frozenset(
                extension.lower()
                for extension in limits.allowed_extensions
                if extension.lower() == ".py"
            )
        ),
    )
    return enumerate_source_files(repo_root, python_limits)
