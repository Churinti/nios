# ruff: noqa: E501, PLR0912, TRY003
"""Anti-TOCTOU module-tree verification (P7, Passo 1).

Verifies a module directory immediately before spawn: rejects symlinks that
escape the root, special files, oversize trees, and checksum mismatches.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

MAX_MODULE_BYTES = 50 * 1024 * 1024  # 50 MiB


class TreeVerificationError(Exception):
    """Raised when a module tree fails verification."""


def _canonical_checksum(root: Path) -> str:
    """SHA-256 over sorted relative paths + file contents + exec bits."""
    h = hashlib.sha256()
    entries: list[tuple[str, Path]] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            entries.append((rel, full))
    entries.sort(key=lambda x: x[0])
    for rel, full in entries:
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        try:
            data = full.read_bytes()
        except OSError as exc:
            raise TreeVerificationError(f"cannot read {rel}: {exc}") from exc
        h.update(data)
        try:
            mode = full.stat().st_mode
            h.update(b"\x01" if (mode & 0o111) else b"\x00")
        except OSError:
            h.update(b"\x00")
    return h.hexdigest()


def verify_module_tree(
    module_dir: str | Path,
    expected_checksum: str | None = None,
    *,
    max_bytes: int = MAX_MODULE_BYTES,
    allow_symlinks: bool = False,
) -> str:
    """Verify a module directory and return its canonical checksum.

    Raises TreeVerificationError on any violation. Must be called immediately
    before spawning the worker (anti-TOCTOU).
    """
    root = Path(module_dir)
    if not root.is_dir():
        raise TreeVerificationError(f"module dir is not a directory: {root}")

    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        # Reject symlinked directories unless explicitly allowed.
        for dname in list(dirnames):
            full = Path(dirpath) / dname
            if full.is_symlink():
                if not allow_symlinks:
                    raise TreeVerificationError(f"symlinked directory rejected: {full}")
                resolved = full.resolve()
                if not str(resolved).startswith(str(root.resolve())):
                    raise TreeVerificationError(f"symlink escapes module root: {full}")
        for fname in filenames:
            full = Path(dirpath) / fname
            if full.is_symlink():
                if not allow_symlinks:
                    raise TreeVerificationError(f"symlinked file rejected: {full}")
                resolved = full.resolve()
                if not str(resolved).startswith(str(root.resolve())):
                    raise TreeVerificationError(f"symlink escapes module root: {full}")
            # Reject special files.
            try:
                st = full.stat()
            except OSError as exc:
                raise TreeVerificationError(f"cannot stat {full}: {exc}") from exc
            import stat as _stat  # noqa: PLC0415

            if _stat.S_ISFIFO(st.st_mode) or _stat.S_ISSOCK(st.st_mode) or _stat.S_ISBLK(st.st_mode) or _stat.S_ISCHR(st.st_mode):
                raise TreeVerificationError(f"special file rejected: {full}")
            total += st.st_size
            if total > max_bytes:
                raise TreeVerificationError(f"module tree exceeds {max_bytes} bytes")

    checksum = _canonical_checksum(root)
    if expected_checksum is not None and checksum != expected_checksum:
        raise TreeVerificationError(
            f"checksum mismatch: expected {expected_checksum}, got {checksum}"
        )
    return checksum