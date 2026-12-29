"""Local copy of signed bodies. The send path does not depend on this file.

The layout follows the same rules as the runtime local store: a per-user
path beside that store, mode 0700 directories, mode 0600 files, the schema
created on open, a short retry when the database is locked, and an
unreadable row reported instead of a crash. This module does not import
the runtime.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class LocalFileError(Exception):
    """The local signed-body file could not be read or written."""


_SHARED_DIRECTORIES = (
    Path("/"),
    Path("/tmp"),
    Path("/var/tmp"),
    Path("/dev/shm"),
    Path("/home"),
)

_SQLITE_HEADER = b"SQLite format 3\x00"
_BUSY_TIMEOUT_MS = 5000
_WRITE_ATTEMPTS = 3
_WRITE_ERROR = "Could not write the local signed body."


@dataclass(frozen=True)
class UnreadableSignedBody:
    """A row compare must report. The name is the event hash, or the row id."""

    name: str


@dataclass(frozen=True)
class SignedBodyRow:
    event_hash: str
    body: bytes
    signature: str
    signed_body_hash: str
    signature_hash: str
    agent_public_key: str | None
    hash_version: int | None = None


def default_signed_body_path() -> Path:
    """Per-user file beside the runtime store, under the user's home."""
    return Path.home() / ".local" / "state" / "audifact-sdk" / "signed-bodies.sqlite"


class SignedBodyStore:
    """One SQLite row per event hash. The first saved row stays."""

    def __init__(self, path: Path | str):
        self.path = Path(path).expanduser()
        if not self.path.is_absolute():
            self.path = Path.cwd() / self.path
        self._thread_lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None

    def close(self) -> None:
        if not self._thread_lock.acquire(timeout=1):
            return
        try:
            self._drop_connection()
        finally:
            self._thread_lock.release()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            return

    def rows(self) -> list[SignedBodyRow | UnreadableSignedBody]:
        def work(conn: sqlite3.Connection) -> list[SignedBodyRow | UnreadableSignedBody]:
            found = conn.execute(
                """
                SELECT rowid, event_hash, body, signature, signed_body_hash,
                       signature_hash, agent_public_key, hash_version
                FROM signed_bodies
                ORDER BY event_hash
                """
            ).fetchall()
            return [_read_row(row) for row in found]

        return self._run(work)

    def remember(
        self,
        *,
        event_hash: str,
        body: bytes,
        signature: str,
        signed_body_hash: str,
        signature_hash: str,
        agent_public_key: str | None,
        hash_version: int | None = None,
    ) -> None:
        """Save the first row for this event hash. A later call keeps that row."""

        def work(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT OR IGNORE INTO signed_bodies (
                    event_hash, body, signature, signed_body_hash,
                    signature_hash, agent_public_key, hash_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_hash,
                    body,
                    signature,
                    signed_body_hash,
                    signature_hash,
                    agent_public_key,
                    hash_version,
                ),
            )

        self._run(work)

    def _run(self, work):
        with self._thread_lock:
            for attempt in range(_WRITE_ATTEMPTS):
                try:
                    return self._run_once(work)
                except sqlite3.OperationalError:
                    self._rollback()
                    self._drop_connection()
                    if attempt + 1 == _WRITE_ATTEMPTS:
                        raise LocalFileError(_WRITE_ERROR) from None
            raise LocalFileError(_WRITE_ERROR)

    def _run_once(self, work):
        try:
            conn = self._connection()
            self._chmod_files()
            conn.execute("BEGIN IMMEDIATE")
        except LocalFileError:
            raise
        except sqlite3.OperationalError:
            raise
        except sqlite3.Error:
            self._drop_connection()
            raise LocalFileError(_WRITE_ERROR) from None
        try:
            result = work(conn)
            conn.execute("COMMIT")
        except LocalFileError:
            self._rollback()
            raise
        except sqlite3.OperationalError:
            raise
        except sqlite3.Error:
            self._rollback()
            self._drop_connection()
            raise LocalFileError(_WRITE_ERROR) from None
        except Exception:
            self._rollback()
            raise
        self._chmod_files()
        return result

    def _connection(self) -> sqlite3.Connection:
        self._ensure_directory()
        if self._conn is not None:
            return self._conn
        self._require_database_file()
        try:
            conn = sqlite3.connect(
                self.path,
                timeout=_BUSY_TIMEOUT_MS / 1000,
                isolation_level=None,
                check_same_thread=False,
            )
        except sqlite3.OperationalError:
            self._chmod_files()
            raise
        except sqlite3.Error:
            self._chmod_files()
            raise LocalFileError(_WRITE_ERROR) from None
        self._chmod_files()
        try:
            conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode=WAL")
            self._ensure_schema(conn)
            self._chmod_files()
        except sqlite3.OperationalError:
            conn.close()
            self._chmod_files()
            raise
        except sqlite3.Error:
            conn.close()
            self._chmod_files()
            raise LocalFileError(_WRITE_ERROR) from None
        except LocalFileError:
            conn.close()
            self._chmod_files()
            raise
        self._conn = conn
        return conn

    def _drop_connection(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            self._chmod_files()

    def _rollback(self) -> None:
        if self._conn is None:
            return
        try:
            self._conn.execute("ROLLBACK")
        except sqlite3.Error:
            self._drop_connection()

    def _ensure_directory(self) -> None:
        directory = self.path.parent
        if directory.exists() and not directory.is_dir():
            raise LocalFileError(_WRITE_ERROR)
        missing: list[Path] = []
        cursor = directory
        while not cursor.exists():
            missing.append(cursor)
            if cursor.parent == cursor:
                break
            cursor = cursor.parent
        for path in reversed(missing):
            try:
                path.mkdir(mode=0o700)
            except FileExistsError:
                continue
            except OSError:
                raise LocalFileError(_WRITE_ERROR) from None
            self._chmod_directory(path)

    def _chmod_directory(self, directory: Path) -> None:
        if not _may_restrict(directory):
            return
        try:
            os.chmod(directory, 0o700)
        except OSError:
            raise LocalFileError(_WRITE_ERROR) from None

    def _require_database_file(self) -> None:
        if not self.path.exists():
            return
        if not self.path.is_file():
            raise LocalFileError(_WRITE_ERROR)
        try:
            size = self.path.stat().st_size
        except OSError:
            raise LocalFileError(_WRITE_ERROR) from None
        if size == 0:
            return
        try:
            with self.path.open("rb") as handle:
                header = handle.read(16)
        except OSError:
            raise LocalFileError(_WRITE_ERROR) from None
        if header != _SQLITE_HEADER:
            raise LocalFileError(_WRITE_ERROR)

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signed_bodies (
                event_hash TEXT PRIMARY KEY,
                body BLOB NOT NULL,
                signature TEXT NOT NULL,
                signed_body_hash TEXT NOT NULL,
                signature_hash TEXT NOT NULL,
                agent_public_key TEXT,
                hash_version INTEGER
            )
            """
        )
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(signed_bodies)")
        }
        if "hash_version" not in columns:
            conn.execute(
                "ALTER TABLE signed_bodies ADD COLUMN hash_version INTEGER"
            )

    def _chmod_files(self) -> None:
        text = str(self.path)
        for path in (
            self.path,
            Path(text + "-wal"),
            Path(text + "-shm"),
            Path(text + "-journal"),
        ):
            try:
                if path.exists():
                    os.chmod(path, 0o600)
            except OSError:
                raise LocalFileError(_WRITE_ERROR) from None


def _may_restrict(directory: Path) -> bool:
    """Shared directories stay as they are. A database file there is still mode 0600."""
    candidates = [directory]
    try:
        candidates.append(directory.resolve())
    except OSError:
        return False
    blocked = set(_SHARED_DIRECTORIES)
    home = Path.home()
    blocked.add(home)
    try:
        blocked.add(home.resolve())
    except OSError:
        pass
    return all(path not in blocked for path in candidates)


def _read_row(row: Any) -> SignedBodyRow | UnreadableSignedBody:
    try:
        rowid = row[0]
        body = row[1:]
    except (TypeError, IndexError):
        return UnreadableSignedBody(name="row")
    parsed = _parse_row(body)
    if parsed is not None:
        return parsed
    event_hash = body[0] if body else None
    if isinstance(event_hash, str) and event_hash:
        return UnreadableSignedBody(name=event_hash)
    if isinstance(rowid, int):
        return UnreadableSignedBody(name=f"row {rowid}")
    return UnreadableSignedBody(name="row")


def _parse_row(row: Any) -> SignedBodyRow | None:
    try:
        event_hash, body, signature, signed_body_hash, signature_hash, public_key, hash_version = row
    except (TypeError, ValueError):
        return None
    if not isinstance(event_hash, str) or not event_hash:
        return None
    if not isinstance(body, (bytes, bytearray)):
        return None
    if not isinstance(signature, str) or not signature:
        return None
    if not isinstance(signed_body_hash, str) or not signed_body_hash:
        return None
    if not isinstance(signature_hash, str) or not signature_hash:
        return None
    if public_key is not None and not isinstance(public_key, str):
        return None
    if isinstance(hash_version, bool) or (
        hash_version is not None and not isinstance(hash_version, int)
    ):
        hash_version = None
    return SignedBodyRow(
        event_hash=event_hash,
        body=bytes(body),
        signature=signature,
        signed_body_hash=signed_body_hash,
        signature_hash=signature_hash,
        agent_public_key=public_key or None,
        hash_version=hash_version,
    )
