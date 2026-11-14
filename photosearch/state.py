"""Durable per-photo stage progress in SQLite, and a single-writer process lock."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading

_held = threading.local()


class LockError(RuntimeError):
    pass


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def worker_lock(path):
    """Exclusive, crash-released lock. Re-entrant within one process (nightly -> worker)."""
    path = Path(path).resolve()
    held = getattr(_held, 'paths', set())
    if path in held:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0)
        if not handle.read(1):
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise LockError('Another worker holds the lock for this state directory.') from None
        held.add(path)
        _held.paths = held
        try:
            yield
        finally:
            held.discard(path)
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


class Manifest:
    """One row per (photo UID, stage).

    input_key fingerprints the stage input (image hash or caption text plus the
    model revision). status is one of running, generated, complete, review, failed.
    A generated-but-unwritten vector is cached in `data` so a crash never pays for
    the same inference twice.
    """

    def __init__(self, path, dataset):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS stages (uid TEXT, stage TEXT, input_key TEXT, status TEXT, '
                        'origin TEXT, attempts INTEGER, data TEXT, note TEXT, updated_at TEXT, '
                        'PRIMARY KEY (uid, stage))')
        row = self.db.execute("SELECT value FROM metadata WHERE key='dataset'").fetchone()
        if row and row['value'] != dataset:
            self.db.close()
            raise LockError('This state directory belongs to a different PhotoPrism/Qdrant setup.')
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('dataset', ?)", (dataset,))
        self.db.commit()

    def close(self):
        self.db.close()

    def get(self, uid, stage):
        row = self.db.execute('SELECT * FROM stages WHERE uid=? AND stage=?', (uid, stage)).fetchone()
        if not row:
            return None
        item = dict(row)
        item['data'] = json.loads(item['data']) if item['data'] else None
        return item

    def put(self, uid, stage, key, status, *, origin='worker', data=None, note='', attempt=False):
        previous = self.get(uid, stage)
        attempts = previous['attempts'] if previous and previous['input_key'] == key else 0
        self.db.execute('INSERT OR REPLACE INTO stages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                        (uid, stage, key, status, origin, attempts + int(attempt),
                         json.dumps(data) if data is not None else None, note, utc_now()))
        self.db.commit()

    def summary(self):
        return {f"{row['stage']}:{row['status']}": row['n'] for row in self.db.execute(
            'SELECT stage, status, COUNT(*) AS n FROM stages GROUP BY stage, status ORDER BY stage, status')}
