"""Private receipts: reported charges and pending estimates, with unknown costs separate."""

import fcntl
import hashlib
import json
import math
import os
import shutil
import sqlite3
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import meteorjson as orjson
from pydantic import BaseModel, JsonValue

LOCK_TIMEOUT_SECONDS = 60.0
# Node-local working copy. Shards on one node share it instead of contending for
# the shared NFS file; a consistent snapshot is written back periodically and on
# close, so a later job on any node resumes from the shared copy.
LOCAL_STATE_ENV = "PII_MASK_LOCAL_STATE_DIR"
SYNC_INTERVAL_SECONDS = 900.0


class BudgetExceededError(RuntimeError):
    """Raised when an API call would exceed the configured USD spend budget."""


class SampleFailure(BaseModel):
    stage: str
    error_type: str
    message: str
    status: Literal["failed", "held"] = "failed"


def digest(value: JsonValue) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


class Store:
    def __init__(self, directory: Path, budget_usd: float) -> None:
        if not math.isfinite(budget_usd) or budget_usd <= 0:
            raise ValueError("Budget must be finite and positive")
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)
        self.directory = directory
        self.budget_usd = budget_usd
        # Masking shards share this file; on shared filesystems lock handoff can exceed
        # SQLite's 5 s default.
        self.shared = directory / "receipts.sqlite"
        local = os.environ.get(LOCAL_STATE_ENV)
        self.local = (
            Path(local) / digest(str(directory.resolve()))[:16] if local else None
        )
        path = self.shared if self.local is None else self._stage_local()
        self.db = sqlite3.connect(path, timeout=LOCK_TIMEOUT_SECONDS)
        path.chmod(0o600)
        self._sync_thread: threading.Thread | None = None
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, request_key TEXT, stage TEXT, reserved REAL, cost REAL, state TEXT, elapsed REAL, receipt TEXT)"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS calls_accounting ON calls(state, reserved, cost)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS sample_failures (sample_id TEXT PRIMARY KEY, status TEXT NOT NULL, detail TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS processed_samples (sample_id TEXT PRIMARY KEY)"
        )
        self.db.execute(
            "INSERT OR IGNORE INTO processed_samples SELECT sample_id FROM sample_failures"
        )
        self.db.commit()

    def sample_failure(self, sample_id: str) -> SampleFailure | None:
        row = self.db.execute(
            "SELECT detail FROM sample_failures WHERE sample_id=?", (sample_id,)
        ).fetchone()
        if row is None:
            return None
        return SampleFailure.model_validate_json(row[0])

    def sample_outcomes(self) -> dict[str, SampleFailure]:
        return {
            sample_id: SampleFailure.model_validate_json(detail)
            for sample_id, detail in self.db.execute(
                "SELECT sample_id, detail FROM sample_failures"
            )
        }

    def bind_sample_outcomes(
        self, identity: str, *, scope: str = "sample-outcome-identity"
    ) -> None:
        existing = self.get(scope)
        match existing:
            case None:
                self.put(scope, identity)
            case str() if existing != identity:
                raise ValueError(
                    "Frozen sample outcome configuration differs; use a separate output"
                )

    def sample_failure_count(self) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) FROM sample_failures WHERE status='failed'"
        ).fetchone()
        if row is None:
            raise RuntimeError("Cannot read sample failure ledger")
        return int(row[0])

    def processed_sample_count(self) -> int:
        row = self.db.execute("SELECT COUNT(*) FROM processed_samples").fetchone()
        if row is None:
            raise RuntimeError("Cannot read processed sample ledger")
        return int(row[0])

    def record_processed_samples(self, sample_ids: Sequence[str]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO processed_samples VALUES (?)",
                ((sample_id,) for sample_id in sample_ids),
            )
        self._committed()

    def record_sample_failures(
        self, sample_ids: Sequence[str], stage: str, error_type: str, message: str
    ) -> None:
        self.record_sample_outcomes(
            sample_ids,
            SampleFailure(stage=stage, error_type=error_type, message=message),
        )

    def record_held_samples(
        self, sample_ids: Sequence[str], stage: str, error_type: str, message: str
    ) -> None:
        self.record_sample_outcomes(
            sample_ids,
            SampleFailure(
                stage=stage, error_type=error_type, message=message, status="held"
            ),
        )

    def record_sample_outcomes(
        self, sample_ids: Sequence[str], failure: SampleFailure
    ) -> None:
        detail = orjson.dumps(failure.model_dump()).decode()
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO processed_samples VALUES (?)",
                ((sample_id,) for sample_id in sample_ids),
            )
            self.db.executemany(
                "INSERT INTO sample_failures VALUES (?, ?, ?) "
                "ON CONFLICT(sample_id) DO UPDATE SET status=excluded.status, detail=excluded.detail "
                "WHERE sample_failures.status='held' AND excluded.status='failed'",
                ((sample_id, failure.status, detail) for sample_id in sample_ids),
            )
        self._committed()

    def get(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def keys(self, prefix: str) -> set[str]:
        return {
            str(row[0])
            for row in self.db.execute(
                "SELECT key FROM cache WHERE key >= ? AND key < ?",
                (prefix, prefix + "\uffff"),
            )
        }

    def put(self, key: str, value: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, value))
        self._committed()

    def put_many(self, values: list[tuple[str, str]]) -> None:
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO cache VALUES (?, ?)", values)
        self._committed()

    def reserve(self, request_key: str, stage: str, allowance: float) -> str:
        if not math.isfinite(allowance) or allowance < 0:
            raise ValueError("Reservation must be finite and nonnegative")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            spent = self.accounted()
            if spent + allowance > self.budget_usd:
                raise BudgetExceededError(
                    f"Spend budget exceeded: accounted=${spent:.4f} + reserved=${allowance:.4f} > budget=${self.budget_usd:.4f}"
                )
            call_id = uuid.uuid4().hex
            self.db.execute(
                "INSERT INTO calls VALUES (?, ?, ?, ?, NULL, 'pending', NULL, NULL)",
                (call_id, request_key, stage, allowance),
            )
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        self._committed()
        return call_id

    def finish(
        self, call_id: str, cost: float | None, elapsed: float, receipt: str
    ) -> None:
        if cost is not None and (not math.isfinite(cost) or cost < 0):
            raise ValueError("Invalid API charge")
        reference = json.loads(receipt).get("cost_kind") == "self_hosted_reference"
        with self.db:
            self.db.execute(
                "UPDATE calls SET cost=?, state=?, elapsed=?, receipt=? WHERE id=?",
                (
                    cost,
                    ("reported_reference" if reference else "reported")
                    if cost is not None
                    else "unknown_charge",
                    elapsed,
                    receipt,
                    call_id,
                ),
            )
        self._committed()

    def accounted(self) -> float:
        row = self.db.execute(
            "SELECT COALESCE(SUM(CASE WHEN state='pending' THEN reserved WHEN state='reported_reference' THEN 0 ELSE COALESCE(cost,0) END),0) FROM calls"
        ).fetchone()
        if row is None:
            raise RuntimeError("Cannot read budget ledger")
        return float(row[0])

    def costs(self) -> dict[str, float | int]:
        row = self.db.execute(
            "SELECT COALESCE(SUM(CASE WHEN state='reported' THEN cost ELSE 0 END),0), "
            "COALESCE(SUM(CASE WHEN state='reported_reference' THEN cost ELSE 0 END),0), "
            "COUNT(CASE WHEN state IN ('unknown_charge','pending') THEN 1 END) FROM calls"
        ).fetchone()
        if row is None:
            raise RuntimeError("Cannot read cost breakdown")
        return {
            "reported_external_usd": float(row[0]),
            "self_hosted_reference_usd": float(row[1]),
            "attempts_without_cost_receipt": int(row[2]),
        }

    def total_spend(self) -> float:
        breakdown = self.costs()
        return float(breakdown["reported_external_usd"]) + float(
            breakdown["self_hosted_reference_usd"]
        )

    def close(self) -> None:
        try:
            if self._sync_thread is not None:
                self._sync_thread.join()
            self.sync(force=True)
        finally:
            self.db.close()

    def _committed(self) -> None:
        if self.local is None:
            return
        os.close(os.open(self.local / "dirty", os.O_CREAT | os.O_WRONLY, 0o600))
        self._sync_in_background()

    def _sync_in_background(self) -> None:
        assert self.local is not None
        if self._sync_thread is not None and self._sync_thread.is_alive():
            return
        stamp = self.local / "synced"
        if time.time() - stamp.stat().st_mtime < SYNC_INTERVAL_SECONDS:
            return
        self._sync_thread = threading.Thread(target=self.sync, daemon=True)
        self._sync_thread.start()

    def _stage_local(self) -> Path:
        assert self.local is not None
        self.local.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.local / "receipts.sqlite"
        with (self.local / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                staging = self.local / "receipts.sqlite.staging"
                staging.unlink(missing_ok=True)
                target = sqlite3.connect(staging)
                if self.shared.exists():
                    source = sqlite3.connect(self.shared, timeout=LOCK_TIMEOUT_SECONDS)
                    try:
                        source.backup(target)
                    finally:
                        source.close()
                target.close()
                staging.replace(path)
                (self.local / "synced").touch()
        return path

    def sync(self, force: bool = False) -> None:
        """Write a consistent snapshot of the local copy back to the shared file."""
        if self.local is None:
            return
        stamp = self.local / "synced"
        if not force and time.time() - stamp.stat().st_mtime < SYNC_INTERVAL_SECONDS:
            return
        with (self.local / "lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (0 if force else fcntl.LOCK_NB))
            except BlockingIOError:
                return
            dirty = self.local / "dirty"
            if not dirty.exists():
                return
            if (
                not force
                and time.time() - stamp.stat().st_mtime < SYNC_INTERVAL_SECONDS
            ):
                return
            # Cleared before the snapshot reads, so a write it misses re-marks it.
            dirty.unlink()
            started = time.time()
            # Snapshot on local disk, then copy sequentially: SQLite's page-sized
            # writes straight to NFS ran at ~7 MB/s.
            snapshot = self.local / "snapshot.sqlite"
            upload = self.directory / f".receipts.sqlite.{uuid.uuid4().hex}.tmp"
            snapshot.unlink(missing_ok=True)
            reader = sqlite3.connect(
                self.local / "receipts.sqlite", timeout=LOCK_TIMEOUT_SECONDS
            )
            try:
                reader.execute("VACUUM INTO ?", (str(snapshot),))
                reader.close()
                with snapshot.open("rb") as source, upload.open("wb") as target:
                    shutil.copyfileobj(source, target, 64 << 20)
                    target.flush()
                    os.fsync(target.fileno())
                upload.chmod(0o600)
                # A leftover WAL would be replayed onto the replacement file.
                for suffix in ("-wal", "-shm"):
                    Path(str(self.shared) + suffix).unlink(missing_ok=True)
                upload.replace(self.shared)
            except BaseException:
                dirty.touch()
                raise
            finally:
                reader.close()
                snapshot.unlink(missing_ok=True)
                upload.unlink(missing_ok=True)
            os.utime(stamp, (started, started))

    def save_failure(self, key: str, stage: str) -> None:
        self.put("failure:" + key, json.dumps({"stage": stage, "time": time.time()}))
