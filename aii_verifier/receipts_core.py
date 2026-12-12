"""Stateless SHA-256 hash-chained audit receipt builder and verifier.

Derived from `aii-verifier/receipts.py` so Apify batch runs and MCP tool calls can emit and
verify tamper-evident hash chains directly in memory without local disk persistence.
"""

import datetime
import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Sequence

GENESIS = "0" * 64
FIELDS = (
    "seq",
    "ts",
    "question_sha256",
    "evidence_sha256",
    "answer_sha256",
    "model_id",
    "prev_hash",
    "hash",
)
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class ChainError(Exception):
    """Verification failure carrying the first failing sequence index and reason."""

    def __init__(self, seq: int, reason: str) -> None:
        super().__init__(f"seq {seq}: {reason}")
        self.seq = seq
        self.reason = reason


def canonical_bytes(record: Dict[str, Any]) -> bytes:
    """UTF-8 canonical JSON of a record with its own `hash` field removed."""
    body = {k: v for k, v in record.items() if k != "hash"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def record_hash(record: Dict[str, Any]) -> str:
    """SHA-256 hex digest of the canonical form of `record`."""
    return hashlib.sha256(canonical_bytes(record)).hexdigest()


def sha256_text(text: str) -> str:
    """SHA-256 hex digest of the UTF-8 bytes of `text`."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def utc_now_iso() -> str:
    """Current UTC time as ISO-8601 with trailing Z at second resolution."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_record(
    seq: int,
    question: str,
    evidence: str,
    answer: str,
    model_id: str,
    prev_hash: str = GENESIS,
) -> Dict[str, Any]:
    """Build one complete SHA-256 hash-chained receipt record."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(prev_hash, str) or not HEX64_RE.match(prev_hash):
        raise ValueError("prev_hash must be 64 lowercase hex characters")
    record: Dict[str, Any] = {
        "seq": seq,
        "ts": utc_now_iso(),
        "question_sha256": sha256_text(question),
        "evidence_sha256": sha256_text(evidence),
        "answer_sha256": sha256_text(answer),
        "model_id": model_id,
        "prev_hash": prev_hash,
    }
    record["hash"] = record_hash(record)
    return record


def validate_record(record: Any, expected_seq: int, expected_prev: str) -> None:
    """Raise ChainError on the first structural or cryptographic break."""
    if not isinstance(record, dict):
        raise ChainError(expected_seq, "record is not a JSON object")
    missing = [name for name in FIELDS if name not in record]
    unexpected = sorted(name for name in record if name not in FIELDS)
    if missing or unexpected:
        raise ChainError(expected_seq, f"wrong keys: missing={missing!r} unexpected={unexpected!r}")

    stored_seq = record["seq"]
    if isinstance(stored_seq, bool) or not isinstance(stored_seq, int):
        raise ChainError(expected_seq, "seq is not an integer")
    if stored_seq != expected_seq:
        raise ChainError(
            expected_seq,
            f"seq mismatch: expected {expected_seq}, found {stored_seq} "
            "(record out of order, duplicated, or deleted above)",
        )

    prev_hash = record["prev_hash"]
    if not isinstance(prev_hash, str) or prev_hash != expected_prev:
        if expected_seq == 0:
            raise ChainError(expected_seq, f"prev_hash is not the 64-zero genesis value: found {prev_hash!r}")
        raise ChainError(
            expected_seq,
            f"prev_hash does not match previous record hash (expected {expected_prev}, found {prev_hash!r})",
        )

    ts = record["ts"]
    if not isinstance(ts, str) or not TS_RE.match(ts):
        raise ChainError(expected_seq, f"ts is not ISO-8601 UTC YYYY-MM-DDTHH:MM:SSZ: found {ts!r}")
    try:
        datetime.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ChainError(expected_seq, f"ts is not a real UTC time: found {ts!r}") from exc

    for field in ("question_sha256", "evidence_sha256", "answer_sha256"):
        val = record[field]
        if not isinstance(val, str) or not HEX64_RE.match(val):
            raise ChainError(expected_seq, f"{field} is not 64 lowercase hex characters: found {val!r}")

    model_id = record["model_id"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise ChainError(expected_seq, "model_id is not a non-empty string")

    stored_hash = record["hash"]
    if not isinstance(stored_hash, str) or not HEX64_RE.match(stored_hash):
        raise ChainError(expected_seq, f"hash is not 64 lowercase hex characters: found {stored_hash!r}")
    recomputed = record_hash(record)
    if recomputed != stored_hash:
        raise ChainError(
            expected_seq,
            f"hash mismatch: stored {stored_hash}, recomputed {recomputed} (record content altered)",
        )


def verify_records(records: Sequence[Dict[str, Any]], start_seq: int = 0, initial_prev: str = GENESIS) -> Dict[str, Any]:
    """Cryptographically verify a sequence of receipt records without raising."""
    expected_prev = initial_prev
    last_hash: Optional[str] = None
    for offset, record in enumerate(records):
        expected_seq = start_seq + offset
        try:
            validate_record(record, expected_seq, expected_prev)
        except ChainError as exc:
            return {
                "ok": False,
                "records": len(records),
                "verified_count": offset,
                "first_failing_seq": exc.seq,
                "reason": exc.reason,
                "head_hash": last_hash,
            }
        expected_prev = record["hash"]
        last_hash = expected_prev
    return {
        "ok": True,
        "records": len(records),
        "verified_count": len(records),
        "first_failing_seq": None,
        "reason": "hash chain intact",
        "head_hash": last_hash or initial_prev,
    }


def verify_jsonl_text(raw_jsonl: str) -> Dict[str, Any]:
    """Parse newline-delimited JSON receipts and verify the complete hash chain."""
    records: List[Dict[str, Any]] = []
    for idx, line in enumerate((raw_jsonl or "").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "records": None,
                "verified_count": len(records),
                "first_failing_seq": idx,
                "reason": f"line {idx + 1} is not valid JSON: {exc}",
                "head_hash": records[-1]["hash"] if records and isinstance(records[-1], dict) else None,
            }
    return verify_records(records)
