"""Persistent User Personality, Preferences, & Fluid Episodic Memory on SQLite FTS5.

Keeps user-specific memory (`brain.db`) cleanly isolated from read-only world facts:
  - `user_prefs`: key-value pinned personality traits & operating rules (<150 tokens header)
  - `user_memory`: FTS5 episodic & preference store (`porter unicode61`) with recency boost
  - `fluid_facts`: writable companion FTS5 table for newly browsed / verified facts
Zero third-party dependencies (stdlib `sqlite3`, `threading`, `time`).
"""

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .knowledge_fts5 import build_fts_terms, crag_relevance_score, extract_relevant_excerpt, normalize_text


class PersistentMemoryStore:
    """Thread-safe local SQLite store for user personality, episodic memory, and fluid web facts."""

    def __init__(self, db_path: str = ":memory:", *, max_cache_kb: int = 8000) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute(f"PRAGMA cache_size = -{int(max_cache_kb)};")
        self.conn.execute("PRAGMA temp_store=MEMORY;")

        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_prefs (
                key TEXT PRIMARY KEY,
                val TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL,
                source TEXT NOT NULL DEFAULT 'user'
            )
            """
        )
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS user_memory USING fts5(
                topic,
                fact,
                category UNINDEXED,
                confidence UNINDEXED,
                updated_at UNINDEXED,
                tokenize='porter unicode61'
            )
            """
        )
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS fluid_facts USING fts5(
                title,
                note,
                source UNINDEXED,
                updated_at UNINDEXED,
                tokenize='porter unicode61'
            )
            """
        )
        self.conn.commit()

    def set_pref(
        self,
        key: str,
        value: str,
        *,
        pinned: bool = True,
        source: str = "user",
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        k = (key or "").strip().lower()
        v = (value or "").strip()
        if not k or not v:
            raise ValueError("Preference key and value must be non-empty.")
        ts = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO user_prefs(key, val, pinned, updated_at, source)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    val=excluded.val,
                    pinned=excluded.pinned,
                    updated_at=excluded.updated_at,
                    source=excluded.source
                """,
                (k, v, 1 if pinned else 0, ts, source),
            )
            self.conn.commit()
        return {"key": k, "val": v, "pinned": bool(pinned), "updated_at": ts}

    def list_prefs(self, *, pinned_only: bool = True) -> List[Dict[str, Any]]:
        sql = "SELECT key, val, pinned, updated_at, source FROM user_prefs"
        if pinned_only:
            sql += " WHERE pinned = 1"
        sql += " ORDER BY updated_at DESC, key ASC"
        with self._lock:
            rows = self.conn.execute(sql).fetchall()
        return [
            {
                "key": r[0],
                "val": r[1],
                "pinned": bool(r[2]),
                "updated_at": float(r[3]),
                "source": r[4],
            }
            for r in rows
        ]

    def remember(
        self,
        topic: str,
        fact: str,
        *,
        category: str = "episodic",
        confidence: float = 1.0,
        replace_topic: bool = False,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        t = (topic or "").strip()
        f = (fact or "").strip()
        if not t or not f:
            raise ValueError("topic and fact must be non-empty.")
        ts = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            if replace_topic:
                self.conn.execute("DELETE FROM user_memory WHERE lower(topic) = lower(?)", (t,))
            self.conn.execute(
                "INSERT INTO user_memory(topic, fact, category, confidence, updated_at) VALUES (?, ?, ?, ?, ?)",
                (t, f, category, float(confidence), ts),
            )
            self.conn.commit()
        return {"topic": t, "fact": f, "category": category, "confidence": float(confidence), "updated_at": ts}

    def recall(
        self,
        query: str = "",
        *,
        k: int = 5,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return pinned personality rules plus recency-weighted episodic memories."""
        now = float(now_ts if now_ts is not None else time.time())
        pinned = self.list_prefs(pinned_only=True)
        memories: List[Dict[str, Any]] = []
        fts_terms = build_fts_terms(query)

        with self._lock:
            if fts_terms:
                fts_q = " OR ".join(fts_terms)
                pool_n = max(12, int(k) * 4)
                try:
                    rows = self.conn.execute(
                        "SELECT topic, fact, category, confidence, updated_at FROM user_memory "
                        "WHERE user_memory MATCH ? ORDER BY bm25(user_memory, 10.0, 1.0) LIMIT ?",
                        (fts_q, pool_n),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            else:
                rows = self.conn.execute(
                    "SELECT topic, fact, category, confidence, updated_at FROM user_memory "
                    "ORDER BY CAST(updated_at AS REAL) DESC LIMIT ?",
                    (int(k),),
                ).fetchall()

        if fts_terms and rows:
            q_toks = {w for w in normalize_text(query).split() if len(w) > 2}
            scored = []
            for rank_i, (topic, fact, cat, conf, upd) in enumerate(rows):
                upd_f = float(upd or 0.0)
                age_days = max(0.0, (now - upd_f) / 86400.0)
                recency = 1.0 / (1.0 + 0.05 * age_days)
                words = set(normalize_text(f"{topic} {fact}").split())
                cov = (len(q_toks & words) / len(q_toks)) if q_toks else 0.0
                score = (1.8 * cov) + (0.7 * recency) - (0.03 * rank_i)
                scored.append((score, rank_i, topic, fact, cat, float(conf), upd_f))
            scored.sort(key=lambda item: (-item[0], item[1]))
            rows_selected = [(t, f, c, cf, u) for _, _, t, f, c, cf, u in scored[:k]]
        else:
            rows_selected = [(t, f, c, float(cf), float(u or 0.0)) for t, f, c, cf, u in rows[:k]]

        for t, f, c, cf, u in rows_selected:
            memories.append({"topic": t, "fact": f, "category": c, "confidence": cf, "updated_at": u})

        return {
            "pinned_prefs": pinned,
            "memories": memories,
            "memory_context": "\n".join(
                [f"[Pref:{p['key']}] {p['val']}" for p in pinned]
                + [f"[Memory:{m['topic']}] {m['fact']}" for m in memories]
            ),
        }

    def forget(self, key_or_topic: str) -> Dict[str, int]:
        """Right-to-forget deletion across both pinned preferences and episodic FTS5 rows."""
        target = (key_or_topic or "").strip()
        if not target:
            return {"prefs_deleted": 0, "memories_deleted": 0}
        with self._lock:
            c1 = self.conn.execute("DELETE FROM user_prefs WHERE lower(key) = lower(?)", (target,)).rowcount
            c2 = self.conn.execute("DELETE FROM user_memory WHERE lower(topic) = lower(?)", (target,)).rowcount
            self.conn.commit()
        return {"prefs_deleted": int(c1 or 0), "memories_deleted": int(c2 or 0)}

    def upsert_fluid_fact(
        self,
        title: str,
        note: str,
        *,
        source: str = "live_web",
        replace_title: bool = True,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Write newly acquired facts (e.g., from local web lookup) into writable FTS5."""
        t = (title or "").strip()
        n = (note or "").strip()
        if not t or not n:
            raise ValueError("title and note must be non-empty.")
        ts = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            if replace_title:
                self.conn.execute("DELETE FROM fluid_facts WHERE lower(title) = lower(?)", (t,))
            self.conn.execute(
                "INSERT INTO fluid_facts(title, note, source, updated_at) VALUES (?, ?, ?, ?)",
                (t, n, source, ts),
            )
            self.conn.commit()
        return {"title": t, "chars": len(n), "source": source, "updated_at": ts}

    def query_fluid_facts(
        self,
        query: str,
        *,
        max_docs: int = 3,
        max_doc_chars: int = 760,
        max_total_chars: int = 1850,
    ) -> Dict[str, Any]:
        fts_terms = build_fts_terms(query)
        if not fts_terms:
            return {"evidence": "", "titles": [], "docs": [], "crag_relevance_score": 0.0}
        fts_q = " OR ".join(fts_terms)
        try:
            with self._lock:
                rows = self.conn.execute(
                    "SELECT title, note, source FROM fluid_facts WHERE fluid_facts MATCH ? "
                    "ORDER BY bm25(fluid_facts, 10.0, 1.0) LIMIT ?",
                    (fts_q, int(max_docs)),
                ).fetchall()
        except sqlite3.OperationalError:
            rows = []

        blocks: List[str] = []
        titles: List[str] = []
        docs: List[Dict[str, str]] = []
        used = 0
        for title, note, src in rows:
            rem = max_total_chars - used
            if rem < 100:
                break
            prefix = f"[{title}] " if title else ""
            cap = min(max_doc_chars, max(80, rem - len(prefix)))
            txt = extract_relevant_excerpt(query, note, cap)
            blk = f"{prefix}{txt}"
            blocks.append(blk)
            if title:
                titles.append(title)
            docs.append({"title": title or "", "source": src or "live_web", "excerpt": txt})
            used += len(blk) + 1
        ev = "\n".join(blocks)
        return {
            "evidence": ev,
            "titles": titles,
            "docs": docs,
            "crag_relevance_score": crag_relevance_score(query, ev),
        }

    def close(self) -> None:
        with self._lock:
            self.conn.close()
