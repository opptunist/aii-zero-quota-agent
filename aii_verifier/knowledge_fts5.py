"""Stdlib SQLite FTS5 Knowledge Grounder + CRAG lexical/phrase scorer for Aii-Verifier.

Provides sub-200 ms BM25 retrieval (10:1 title weighting), two-hop bridge entity
expansion, query-centered sentence windowing (`extract_relevant_excerpt`), and
Corrective-RAG overlap scoring (`crag_relevance_score`) using only Python's
standard library (`sqlite3`, `gzip`, `re`, `threading`, `urllib.request`).
"""

import gzip
import hashlib
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_STOP = frozenset(
    """the a an and or but if then than that this these those is are was were be been being of to in on
    for with by as at from into about over under how what why when where which who whom whose does do did
    can could should would may might will just also not more most less least such very same other another
    any some each both few many much own only too so it its they them their there here we you i he she his her""".split()
)
_MC_BOILERPLATE = frozenset(
    "which what following statement statements best describes most likely true false except".split()
)
_CAP_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9/\-]*|\d{4})(?:\s+(?:of|and|in|the|for|[A-Z0-9][A-Za-z0-9/\-]*)){0,4}\b"
)
_QUOTED_PHRASE_RE = re.compile(r'"([^"]{2,60})"')


def normalize_text(text: str) -> str:
    s = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
    s = re.sub(r"\b(?:a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_fts_terms(
    query: str, *, extra_phrases: Sequence[str] = (), max_terms: int = 14
) -> List[str]:
    terms: List[str] = []
    seen_low: Set[str] = set()

    def _add(raw: str, *, allow_short: bool = False) -> None:
        raw_words = re.findall(r"[A-Za-z0-9]+", raw or "")
        words = [w for w in raw_words if allow_short or len(w) > 1 or w.isdigit()]
        if not words:
            return
        if len(words) == 1 and words[0].lower() in _STOP:
            return
        cleaned = " ".join(words)
        low = cleaned.lower()
        if low in seen_low or len(cleaned) < 2:
            return
        seen_low.add(low)
        terms.append(f'"{cleaned}"')

    for ph in extra_phrases:
        _add(ph, allow_short=True)
    for m in _QUOTED_PHRASE_RE.findall(query or ""):
        _add(m, allow_short=True)
    for m in _CAP_PHRASE_RE.findall(query or ""):
        if " " in m or "/" in m:
            _add(m, allow_short=True)
    for t in re.findall(r"[A-Za-z0-9]+", query or ""):
        if len(t) > 1 and t.lower() not in _STOP:
            _add(t)
    return terms[:max_terms]


def crag_relevance_score(question: str, evidence: str) -> float:
    """Corrective RAG lexical & capitalized-phrase relevance score in [0.0, 1.0]."""
    ev_norm = normalize_text(evidence)
    if not ev_norm:
        return 0.0
    q_toks = [
        w
        for w in normalize_text(question).split()
        if len(w) > 2 and w not in _STOP and w not in _MC_BOILERPLATE
    ]
    if not q_toks:
        return 0.0
    unique_q = list(dict.fromkeys(q_toks))
    ev_words = set(ev_norm.split())
    tok_cov = sum(1 for w in unique_q if w in ev_words) / len(unique_q)
    phrases = [
        normalize_text(ph)
        for ph in _CAP_PHRASE_RE.findall(question or "")
        if " " in ph and len(normalize_text(ph)) > 3
    ]
    if phrases:
        ph_cov = sum(1 for ph in phrases if ph in ev_norm) / len(phrases)
        return round(min(1.0, 0.7 * tok_cov + 0.3 * ph_cov), 4)
    return round(tok_cov, 4)


def extract_relevant_excerpt(query: str, note: str, max_chars: int) -> str:
    """Extract a coherent query-centered sentence window when a passage exceeds max_chars."""
    text = (note or "").strip()
    if len(text) <= max_chars:
        return text
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sents) <= 1:
        return text[:max_chars].strip()
    q_toks = {w for w in normalize_text(query).split() if len(w) > 2 and w not in _STOP}
    if not q_toks:
        return text[:max_chars].strip()
    best_i, best_score = 0, -1
    for i, s in enumerate(sents):
        s_words = set(normalize_text(s).split())
        score = len(q_toks & s_words)
        if score > best_score:
            best_score = score
            best_i = i
    if best_score <= 0:
        return text[:max_chars].strip()

    lo = hi = best_i
    total_len = len(sents[best_i])
    expand_left = True
    while lo > 0 or hi + 1 < len(sents):
        progressed = False
        if expand_left and lo > 0:
            cand = len(sents[lo - 1]) + 1
            if total_len + cand <= max_chars:
                lo -= 1
                total_len += cand
                progressed = True
        if hi + 1 < len(sents):
            cand = len(sents[hi + 1]) + 1
            if total_len + cand <= max_chars:
                hi += 1
                total_len += cand
                progressed = True
        if not progressed and lo > 0 and expand_left is False:
            cand = len(sents[lo - 1]) + 1
            if total_len + cand <= max_chars:
                lo -= 1
                total_len += cand
                progressed = True
        expand_left = not expand_left
        if not progressed:
            break
    joined = " ".join(sents[lo : hi + 1]).strip()
    return joined[:max_chars].strip() if len(joined) > max_chars else joined


def resolve_default_db_path(root_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate an on-disk frontier SQLite/gzip FTS5 knowledge base if present."""
    env_path = os.environ.get("AII_FTS5_DB_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    base = root_dir or Path(__file__).resolve().parent.parent
    candidates = (
        base / "data" / "frontier_knowledge_645k.sqlite",
        base / "data" / "frontier_knowledge_645k.sqlite.gz",
        base.parent / "aii-frontier-fts5-knowledge" / "kaggle_out_v2" / "frontier_knowledge_645k.sqlite.gz",
        base.parent / "aii-frontier-fts5-knowledge" / "frontier_knowledge_645k.sqlite.gz",
    )
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _ensure_uncompressed_sqlite(src_path: Path, cache_dir: Path) -> Path:
    if src_path.suffix != ".gz":
        return src_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(src_path.resolve()).encode("utf-8")).hexdigest()[:12]
    stem = src_path.name[:-3] if src_path.name.endswith(".gz") else src_path.name
    out_sqlite = cache_dir / f"{digest}_{stem}"
    if out_sqlite.exists() and out_sqlite.stat().st_size > 0:
        return out_sqlite
    tmp_sqlite = cache_dir / f".{digest}_{stem}.tmp"
    with gzip.open(src_path, "rb") as f_in, open(tmp_sqlite, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
    os.replace(tmp_sqlite, out_sqlite)
    return out_sqlite


class KnowledgeGrounder:
    """Thread-safe SQLite FTS5 grounder with lazy `.sqlite.gz` unpack and low RAM footprint."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        db_url: Optional[str] = None,
        custom_facts: Optional[Sequence[Dict[str, Any]]] = None,
        cache_dir: Optional[str] = None,
        max_cache_kb: int = 16000,
    ) -> None:
        self._lock = threading.Lock()
        self.cache_dir = Path(cache_dir or os.environ.get("AII_FTS5_CACHE_DIR") or Path(tempfile.gettempdir()) / "aii_fts5_cache")
        self.db_source = "custom"
        self.conn: sqlite3.Connection

        if custom_facts is not None:
            self.conn = sqlite3.connect(":memory:", check_same_thread=False)
            self.conn.execute("PRAGMA temp_store=MEMORY;")
            self.conn.execute(
                "CREATE VIRTUAL TABLE facts USING fts5(title, note, source UNINDEXED, tokenize='porter unicode61')"
            )
            rows: List[Tuple[str, str, str]] = []
            for idx, item in enumerate(custom_facts):
                if isinstance(item, dict):
                    t = str(item.get("title") or f"doc-{idx}").strip()
                    n = str(item.get("note") or item.get("text") or "").strip()
                    s = str(item.get("source") or "custom").strip()
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    t = str(item[0] or f"doc-{idx}").strip()
                    n = str(item[1] or "").strip()
                    s = str(item[2] if len(item) > 2 else "custom").strip()
                else:
                    continue
                if n:
                    rows.append((t, n, s))
            if rows:
                self.conn.executemany("INSERT INTO facts(title, note, source) VALUES (?, ?, ?)", rows)
                self.conn.execute("INSERT INTO facts(facts) VALUES('optimize')")
                self.conn.commit()
            self.total_facts = len(rows)
            return

        src_path: Optional[Path] = Path(db_path) if db_path else None
        if src_path is None and db_url:
            if not str(db_url).startswith(("https://", "http://")):
                raise ValueError("sqliteUrl must start with https:// or http://")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            url_hash = hashlib.sha256(db_url.encode("utf-8")).hexdigest()[:12]
            suffix = ".sqlite.gz" if db_url.split("?")[0].endswith(".gz") else ".sqlite"
            dl_target = self.cache_dir / f"remote_{url_hash}{suffix}"
            if not dl_target.exists() or dl_target.stat().st_size == 0:
                tmp_dl = self.cache_dir / f".remote_{url_hash}{suffix}.part"
                urllib.request.urlretrieve(db_url, tmp_dl)
                os.replace(tmp_dl, dl_target)
            src_path = dl_target

        if src_path is None:
            src_path = resolve_default_db_path()
        if src_path is None or not src_path.exists():
            raise FileNotFoundError("No SQLite FTS5 knowledge base found (`AII_FTS5_DB_PATH` or bundled data/).")

        ready_sqlite = _ensure_uncompressed_sqlite(src_path, self.cache_dir)
        self.db_source = str(ready_sqlite)
        self.conn = sqlite3.connect(f"file:{ready_sqlite}?mode=ro", uri=True, check_same_thread=False)
        self.conn.execute(f"PRAGMA cache_size = -{int(max_cache_kb)};")
        self.conn.execute("PRAGMA temp_store = MEMORY;")
        row = self.conn.execute("SELECT COUNT(*) FROM facts").fetchone()
        self.total_facts = int(row[0]) if row else 0

    def retrieve_top_k(
        self,
        query: str,
        *,
        k: int = 3,
        exclude_titles: Optional[Set[str]] = None,
        extra_phrases: Sequence[str] = (),
        title_only: bool = False,
    ) -> List[Dict[str, str]]:
        fts_terms = build_fts_terms(query, extra_phrases=extra_phrases)
        if not fts_terms:
            return []
        fts_query = (
            " OR ".join(f"title : {t}" for t in fts_terms) if title_only else " OR ".join(fts_terms)
        )
        excl = exclude_titles or set()
        pool_n = int(k) * 4 + len(excl) + 8
        try:
            with self._lock:
                rows = self.conn.execute(
                    "SELECT title, note, source FROM facts WHERE facts MATCH ? ORDER BY bm25(facts, 10.0, 1.0) LIMIT ?",
                    (fts_query, pool_n),
                ).fetchall()
        except sqlite3.OperationalError:
            return []

        q_toks = {w for w in normalize_text(query).split() if len(w) > 2 and w not in _STOP}
        phrase_norms = [normalize_text(t.strip('"')) for t in fts_terms if " " in t]
        scored: List[Tuple[float, int, Dict[str, str]]] = []
        for idx, (title, note, src) in enumerate(rows):
            if title and title in excl:
                continue
            t_str = title or ""
            n_str = note or ""
            t_norm = normalize_text(t_str)
            n_norm = normalize_text(n_str)
            if q_toks:
                t_words = set(t_norm.split())
                doc_words = t_words | set(n_norm.split())
                q_cov = len(q_toks & doc_words) / len(q_toks)
                t_cov = len(q_toks & t_words) / len(q_toks)
            else:
                q_cov = 0.0
                t_cov = 0.0
            ph_hits = sum(1 for ph in phrase_norms if ph and (ph in t_norm or ph in n_norm))
            rank_score = (2.0 * q_cov) + (1.5 * t_cov) + (0.6 * ph_hits) - (0.04 * idx)
            scored.append((rank_score, idx, {"title": t_str, "note": n_str, "source": src or "unknown"}))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:k]]

    def ground(
        self,
        question: str,
        *,
        two_hop: bool = False,
        max_docs: int = 3,
        max_doc_chars: Optional[int] = None,
        max_total_chars: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Retrieve excerpted supporting context + CRAG relevance score + titles."""
        t0 = time.perf_counter()
        doc_cap = max_doc_chars if max_doc_chars is not None else (540 if two_hop else 760)
        total_cap = max_total_chars if max_total_chars is not None else (1650 if two_hop else 1850)

        hop1_k = 1 if (two_hop and max_docs >= 2) else max_docs
        hop1 = self.retrieve_top_k(question, k=hop1_k)
        chosen = list(hop1)
        if two_hop and len(chosen) < max_docs and hop1:
            seen = {d["title"] for d in hop1 if d["title"]}
            seen_low = {t.lower() for t in seen}
            hop1_txt = " ".join(d["note"] for d in hop1)
            bridge = [
                ph
                for ph in _CAP_PHRASE_RE.findall(hop1_txt)
                if len(ph) > 2 and ph.lower() not in seen_low and ph.lower() not in _STOP
            ]
            q_ents = [
                ph
                for ph in _CAP_PHRASE_RE.findall(question or "")
                if len(ph) > 2 and ph.lower() not in seen_low and ph.lower() not in _STOP
            ]
            hop2_titles = self.retrieve_top_k(
                "",
                k=max_docs - len(chosen),
                exclude_titles=seen,
                extra_phrases=(bridge[:12] + q_ents[:5]),
                title_only=True,
            )
            chosen.extend(hop2_titles)
            seen.update(d["title"] for d in hop2_titles if d["title"])
            if len(chosen) < max_docs:
                hop2_body = self.retrieve_top_k(
                    question,
                    k=max_docs - len(chosen),
                    exclude_titles=seen,
                    extra_phrases=bridge[:8],
                    title_only=False,
                )
                chosen.extend(hop2_body)

        blocks: List[str] = []
        titles: List[str] = []
        excerpt_docs: List[Dict[str, str]] = []
        used = 0
        for doc in chosen[:max_docs]:
            rem = total_cap - used
            if rem < 100:
                break
            title = doc["title"]
            prefix = f"[{title}] " if title else ""
            cap = min(doc_cap, max(80, rem - len(prefix)))
            txt = extract_relevant_excerpt(question, doc["note"], cap)
            block = f"{prefix}{txt}"
            blocks.append(block)
            if title:
                titles.append(title)
            excerpt_docs.append({"title": title, "source": doc["source"], "excerpt": txt})
            used += len(block) + 1

        evidence = "\n".join(blocks)
        crag = crag_relevance_score(question, evidence)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "evidence": evidence,
            "titles": titles,
            "docs": excerpt_docs,
            "crag_relevance_score": crag,
            "elapsed_ms": elapsed_ms,
        }

    def close(self) -> None:
        with self._lock:
            self.conn.close()
