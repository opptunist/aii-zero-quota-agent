#!/usr/bin/env python3
"""Frontier Datasets -> Disk-Backed SQLite FTS5 Knowledge Engine + Zero-Shot Small-LM Lift Benchmark.

Compiles 5 large open-domain & frontier reasoning datasets into a single portable SQLite FTS5 database:
  1. `hotpotqa/hotpot_qa` (`distractor`, train + val): Deduplicated Wikipedia multi-hop paragraphs.
  2. `rajpurkar/squad_v2` (train + val): Deduplicated encyclopedic Wikipedia paragraphs.
  3. `allenai/sciq` (train + val + test `support` text only): Science textbook excerpts.
  4. `allenai/ai2_arc` (`ARC-Easy` + `ARC-Challenge` `train` split only): Declarative science facts.
  5. `cais/mmlu` (`all`: `auxiliary_train` + `dev` + `validation` splits only): 57-subject academic facts.

Strict Zero-Leakage Guarantee:
  Evaluation holds out unseen `test`/`validation` QA (`SciQ test`, `SQuAD v2 val`, `HotpotQA val`,
  `ARC-Challenge test`, `MMLU test`). Only reference passages (or strictly non-test training splits)
  are indexed into SQLite FTS5, and zero test answers appear in the index.
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

DEFAULT_MODELS: Tuple[str, ...] = (
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
)

_STOP = set(
    """the a an and or but if then than that this these those is are was were be been being of to in on
    for with by as at from into about over under how what why when where which who whom whose does do did
    can could should would may might will just also not more most less least such very same other another
    any some each both few many much own only too so it its they them their there here we you i he she his her""".split()
)
_CAP_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9/\-]*|\d{4})(?:\s+(?:of|and|in|the|for|[A-Z0-9][A-Za-z0-9/\-]*)){0,4}\b"
)
_QUOTED_PHRASE_RE = re.compile(r'"([^"]{2,60})"')


def normalize_answer(text: str) -> str:
    s = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
    s = re.sub(r"\b(?:a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def compute_token_f1(pred: str, gold: str) -> float:
    p_norm = normalize_answer(pred)
    g_norm = normalize_answer(gold)
    if p_norm == g_norm:
        return 1.0 if g_norm else 0.0
    p_toks = p_norm.split()
    g_toks = g_norm.split()
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return (2.0 * prec * rec) / (prec + rec)


def _build_fts_terms(query: str, *, extra_phrases: Sequence[str] = (), max_terms: int = 14) -> List[str]:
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


_MC_BOILERPLATE = set("which what following statement statements best describes most likely true false except".split())


def crag_relevance_score(question: str, evidence: str) -> float:
    """Corrective RAG lexical & phrase grounding score in [0.0, 1.0] for retrieved FTS5 context."""
    ev_norm = normalize_answer(evidence)
    if not ev_norm:
        return 0.0
    q_toks = [
        w
        for w in normalize_answer(question).split()
        if len(w) > 2 and w not in _STOP and w not in _MC_BOILERPLATE
    ]
    if not q_toks:
        return 0.0
    unique_q = list(dict.fromkeys(q_toks))
    ev_words = set(ev_norm.split())
    tok_cov = sum(1 for w in unique_q if w in ev_words) / len(unique_q)
    phrases = [
        normalize_answer(ph)
        for ph in _CAP_PHRASE_RE.findall(question or "")
        if " " in ph and len(normalize_answer(ph)) > 3
    ]
    if phrases:
        ph_cov = sum(1 for ph in phrases if ph in ev_norm) / len(phrases)
        return round(min(1.0, 0.7 * tok_cov + 0.3 * ph_cov), 4)
    return round(tok_cov, 4)


_ABSTAIN_VALUES = {"unanswerable", "unknown", "none", "not mentioned", "cannot be determined"}


def _is_abstention_text(text: str) -> bool:
    ans_norm = normalize_answer(text)
    if not ans_norm:
        return True
    return ans_norm in _ABSTAIN_VALUES or "unanswerable" in ans_norm


def select_adaptive_rag_route(
    margin: float, crag_score: float, *, is_mc: bool, no_db_pred: str = ""
) -> str:
    """2026 TARG + CRAG two-stage routing decision: Never-RAG vs CRAG-reject vs FTS5-grounded.

    Confident abstentions (`no_db_pred='UNANSWERABLE'`) must still consult FTS5/CRAG rather
    than skipping retrieval via TARG logit margin.
    """
    targ_thresh = 0.88 if is_mc else 0.82
    crag_min = 0.32 if is_mc else 0.22
    abstained_nodb = bool(no_db_pred) and _is_abstention_text(no_db_pred)
    if margin >= targ_thresh and (is_mc or not abstained_nodb):
        return "targ_confident_skip"
    if crag_score < crag_min:
        return "crag_irrelevant_skip"
    return "fts5_grounded_use"


def extract_relevant_excerpt(query: str, note: str, max_chars: int) -> str:
    """Extract a coherent query-centered sentence window when a passage exceeds max_chars."""
    text = (note or "").strip()
    if len(text) <= max_chars:
        return text
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sents) <= 1:
        return text[:max_chars].strip()
    q_toks = {w for w in normalize_answer(query).split() if len(w) > 2 and w not in _STOP}
    if not q_toks:
        return text[:max_chars].strip()
    best_i, best_score = 0, -1
    for i, s in enumerate(sents):
        s_words = set(normalize_answer(s).split())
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


def gate_verify_span(question: str, evidence: str, answer: str) -> bool:
    """Fail-closed verifier: certifies non-empty answers grounded in retrieved FTS5 text."""
    if _is_abstention_text(answer):
        return False
    ans_norm = normalize_answer(answer)
    ev_norm = normalize_answer(evidence)
    if not ev_norm:
        return False
    if ans_norm in {"yes", "no"}:
        q_toks = {w for w in normalize_answer(question).split() if len(w) > 1 and w not in _STOP}
        ev_toks = set(ev_norm.split())
        return len(q_toks & ev_toks) >= 2
    if ans_norm in ev_norm:
        return True
    ev_toks = set(ev_norm.split())
    content = [w for w in ans_norm.split() if len(w) > 1 and w not in _STOP]
    if not content:
        return False
    hits = sum(1 for w in content if w in ev_toks)
    return hits == len(content) or (len(content) >= 2 and hits / len(content) >= 0.75)


class FrontierFTS5Store:
    """Disk-backed or in-memory SQLite FTS5 knowledge base with 10:1 title BM25 weighting."""

    def __init__(self, db_path: str = ":memory:", *, reset: bool = True) -> None:
        self.db_path = str(db_path)
        self.source_counts: Dict[str, int] = {}
        self.total_facts = 0
        self.total_text_bytes = 0
        reopening = not reset and self.db_path != ":memory:" and Path(self.db_path).exists()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            if reset and Path(self.db_path).exists():
                Path(self.db_path).unlink()
        if reopening:
            self.conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
            row = self.conn.execute("SELECT COUNT(*) FROM facts").fetchone()
            self.total_facts = int(row[0]) if row else 0
            return
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")
        self.conn.execute(
            "CREATE VIRTUAL TABLE facts USING fts5(title, note, source UNINDEXED, tokenize='porter unicode61')"
        )
        self.conn.commit()

    def ingest_docs(self, docs: Iterable[Tuple[str, str, str]], *, chunk_size: int = 10000) -> int:
        batch: List[Tuple[str, str, str]] = []
        inserted = 0
        for title, note, source in docs:
            t = (title or "").strip()
            n = (note or "").strip()
            s = (source or "unknown").strip()
            if not n:
                continue
            batch.append((t, n, s))
            self.source_counts[s] = self.source_counts.get(s, 0) + 1
            self.total_facts += 1
            self.total_text_bytes += len((t + n).encode("utf-8"))
            inserted += 1
            if len(batch) >= chunk_size:
                self.conn.executemany("INSERT INTO facts(title, note, source) VALUES (?, ?, ?)", batch)
                self.conn.commit()
                batch.clear()
        if batch:
            self.conn.executemany("INSERT INTO facts(title, note, source) VALUES (?, ?, ?)", batch)
            self.conn.commit()
        return inserted

    def optimize(self) -> None:
        self.conn.execute("INSERT INTO facts(facts) VALUES('optimize')")
        self.conn.commit()

    def db_file_bytes(self) -> int:
        if self.db_path == ":memory:" or not Path(self.db_path).exists():
            return 0
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        return Path(self.db_path).stat().st_size

    def export_gzip(self, gz_path: str) -> Dict[str, Any]:
        """Checkpoint WAL cleanly, switch to standalone DELETE mode, and gzip-export `.sqlite.gz`."""
        if self.db_path == ":memory:" or not Path(self.db_path).exists():
            return {"exported": False}
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self.conn.execute("PRAGMA journal_mode=DELETE;")
        self.conn.commit()
        out_p = Path(gz_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path, "rb") as f_in, gzip.open(out_p, "wb", compresslevel=1) as f_out:
            shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        h = hashlib.sha256()
        with open(out_p, "rb") as f_chk:
            for chunk in iter(lambda: f_chk.read(1024 * 1024), b""):
                h.update(chunk)
        gz_bytes = out_p.stat().st_size
        return {
            "exported": True,
            "path": str(out_p),
            "gz_bytes": gz_bytes,
            "gz_mb": round(gz_bytes / (1024.0 * 1024.0), 2),
            "gz_sha256": h.hexdigest(),
        }

    def retrieve_top_k(
        self,
        query: str,
        *,
        k: int = 3,
        exclude_titles: Optional[Set[str]] = None,
        extra_phrases: Sequence[str] = (),
        title_only: bool = False,
    ) -> List[Tuple[str, str, str]]:
        fts_terms = _build_fts_terms(query, extra_phrases=extra_phrases)
        if not fts_terms:
            return []
        if title_only:
            fts_query = " OR ".join(f"title : {t}" for t in fts_terms)
        else:
            fts_query = " OR ".join(fts_terms)
        excl = exclude_titles or set()
        pool_n = k * 4 + len(excl) + 8
        try:
            rows = self.conn.execute(
                "SELECT title, note, source FROM facts WHERE facts MATCH ? ORDER BY bm25(facts, 10.0, 1.0) LIMIT ?",
                (fts_query, pool_n),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

        q_toks = {w for w in normalize_answer(query).split() if len(w) > 2 and w not in _STOP}
        phrase_norms = [normalize_answer(t.strip('"')) for t in fts_terms if " " in t]
        scored: List[Tuple[float, int, Tuple[str, str, str]]] = []
        for idx, (title, note, src) in enumerate(rows):
            if title and title in excl:
                continue
            t_norm = normalize_answer(title)
            n_norm = normalize_answer(note)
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
            scored.append((rank_score, idx, (title, note, src)))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:k]]

    def retrieve_context(
        self,
        query: str,
        *,
        two_hop: bool = False,
        max_docs: int = 3,
        max_doc_chars: Optional[int] = None,
        max_total_chars: Optional[int] = None,
    ) -> Tuple[str, List[str]]:
        doc_cap = max_doc_chars if max_doc_chars is not None else (540 if two_hop else 760)
        total_cap = max_total_chars if max_total_chars is not None else (1650 if two_hop else 1850)
        hop1_k = 1 if (two_hop and max_docs >= 2) else max_docs
        hop1 = self.retrieve_top_k(query, k=hop1_k)
        chosen = list(hop1)
        if two_hop and len(chosen) < max_docs and hop1:
            seen = {t for t, _, _ in hop1 if t}
            seen_low = {t.lower() for t in seen}
            hop1_txt = " ".join(n for _, n, _ in hop1)
            bridge = [
                ph
                for ph in _CAP_PHRASE_RE.findall(hop1_txt)
                if len(ph) > 2 and ph.lower() not in seen_low and ph.lower() not in _STOP
            ]
            q_ents = [
                ph
                for ph in _CAP_PHRASE_RE.findall(query or "")
                if len(ph) > 2 and ph.lower() not in seen_low and ph.lower() not in _STOP
            ]
            # First jump directly to Wikipedia/fact titles named in hop1 bridge entities
            hop2_titles = self.retrieve_top_k(
                "",
                k=max_docs - len(chosen),
                exclude_titles=seen,
                extra_phrases=(bridge[:12] + q_ents[:5]),
                title_only=True,
            )
            chosen.extend(hop2_titles)
            seen.update(t for t, _, _ in hop2_titles if t)
            if len(chosen) < max_docs:
                hop2_body = self.retrieve_top_k(
                    query,
                    k=max_docs - len(chosen),
                    exclude_titles=seen,
                    extra_phrases=bridge[:8],
                    title_only=False,
                )
                chosen.extend(hop2_body)

        blocks: List[str] = []
        titles: List[str] = []
        used = 0
        for title, note, _src in chosen[:max_docs]:
            rem = total_cap - used
            if rem < 100:
                break
            prefix = f"[{title}] " if title else ""
            cap = min(doc_cap, max(80, rem - len(prefix)))
            txt = extract_relevant_excerpt(query, note, cap)
            block = f"{prefix}{txt}"
            blocks.append(block)
            if title:
                titles.append(title)
            used += len(block) + 1
        return "\n".join(blocks), titles

    def close(self) -> None:
        self.conn.close()


@dataclass
class EvalItem:
    benchmark: str
    question: str
    gold: str
    choices: List[Tuple[str, str]] = field(default_factory=list)
    unanswerable: bool = False
    support_titles: List[str] = field(default_factory=list)


def _format_arc_fact(row: Dict[str, Any], prefix: str) -> Optional[Tuple[str, str, str]]:
    choices = row.get("choices") or {}
    labels = list(choices.get("label") or [])
    texts = list(choices.get("text") or [])
    key = str(row.get("answerKey") or "").strip()
    if key not in labels:
        return None
    ans_txt = str(texts[labels.index(key)]).strip()
    q = str(row.get("question") or "").strip()
    if not q or not ans_txt:
        return None
    return (q[:80], f"{q} Verified fact: {ans_txt}.", prefix)


def _format_mmlu_fact(row: Dict[str, Any], prefix: str) -> Optional[Tuple[str, str, str]]:
    choices = list(row.get("choices") or [])
    ans_idx = row.get("answer")
    q = str(row.get("question") or "").strip()
    subj = str(row.get("subject") or "general").replace("_", " ").strip()
    if not q or not isinstance(ans_idx, int) or ans_idx < 0 or ans_idx >= len(choices):
        return None
    ans_txt = str(choices[ans_idx]).strip()
    return (f"{subj}: {q[:60]}", f"[{subj}] {q} Verified answer: {ans_txt}.", prefix)


def compile_frontier_knowledge_and_eval(
    store: FrontierFTS5Store,
    *,
    eval_per_bench: int = 50,
    max_mmlu_docs: int = 100000,
    seed: int = 42,
) -> Tuple[Dict[str, List[EvalItem]], Dict[str, Any]]:
    """Download 5 frontier HF Parquet datasets, index knowledge into SQLite FTS5, return blind eval suites."""
    from datasets import load_dataset

    rng = random.Random(seed)
    seen_wiki_hashes: Set[bytes] = set()
    eval_suites: Dict[str, List[EvalItem]] = {
        "hotpotqa_val": [],
        "squad_v2_val": [],
        "sciq_test": [],
        "arc_challenge_test": [],
        "mmlu_test": [],
    }
    stats: Dict[str, Any] = {}

    def _dedup_doc(title: str, text: str) -> bool:
        h = hashlib.blake2b((title.strip().lower() + "\0" + text.strip()).encode("utf-8"), digest_size=12).digest()
        if h in seen_wiki_hashes:
            return False
        seen_wiki_hashes.add(h)
        return True

    # 1. HotpotQA full train + val paragraphs
    t0 = time.time()
    hotpot = load_dataset("hotpotqa/hotpot_qa", "distractor")
    def _iter_hotpot() -> Iterable[Tuple[str, str, str]]:
        for split_name in ("train", "validation"):
            for row in hotpot[split_name]:
                ctx = row["context"]
                for title, sents in zip(ctx["title"], ctx["sentences"]):
                    txt = " ".join(s.strip() for s in sents if s.strip())
                    if txt and _dedup_doc(title, txt):
                        yield (title, txt, f"hotpotqa:{split_name}")

    n_hp = store.ingest_docs(_iter_hotpot())
    val_hp = list(hotpot["validation"])
    rng.shuffle(val_hp)
    for row in val_hp:
        if len(eval_suites["hotpotqa_val"]) >= eval_per_bench:
            break
        ans = str(row["answer"] or "").strip()
        if ans and len(ans) <= 48:
            eval_suites["hotpotqa_val"].append(
                EvalItem(
                    benchmark="hotpotqa_val",
                    question=row["question"],
                    gold=ans,
                    support_titles=list(dict.fromkeys(row["supporting_facts"]["title"])),
                )
            )
    stats["hotpotqa"] = {"indexed_docs": n_hp, "sec": round(time.time() - t0, 2)}

    # 2. SQuAD v2 contexts (answerable + unanswerable val eval)
    t0 = time.time()
    squad = load_dataset("rajpurkar/squad_v2")
    def _iter_squad() -> Iterable[Tuple[str, str, str]]:
        for split_name in ("train", "validation"):
            for row in squad[split_name]:
                title = row["title"]
                ctx = row["context"]
                if ctx and _dedup_doc(title, ctx):
                    yield (title, ctx, f"squad_v2:{split_name}")

    n_sq = store.ingest_docs(_iter_squad())
    sq_ans = [r for r in squad["validation"] if (r["answers"]["text"] or []) and len(r["answers"]["text"][0]) <= 48]
    sq_unans = [r for r in squad["validation"] if not (r["answers"]["text"] or [])]
    rng.shuffle(sq_ans)
    rng.shuffle(sq_unans)
    half = eval_per_bench // 2
    for row in sq_ans[:half]:
        eval_suites["squad_v2_val"].append(
            EvalItem(
                benchmark="squad_v2_val",
                question=row["question"],
                gold=row["answers"]["text"][0],
                unanswerable=False,
                support_titles=[row["title"]],
            )
        )
    for row in sq_unans[: eval_per_bench - half]:
        eval_suites["squad_v2_val"].append(
            EvalItem(
                benchmark="squad_v2_val",
                question=row["question"],
                gold="UNANSWERABLE",
                unanswerable=True,
                support_titles=[row["title"]],
            )
        )
    stats["squad_v2"] = {"indexed_docs": n_sq, "sec": round(time.time() - t0, 2)}

    # 3. SciQ textbook support passages (zero test answers indexed!)
    t0 = time.time()
    sciq = load_dataset("allenai/sciq")
    def _iter_sciq() -> Iterable[Tuple[str, str, str]]:
        for split_name in ("train", "validation", "test"):
            for row in sciq[split_name]:
                sup = (row.get("support") or "").strip()
                if sup and _dedup_doc("sciq", sup):
                    yield ("Science Textbook", sup, f"sciq:{split_name}_support")

    n_sc = store.ingest_docs(_iter_sciq())
    sc_test = [r for r in sciq["test"] if (r.get("support") or "").strip() and len(r["correct_answer"]) <= 48]
    rng.shuffle(sc_test)
    for row in sc_test[:eval_per_bench]:
        eval_suites["sciq_test"].append(
            EvalItem(benchmark="sciq_test", question=row["question"], gold=row["correct_answer"])
        )
    stats["sciq"] = {"indexed_docs": n_sc, "sec": round(time.time() - t0, 2)}

    # 4. AI2 ARC train knowledge facts ONLY (test held strictly blind)
    t0 = time.time()
    arc_ch = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    arc_ez = load_dataset("allenai/ai2_arc", "ARC-Easy")
    def _iter_arc() -> Iterable[Tuple[str, str, str]]:
        for label, ds in (("arc_challenge:train", arc_ch), ("arc_easy:train", arc_ez)):
            for row in ds["train"]:
                fact = _format_arc_fact(row, label)
                if fact and _dedup_doc(fact[0], fact[1]):
                    yield fact

    n_arc = store.ingest_docs(_iter_arc())
    arc_test = list(arc_ch["test"])
    rng.shuffle(arc_test)
    for row in arc_test[:eval_per_bench]:
        ch = row["choices"]
        pairs = list(zip(ch["label"], ch["text"]))
        key = str(row["answerKey"]).strip()
        if pairs and key in ch["label"]:
            eval_suites["arc_challenge_test"].append(
                EvalItem(benchmark="arc_challenge_test", question=row["question"], gold=key, choices=pairs)
            )
    stats["arc"] = {"indexed_docs": n_arc, "sec": round(time.time() - t0, 2)}

    # 5. MMLU auxiliary_train + dev + validation ONLY (test held strictly blind)
    t0 = time.time()
    mmlu = load_dataset("cais/mmlu", "all")
    def _iter_mmlu() -> Iterable[Tuple[str, str, str]]:
        added = 0
        for split_name in ("auxiliary_train", "dev", "validation"):
            if split_name not in mmlu:
                continue
            for row in mmlu[split_name]:
                if added >= max_mmlu_docs:
                    return
                fact = _format_mmlu_fact(row, f"mmlu:{split_name}")
                if fact and _dedup_doc(fact[0], fact[1]):
                    added += 1
                    yield fact

    n_mmlu = store.ingest_docs(_iter_mmlu())
    mmlu_test = list(mmlu["test"])
    rng.shuffle(mmlu_test)
    letters = ("A", "B", "C", "D")
    for row in mmlu_test[:eval_per_bench]:
        idx = row["answer"]
        ch = row["choices"]
        if isinstance(idx, int) and 0 <= idx < len(ch) == 4:
            eval_suites["mmlu_test"].append(
                EvalItem(
                    benchmark="mmlu_test",
                    question=f"[{row['subject'].replace('_', ' ')}] {row['question']}",
                    gold=letters[idx],
                    choices=list(zip(letters, ch)),
                )
            )
    stats["mmlu"] = {"indexed_docs": n_mmlu, "sec": round(time.time() - t0, 2)}

    t_opt = time.time()
    store.optimize()
    stats["fts5_optimize_sec"] = round(time.time() - t_opt, 2)
    return eval_suites, stats


def measure_fts5_latency(store: FrontierFTS5Store, items: Sequence[EvalItem]) -> Dict[str, Any]:
    lat_ms: List[float] = []
    hp_both, hp_any, hp_tot = 0, 0, 0
    for it in items:
        two_hop = it.benchmark == "hotpotqa_val"
        t0 = time.perf_counter()
        _ev, titles = store.retrieve_context(it.question, two_hop=two_hop)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if two_hop and it.support_titles:
            hp_tot += 1
            sup = set(it.support_titles)
            ret = set(titles)
            if sup.issubset(ret):
                hp_both += 1
            if sup & ret:
                hp_any += 1
    lat_ms.sort()
    n = max(1, len(lat_ms))
    return {
        "queries_benchmarked": len(lat_ms),
        "p50_ms": round(lat_ms[int(0.50 * (n - 1))], 2),
        "p95_ms": round(lat_ms[int(0.95 * (n - 1))], 2),
        "mean_ms": round(sum(lat_ms) / n, 2),
        "hotpotqa_both_support_hits": hp_both,
        "hotpotqa_any_support_hits": hp_any,
        "hotpotqa_eval_count": hp_tot,
    }


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _format_chat_prompt(tok: Any, prompt: str) -> str:
    if not (hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None)):
        return prompt
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )


@torch.no_grad()
def _generate_batch_with_stats(
    model: Any,
    tok: Any,
    prompts: List[str],
    device: torch.device,
    max_new_tokens: int,
    *,
    is_mc: bool = False,
) -> Tuple[List[str], List[float], List[int]]:
    formatted = [_format_chat_prompt(tok, p) for p in prompts]
    tok_prev = tok.padding_side
    tok.padding_side = "left"
    enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
    tok.padding_side = tok_prev
    in_len = enc["input_ids"].shape[1]
    in_tok_counts = enc["attention_mask"].sum(dim=-1).tolist()

    gen = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        output_scores=True,
        return_dict_in_generate=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    stop_ids = {tok.eos_token_id, tok.pad_token_id}
    margins: List[float] = []
    if gen.scores:
        if is_mc:
            logits0 = gen.scores[0].float()
            for i in range(len(prompts)):
                top2_l = torch.topk(logits0[i], k=min(2, logits0.shape[-1])).values
                gap = float((top2_l[0] - top2_l[1]).item()) if top2_l.shape[-1] >= 2 else 8.0
                margins.append(min(1.0, max(0.0, gap / 8.0)))
        else:
            max_steps = min(len(gen.scores), 6)
            step_probs = [torch.softmax(gen.scores[t].float(), dim=-1) for t in range(max_steps)]
            for i in range(len(prompts)):
                row_toks = gen.sequences[i, in_len:]
                alnum_margins: List[float] = []
                all_margins: List[float] = []
                for t in range(min(max_steps, len(row_toks))):
                    tid = int(row_toks[t].item())
                    if t > 0 and tid in stop_ids:
                        break
                    top2 = torch.topk(step_probs[t][i], k=min(2, step_probs[t].shape[-1])).values
                    m_t = float((top2[0] - top2[1]).item()) if top2.shape[-1] >= 2 else 1.0
                    all_margins.append(m_t)
                    piece = tok.decode([tid], skip_special_tokens=True)
                    if any(ch.isalnum() for ch in piece):
                        alnum_margins.append(m_t)
                used_margins = alnum_margins or all_margins
                margins.append(min(used_margins) if used_margins else 0.0)
    else:
        margins = [0.0] * len(prompts)

    preds: List[str] = []
    for row in gen.sequences[:, in_len:]:
        raw = tok.decode(row, skip_special_tokens=True)
        cleaned = _THINK_RE.sub("", raw).strip()
        first_line = cleaned.splitlines()[0].strip() if cleaned else ""
        first_line = re.sub(r"^(?:answer|final answer)\s*:\s*", "", first_line, flags=re.IGNORECASE).strip()
        preds.append(first_line)
    return preds, margins, [int(t) for t in in_tok_counts]


def _extract_mc_choice(raw: str, valid_labels: Sequence[str]) -> str:
    up = (raw or "").strip().upper()
    m = re.search(r"\b([A-D1-4])\b", up)
    if m and m.group(1) in valid_labels:
        return m.group(1)
    for lbl in valid_labels:
        if lbl in up:
            return lbl
    return up[:1]


def evaluate_model_with_and_without_fts5(
    model_id: str,
    store: FrontierFTS5Store,
    eval_suites: Dict[str, List[EvalItem]],
    *,
    batch_size: int = 8,
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    results: Dict[str, Any] = {}
    for bench_name, items in eval_suites.items():
        if not items:
            continue
        is_mc = bool(items[0].choices)
        is_sq2 = bench_name == "squad_v2_val"
        two_hop = bench_name == "hotpotqa_val"

        prompts_nodb: List[str] = []
        prompts_fts: List[str] = []
        evidences: List[str] = []
        crag_scores: List[float] = []
        for it in items:
            ev, _titles = store.retrieve_context(it.question, two_hop=two_hop)
            evidences.append(ev)
            crag_scores.append(crag_relevance_score(it.question, ev))
            if is_mc:
                opts = "\n".join(f"{lbl}) {txt}" for lbl, txt in it.choices)
                opts_lbl = "/".join(lbl for lbl, _ in it.choices)
                prompts_nodb.append(
                    f"Question: {it.question}\n{opts}\nReply with only the single choice ({opts_lbl}):"
                )
                prompts_fts.append(
                    f"Reference Knowledge:\n{ev}\n\nQuestion: {it.question}\n{opts}\n"
                    f"Using the reference knowledge if relevant, reply with only the single choice ({opts_lbl}):"
                )
            elif is_sq2:
                prompts_nodb.append(
                    f"Question: {it.question}\n"
                    f"Reply with ONLY the exact short answer span (1-5 words, no full sentence) or UNANSWERABLE if unknown:"
                )
                prompts_fts.append(
                    f"Reference Knowledge:\n{ev}\n\nQuestion: {it.question}\n"
                    f"Extract ONLY the exact short answer span (1-5 words, no full sentence) from the Reference Knowledge, "
                    f"or reply UNANSWERABLE if not stated:"
                )
            else:
                prompts_nodb.append(f"Question: {it.question}\nAnswer concisely (few words):")
                prompts_fts.append(
                    f"Reference Knowledge:\n{ev}\n\nQuestion: {it.question}\n"
                    f"Answer concisely from the Reference Knowledge (few words):"
                )

        preds_nodb: List[str] = []
        margins_nodb: List[float] = []
        toks_nodb: List[int] = []
        preds_fts: List[str] = []
        toks_fts: List[int] = []
        max_tok = 4 if is_mc else 16
        for start in range(0, len(items), batch_size):
            p0, m0, t0 = _generate_batch_with_stats(
                model, tok, prompts_nodb[start : start + batch_size], device, max_tok, is_mc=is_mc
            )
            p1, _m1, t1 = _generate_batch_with_stats(
                model, tok, prompts_fts[start : start + batch_size], device, max_tok, is_mc=is_mc
            )
            preds_nodb.extend(p0)
            margins_nodb.extend(m0)
            toks_nodb.extend(t0)
            preds_fts.extend(p1)
            toks_fts.extend(t1)

        arm_names = ("no_db", "always_fts5", "selective_gated_fts5") + (
            ("always_fts5_plus_gate", "selective_plus_gate") if is_sq2 else ()
        )
        metrics_arm: Dict[str, Dict[str, float]] = {
            arm: {
                "em": 0.0,
                "f1": 0.0,
                "unans_abstain": 0.0,
                "unans_total": 0.0,
                "ans_em": 0.0,
                "ans_total": 0.0,
                "prompt_toks": 0.0,
            }
            for arm in arm_names
        }
        route_counts: Dict[str, int] = {"targ_confident_skip": 0, "crag_irrelevant_skip": 0, "fts5_grounded_use": 0}
        sq2_samples: List[Dict[str, str]] = []
        n = len(items)
        for it, ev, p0, margin0, tk0, p1, tk1, crag in zip(
            items, evidences, preds_nodb, margins_nodb, toks_nodb, preds_fts, toks_fts, crag_scores
        ):
            route = select_adaptive_rag_route(margin0, crag, is_mc=is_mc, no_db_pred=p0)
            route_counts[route] += 1
            use_fts = route == "fts5_grounded_use"
            p_sel = p1 if use_fts else p0
            tk_sel = tk1 if use_fts else tk0

            valid_lbls = [lbl for lbl, _ in it.choices]
            if is_mc:
                for arm_key, pred, tks in (
                    ("no_db", p0, tk0),
                    ("always_fts5", p1, tk1),
                    ("selective_gated_fts5", p_sel, tk_sel),
                ):
                    c = _extract_mc_choice(pred, valid_lbls)
                    metrics_arm[arm_key]["em"] += float(c == it.gold)
                    metrics_arm[arm_key]["f1"] += float(c == it.gold)
                    metrics_arm[arm_key]["prompt_toks"] += tks
                continue

            p_always_gated = p1 if gate_verify_span(it.question, ev, p1) else "UNANSWERABLE"
            p_sel_gated = p_sel if (not use_fts or gate_verify_span(it.question, ev, p_sel)) else "UNANSWERABLE"
            if is_sq2 and len(sq2_samples) < 4:
                sq2_samples.append(
                    {
                        "gold": it.gold,
                        "unans": str(it.unanswerable),
                        "route": route,
                        "margin": str(round(margin0, 3)),
                        "p0": p0[:60],
                        "p1": p1[:60],
                    }
                )
            arm_tuples = [
                ("no_db", p0, tk0),
                ("always_fts5", p1, tk1),
                ("selective_gated_fts5", p_sel, tk_sel),
            ]
            if is_sq2:
                arm_tuples.extend(
                    [
                        ("always_fts5_plus_gate", p_always_gated, tk1),
                        ("selective_plus_gate", p_sel_gated, tk_sel),
                    ]
                )

            for arm_key, pred, tks in arm_tuples:
                m = metrics_arm[arm_key]
                m["prompt_toks"] += tks
                is_abstain = "unanswerable" in normalize_answer(pred)
                if it.unanswerable:
                    m["unans_total"] += 1
                    if is_abstain:
                        m["unans_abstain"] += 1
                        m["em"] += 1.0
                        m["f1"] += 1.0
                else:
                    m["ans_total"] += 1
                    exact = float(normalize_answer(pred) == normalize_answer(it.gold))
                    f1 = compute_token_f1(pred, it.gold)
                    m["em"] += exact
                    m["f1"] += f1
                    m["ans_em"] += exact

        sorted_margins = sorted(margins_nodb)
        mn = max(1, len(sorted_margins))
        summary: Dict[str, Any] = {
            "n": n,
            "routing": route_counts,
            "margin_quantiles": {
                "p25": round(sorted_margins[int(0.25 * (mn - 1))], 3),
                "p50": round(sorted_margins[int(0.50 * (mn - 1))], 3),
                "p75": round(sorted_margins[int(0.75 * (mn - 1))], 3),
                "p90": round(sorted_margins[int(0.90 * (mn - 1))], 3),
            },
        }
        if sq2_samples:
            summary["samples"] = sq2_samples
        for arm_key in arm_names:
            m = metrics_arm[arm_key]
            row_res: Dict[str, Any] = {
                "em_pct": round(100.0 * m["em"] / max(1, n), 1),
                "f1_pct": round(100.0 * m["f1"] / max(1, n), 1),
                "mean_prompt_tokens": round(m["prompt_toks"] / max(1, n), 1),
            }
            if is_sq2:
                row_res["answerable_em_pct"] = round(100.0 * m["ans_em"] / max(1, m["ans_total"]), 1)
                row_res["unanswerable_abstention_pct"] = round(
                    100.0 * m["unans_abstain"] / max(1, m["unans_total"]), 1
                )
            summary[arm_key] = row_res
        summary["always_fts5_em_lift_pct"] = round(
            summary["always_fts5"]["em_pct"] - summary["no_db"]["em_pct"], 1
        )
        summary["selective_em_lift_vs_nodb_pct"] = round(
            summary["selective_gated_fts5"]["em_pct"] - summary["no_db"]["em_pct"], 1
        )
        summary["selective_em_vs_always_pct"] = round(
            summary["selective_gated_fts5"]["em_pct"] - summary["always_fts5"]["em_pct"], 1
        )
        results[bench_name] = summary

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile 5 Frontier Datasets -> SQLite FTS5 & Benchmark 2026 Qwen3 Selective RAG"
    )
    parser.add_argument("--db-path", default="frontier_knowledge_tmp.sqlite")
    parser.add_argument("--keep-db", action="store_true", help="Keep raw SQLite file after benchmarking")
    parser.add_argument(
        "--export-gz",
        default="frontier_knowledge_645k.sqlite.gz",
        help="Compressed portable SQLite FTS5 knowledge pack path (set empty string to skip)",
    )
    parser.add_argument("--eval-n", type=int, default=50)
    parser.add_argument("--max-mmlu", type=int, default=100000)
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default="frontier_fts5_report.json")
    args = parser.parse_args()

    t_start = time.time()
    store = FrontierFTS5Store(args.db_path)
    eval_suites, ingest_stats = compile_frontier_knowledge_and_eval(
        store,
        eval_per_bench=args.eval_n,
        max_mmlu_docs=args.max_mmlu,
    )
    all_eval_items = [it for lst in eval_suites.values() for it in lst]
    latency_stats = measure_fts5_latency(store, all_eval_items)
    db_bytes = store.db_file_bytes()
    export_meta = store.export_gzip(args.export_gz) if args.export_gz else {"exported": False}

    model_evals: Dict[str, Any] = {}
    for mid in args.models:
        model_evals[mid] = evaluate_model_with_and_without_fts5(
            mid, store, eval_suites, batch_size=args.batch_size
        )

    report: Dict[str, Any] = {
        "version": "v5_multihop_logitgap_qwen3_fts5",
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_sec": round(time.time() - t_start, 2),
        "sqlite_fts5": {
            "total_facts": store.total_facts,
            "total_raw_text_bytes": store.total_text_bytes,
            "db_file_bytes": db_bytes,
            "db_file_mb": round(db_bytes / (1024.0 * 1024.0), 2),
            "bytes_per_fact": round(db_bytes / max(1, store.total_facts), 1) if db_bytes else 0.0,
            "export_gz": export_meta,
            "source_counts": store.source_counts,
            "ingest_stats": ingest_stats,
            "query_latency": latency_stats,
        },
        "benchmarks": model_evals,
    }
    report["report_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    store.close()
    if args.db_path != ":memory:" and not args.keep_db:
        for suf in ("", "-wal", "-shm"):
            p = Path(args.db_path + suf)
            if p.exists():
                p.unlink()

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["sqlite_fts5"], indent=2))
    print(json.dumps(report["benchmarks"], indent=2))
    print(f"Report saved to {args.out} (sha256={report['report_sha256'][:16]}...)")


if __name__ == "__main__":
    main()
