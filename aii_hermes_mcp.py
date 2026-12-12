#!/usr/bin/env python3
"""Zero-dependency Stdio MCP Server & CLI for Nous Portal / Hermes Agent (`4 GB RAM` friendly).

Exposes:
  1. `ground_fact`        - Queries fluid local facts + `645k` SQLite FTS5 pack + CRAG + Aii-Verifier gate.
  2. `verify_tool_action` - Pre-execution fail-closed tool-call provenance gate (`WRONG_TOOL`/`UNGROUNDED`).
  3. `remember_user_fact` - Persists pinned personality preferences or episodic user facts in `brain.db`.
  4. `recall_user_memory` - Retrieves pinned personality traits + recency-ranked episodic memories.
  5. `forget_user_memory` - Deletes stale/unwanted preferences or memories (`right to forget`).
  6. `upsert_knowledge_fact` - Adds live web/session facts straight into writable `fluid_facts` FTS5.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from aii_verifier.knowledge_fts5 import KnowledgeGrounder, resolve_default_db_path
from aii_verifier.persistent_memory import PersistentMemoryStore
from aii_verifier.receipts_core import GENESIS
from aii_verifier.service import evaluate_rag_item, evaluate_tool_item, ground_and_verify_item

PROTOCOL_VERSION = "2025-03-26"
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PROMPT_MARKER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class AiiHermesRuntime:
    """Lazy, low-RAM runtime combining `brain.db` (`PersistentMemoryStore`) + `645k` FTS5 DB."""

    def __init__(
        self,
        *,
        brain_db_path: Optional[str] = None,
        fts5_db_path: Optional[str] = None,
        fts5_db_url: Optional[str] = None,
    ) -> None:
        default_brain = str(ROOT_DIR / "data" / "brain.db")
        self.brain_db_path = brain_db_path or os.environ.get("AII_BRAIN_DB_PATH") or default_brain
        self.fts5_db_path = fts5_db_path or os.environ.get("AII_FTS5_DB_PATH") or None
        self.fts5_db_url = fts5_db_url or os.environ.get("AII_FTS5_DB_URL") or None
        self.llama_bin = os.environ.get("AII_LLAMA_BIN") or self._find_llama_bin()
        self.gguf_model = os.environ.get("AII_GGUF_MODEL") or self._find_gguf_model()
        self._memory: Optional[PersistentMemoryStore] = None
        self._grounder: Optional[KnowledgeGrounder] = None
        self._grounder_checked = False

    @staticmethod
    def _find_llama_bin() -> Optional[str]:
        candidates = (
            ROOT_DIR / "bin" / "llama-completion",
            ROOT_DIR / "bin" / "llama-cli",
            ROOT_DIR / "bin" / "llama-completion.exe",
            ROOT_DIR / "bin" / "llama-cli.exe",
        )
        for c in candidates:
            if c.exists():
                return str(c)
        return shutil.which("llama-completion") or shutil.which("llama-cli")

    @staticmethod
    def _find_gguf_model() -> Optional[str]:
        models_dir = ROOT_DIR / "models"
        if models_dir.exists():
            ggufs = sorted(models_dir.glob("*.gguf"))
            if ggufs:
                return str(ggufs[0])
        return None

    @property
    def memory(self) -> PersistentMemoryStore:
        if self._memory is None:
            self._memory = PersistentMemoryStore(self.brain_db_path, max_cache_kb=8000)
        return self._memory

    def get_grounder(self) -> Optional[KnowledgeGrounder]:
        if not self._grounder_checked:
            self._grounder_checked = True
            p = Path(self.fts5_db_path) if self.fts5_db_path else resolve_default_db_path(ROOT_DIR)
            if (p is not None and p.exists()) or self.fts5_db_url:
                self._grounder = KnowledgeGrounder(
                    db_path=str(p) if p is not None else None,
                    db_url=self.fts5_db_url,
                    max_cache_kb=16000,
                )
        return self._grounder

    def ground_fact(
        self,
        question: str,
        answer: str = "",
        two_hop: bool = False,
        max_docs: int = 3,
        gold: Optional[str] = None,
        model_id: str = "hermes-agent",
    ) -> Dict[str, Any]:
        fluid = self.memory.query_fluid_facts(question, max_docs=max_docs)
        grounder = self.get_grounder()

        static_res: Optional[Dict[str, Any]] = None
        if grounder is not None:
            static_res = ground_and_verify_item(
                question=question,
                grounder=grounder,
                answer=answer,
                two_hop=bool(two_hop),
                max_docs=int(max_docs),
                gold=gold,
                has_gold=gold is not None,
                model_id=model_id,
                emit_receipt=bool(answer.strip()),
                prev_hash=GENESIS,
            )

        fluid_ev = fluid.get("evidence", "").strip()
        fluid_crag = float(fluid.get("crag_relevance_score", 0.0) or 0.0)
        static_crag = (
            float(static_res.get("grounding", {}).get("crag_relevance_score", 0.0) or 0.0)
            if static_res is not None
            else 0.0
        )

        # Prefer fluid fresh facts when they match strongly or when static 645k DB is not mounted.
        if fluid_ev and (static_res is None or fluid_crag >= max(0.35, static_crag)):
            combined_ev = fluid_ev
            if static_res and static_res.get("evidence"):
                combined_ev = f"{fluid_ev}\n{static_res['evidence']}"[:1900]
            if answer.strip():
                res = evaluate_rag_item(
                    question=question,
                    evidence=combined_ev,
                    answer=answer,
                    gold=gold,
                    has_gold=gold is not None,
                    model_id=model_id,
                    emit_receipt=True,
                )
            else:
                res = {
                    "kind": "ground",
                    "question": question,
                    "status": "RETRIEVED",
                    "ok": True,
                }
            res["evidence"] = combined_ev
            res["grounded"] = True
            res["grounding"] = {
                "source_layer": "fluid_plus_645k" if static_res else "fluid_only",
                "titles": fluid["titles"] + (static_res["grounding"]["titles"] if static_res else []),
                "crag_relevance_score": max(fluid_crag, static_crag),
                "total_facts": grounder.total_facts if grounder else 0,
            }
            return res

        if static_res is not None:
            static_res.setdefault("grounding", {})["source_layer"] = "645k_sqlite_fts5"
            return static_res

        return {
            "kind": "ground",
            "question": question,
            "evidence": "",
            "status": "NO_EVIDENCE",
            "ok": False,
            "grounded": False,
            "grounding": {
                "source_layer": "none",
                "titles": [],
                "crag_relevance_score": 0.0,
                "total_facts": 0,
            },
        }

    def verify_tool_action(
        self,
        question: str,
        tool: str,
        args: Dict[str, Any],
        numeric_keys: Optional[List[str]] = None,
        date_keys: Optional[List[str]] = None,
        literal_keys: Optional[List[str]] = None,
        model_id: str = "hermes-agent",
    ) -> Dict[str, Any]:
        return evaluate_tool_item(
            question=question,
            tool=tool,
            args=args,
            numeric_keys=numeric_keys or (),
            date_keys=date_keys or (),
            literal_keys=literal_keys or (),
            model_id=model_id,
            emit_receipt=True,
        )

    def remember_user_fact(
        self,
        topic: str = "",
        fact: str = "",
        category: str = "episodic",
        pin_key: str = "",
        replace_topic: bool = False,
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if pin_key and fact:
            out["pref"] = self.memory.set_pref(pin_key, fact, pinned=True, source="hermes")
        if topic and fact:
            out["memory"] = self.memory.remember(
                topic, fact, category=category, replace_topic=bool(replace_topic)
            )
        if not out:
            raise ValueError("Provide `topic` + `fact` or `pin_key` + `fact`.")
        return out

    def recall_user_memory(self, query: str = "", k: int = 5) -> Dict[str, Any]:
        return self.memory.recall(query=query, k=int(k))

    def forget_user_memory(self, key_or_topic: str) -> Dict[str, int]:
        return self.memory.forget(key_or_topic)

    def upsert_knowledge_fact(
        self, title: str, note: str, source: str = "hermes_web"
    ) -> Dict[str, Any]:
        return self.memory.upsert_fluid_fact(title, note, source=source)

    def offline_grounded_qa(
        self,
        question: str,
        *,
        max_tokens: int = 64,
        two_hop: bool = False,
        max_docs: int = 2,
        verify: bool = True,
        threads: int = 4,
        use_memory: bool = True,
    ) -> Dict[str, Any]:
        """Run 0-quota offline Qwen3 GGUF inference grounded on local SQLite FTS5 + brain.db."""
        if not self.llama_bin or not Path(self.llama_bin).exists():
            raise RuntimeError("Offline llama binary not found (`AII_LLAMA_BIN` or bin/llama-completion).")
        if not self.gguf_model or not Path(self.gguf_model).exists():
            raise RuntimeError("Offline GGUF model not found (`AII_GGUF_MODEL` or models/*.gguf).")

        grounded = self.ground_fact(question, answer="", two_hop=two_hop, max_docs=max_docs)
        docs = (grounded.get("grounding") or {}).get("docs") or []
        if docs:
            formatted = "\n\n".join(
                f"[{idx}] {d.get('title', 'Fact')}: {d.get('excerpt', '')}"
                for idx, d in enumerate(docs, start=1)
                if d.get("excerpt")
            )
            evidence = formatted[:1450]
        else:
            evidence = str(grounded.get("evidence") or "")[:1450]

        mem_header = ""
        wants_personal = bool(
            re.search(r"\b(i|my|me|we|our|user|rule|pref|budget|goal|plan|chip|phone|hardware)\b", question, re.I)
        )
        if use_memory and (not evidence or wants_personal):
            rec = self.recall_user_memory(question, k=2)
            prefs = rec.get("pinned_prefs") or []
            if prefs:
                mem_header = "User Rules:\n" + "\n".join(f"- {p['key']}: {p['val']}" for p in prefs[:4]) + "\n\n"

        user_prompt = (
            f"{mem_header}Reference Knowledge:\n{evidence}\n\nQuestion: {question}\n"
            "Extract a concise answer (1-6 words) from Reference Knowledge above (or say UNANSWERABLE if absent):"
            if evidence
            else f"{mem_header}Question: {question}\nAnswer concisely (few words):"
        )
        chat_prompt = f"<|im_start|>user\n{user_prompt} /no_think<|im_end|>\n{_PROMPT_MARKER}"

        cmd = [
            str(self.llama_bin),
            "-m",
            str(self.gguf_model),
            "--special",
            "-no-cnv",
            "-p",
            chat_prompt,
            "-n",
            str(int(max_tokens)),
            "-c",
            "2048",
            "-t",
            str(int(threads)),
            "--temp",
            "0.0",
            "--no-display-prompt",
        ]

        run_env = dict(os.environ)
        bin_dir = str(Path(self.llama_bin).resolve().parent)
        existing_ld = run_env.get("LD_LIBRARY_PATH", "")
        run_env["LD_LIBRARY_PATH"] = f"{bin_dir}:{existing_ld}".rstrip(":")

        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            env=run_env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            raise RuntimeError(f"llama failed ({proc.returncode}): {(proc.stderr or proc.stdout)[:400]}")

        raw_out = proc.stdout or ""
        if _PROMPT_MARKER in raw_out:
            raw_out = raw_out.split(_PROMPT_MARKER, 1)[-1]
        for stop_tok in ("<|im_end|>", "<|endoftext|>", "[end of text]"):
            if stop_tok in raw_out:
                raw_out = raw_out.split(stop_tok, 1)[0]
        cleaned = _THINK_RE.sub("", raw_out).strip()
        answer = cleaned.splitlines()[0].strip() if cleaned else ""

        stderr_txt = proc.stderr or ""
        tok_s_match = re.search(
            r"(?:(?<!prompt )eval time\s*=.*?([\d.]+)\s+tokens per second|Generation:\s*([\d.]+)\s*t/s)",
            stderr_txt,
        )
        tok_per_sec = float(tok_s_match.group(1) or tok_s_match.group(2)) if tok_s_match else None

        verdict_obj: Optional[Dict[str, Any]] = None
        if verify and evidence and answer:
            verdict_obj = evaluate_rag_item(
                question=question,
                evidence=evidence,
                answer=answer,
                model_id=Path(self.gguf_model).name,
                emit_receipt=True,
            )

        return {
            "question": question,
            "answer": answer,
            "model": Path(self.gguf_model).name,
            "offline_zero_quota": True,
            "elapsed_ms": elapsed_ms,
            "tok_per_sec": tok_per_sec,
            "grounding": grounded.get("grounding", {}),
            "verification": verdict_obj,
        }

    def close(self) -> None:
        if self._memory is not None:
            self._memory.close()
            self._memory = None
        if self._grounder is not None:
            self._grounder.close()
            self._grounder = None


TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "ground_fact",
        "description": (
            "Query local 645k SQLite FTS5 knowledge + fluid session facts via BM25 & CRAG scoring, "
            "and optionally certify a candidate answer via Aii-Verifier + SHA-256 receipt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "answer": {"type": "string", "default": ""},
                "two_hop": {"type": "boolean", "default": False},
                "max_docs": {"type": "integer", "default": 3},
                "gold": {"type": "string"},
            },
            "required": ["question"],
        },
    },
    {
        "name": "verify_tool_action",
        "description": (
            "Pre-execution fail-closed provenance gate for agent tool calls (`WRONG_TOOL`, `UNGROUNDED`, "
            "`INVALID_ARGS`, `CERTIFIED`) catching hallucinated numbers, dates, or tool routing."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "tool": {"type": "string"},
                "args": {"type": "object"},
                "numeric_keys": {"type": "array", "items": {"type": "string"}},
                "date_keys": {"type": "array", "items": {"type": "string"}},
                "literal_keys": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["question", "tool", "args"],
        },
    },
    {
        "name": "remember_user_fact",
        "description": "Persist a pinned user personality preference (`pin_key`) and/or searchable episodic memory (`topic`, `fact`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "default": ""},
                "fact": {"type": "string"},
                "category": {"type": "string", "default": "episodic"},
                "pin_key": {"type": "string", "default": ""},
                "replace_topic": {"type": "boolean", "default": False},
            },
            "required": ["fact"],
        },
    },
    {
        "name": "recall_user_memory",
        "description": "Recall pinned user personality/rules plus recency-weighted episodic memories from `brain.db`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
                "k": {"type": "integer", "default": 5},
            },
        },
    },
    {
        "name": "forget_user_memory",
        "description": "Delete a preference key or episodic memory topic from `brain.db` (right-to-forget).",
        "inputSchema": {
            "type": "object",
            "properties": {"key_or_topic": {"type": "string"}},
            "required": ["key_or_topic"],
        },
    },
    {
        "name": "upsert_knowledge_fact",
        "description": "Store newly discovered web or document facts into writable `fluid_facts` SQLite FTS5.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "note": {"type": "string"},
                "source": {"type": "string", "default": "hermes_web"},
            },
            "required": ["title", "note"],
        },
    },
    {
        "name": "offline_grounded_qa",
        "description": "Zero-quota offline Qwen3 GGUF CPU inference grounded in `645k` SQLite FTS5 + `brain.db` + Aii-Verifier.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "max_tokens": {"type": "integer", "default": 64},
                "two_hop": {"type": "boolean", "default": False},
                "verify": {"type": "boolean", "default": True},
            },
            "required": ["question"],
        },
    },
]


def handle_jsonrpc_message(runtime: AiiHermesRuntime, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process one JSON-RPC 2.0 MCP message cleanly; returns response dict or None for notifications."""
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or msg_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "aii-fluid-memory", "version": "1.0.0"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOL_SCHEMAS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        dispatch = {
            "ground_fact": runtime.ground_fact,
            "verify_tool_action": runtime.verify_tool_action,
            "remember_user_fact": runtime.remember_user_fact,
            "recall_user_memory": runtime.recall_user_memory,
            "forget_user_memory": runtime.forget_user_memory,
            "upsert_knowledge_fact": runtime.upsert_knowledge_fact,
            "offline_grounded_qa": runtime.offline_grounded_qa,
        }
        fn = dispatch.get(str(name))
        if fn is None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            payload = fn(**args)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    "structuredContent": payload,
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Unsupported method: {method}"},
    }


def serve_stdio(runtime: AiiHermesRuntime) -> None:
    """Line-delimited JSON-RPC 2.0 MCP stdio server loop (zero external dependencies)."""
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = handle_jsonrpc_message(runtime, msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        runtime.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Aii Fluid SQLite Memory & Verifier MCP/CLI for Hermes")
    parser.add_argument("--brain-db", default=None)
    parser.add_argument("--fts5-db", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("mcp-stdio", help="Run zero-dependency MCP stdio server")
    g_p = sub.add_parser("ground", help="Ground & verify a question")
    g_p.add_argument("--question", required=True)
    g_p.add_argument("--answer", default="")
    g_p.add_argument("--two-hop", action="store_true")

    r_p = sub.add_parser("remember", help="Persist user preference or episodic memory")
    r_p.add_argument("--topic", default="")
    r_p.add_argument("--fact", required=True)
    r_p.add_argument("--pin-key", default="")
    r_p.add_argument("--replace", action="store_true")

    rc_p = sub.add_parser("recall", help="Recall pinned preferences & memories")
    rc_p.add_argument("--query", default="")
    rc_p.add_argument("--k", type=int, default=5)

    f_p = sub.add_parser("forget", help="Delete preference or memory topic")
    f_p.add_argument("--target", required=True)

    u_p = sub.add_parser("upsert-fact", help="Store live web fact into fluid_facts FTS5")
    u_p.add_argument("--title", required=True)
    u_p.add_argument("--note", required=True)
    u_p.add_argument("--source", default="hermes_web")

    o_p = sub.add_parser("offline-qa", help="Run zero-quota offline Qwen3 GGUF + FTS5 + verifier QA")
    o_p.add_argument("--question", required=True)
    o_p.add_argument("--max-tokens", type=int, default=64)
    o_p.add_argument("--two-hop", action="store_true")
    o_p.add_argument("--no-verify", action="store_true")

    args = parser.parse_args()
    runtime = AiiHermesRuntime(brain_db_path=args.brain_db, fts5_db_path=args.fts5_db)

    if args.cmd == "mcp-stdio":
        serve_stdio(runtime)
        return

    try:
        if args.cmd == "ground":
            out = runtime.ground_fact(args.question, answer=args.answer, two_hop=args.two_hop)
        elif args.cmd == "remember":
            out = runtime.remember_user_fact(
                topic=args.topic, fact=args.fact, pin_key=args.pin_key, replace_topic=args.replace
            )
        elif args.cmd == "recall":
            out = runtime.recall_user_memory(query=args.query, k=args.k)
        elif args.cmd == "forget":
            out = runtime.forget_user_memory(args.target)
        elif args.cmd == "upsert-fact":
            out = runtime.upsert_knowledge_fact(args.title, args.note, source=args.source)
        elif args.cmd == "offline-qa":
            out = runtime.offline_grounded_qa(
                args.question,
                max_tokens=args.max_tokens,
                two_hop=args.two_hop,
                verify=not args.no_verify,
            )
        else:
            raise ValueError(f"Unknown command: {args.cmd}")
        print(json.dumps(out, indent=2, ensure_ascii=False))
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
