"""Shared verification and audit logic for batch Apify Actor runs, REST endpoints, and MCP tools."""

import json
from typing import Any, Dict, List, Optional, Sequence

from .gate import canon, judge
from .knowledge_fts5 import KnowledgeGrounder
from .receipts_core import GENESIS, build_record, verify_jsonl_text, verify_records
from .tool_gate import verify_generic_spans, verify_tool_call

BUILTIN_TOOLS = frozenset({"date_op", "check", "convert", "finance", "base_op", "prec", "calc"})


def containment_accepts(answer: str, evidence: str) -> bool:
    """Return True if naive substring containment would accept `answer` against `evidence`."""
    norm_answer = canon(answer or "")
    return bool(norm_answer) and norm_answer in canon(evidence or "")


def is_answer_correct(answer: Any, gold: Any) -> Optional[bool]:
    """Compare candidate answer with optional ground-truth `gold` (None/'' means unanswerable)."""
    if gold is None and not isinstance(gold, (int, float)):
        return None
    if isinstance(gold, str) and gold.strip() == "":
        return False
    try:
        return float(str(answer).replace(",", "").replace("%", "")) == float(
            str(gold).replace(",", "").replace("%", "")
        )
    except (TypeError, ValueError):
        return canon(str(answer or "")) == canon(str(gold))


def evaluate_rag_item(
    *,
    question: str,
    evidence: str,
    answer: str,
    item_id: Optional[Any] = None,
    gold: Optional[Any] = None,
    has_gold: bool = False,
    model_id: str = "rag-under-test",
    emit_receipt: bool = True,
    seq: int = 0,
    prev_hash: str = GENESIS,
) -> Dict[str, Any]:
    """Run RAG sufficiency verification + containment baseline comparison + optional SHA-256 receipt."""
    verdict = judge(question, evidence, answer)
    naive_accepted = containment_accepts(answer, evidence)

    out: Dict[str, Any] = {
        "kind": "rag",
        "id": item_id,
        "question": question,
        "answer": answer,
        "status": verdict.status,
        "ok": verdict.ok,
        "reason": verdict.reason,
        "answer_type": verdict.answer_type,
        "support": round(verdict.support, 4),
        "candidates": verdict.candidates,
        "better": verdict.better,
        "containment_would_accept": naive_accepted,
        "caught_containment_false_positive": bool(naive_accepted and not verdict.ok),
    }
    if has_gold:
        correct = is_answer_correct(answer, gold) if gold is not None else False
        out["gold"] = gold
        out["gold_correct"] = correct
        out["containment_error"] = bool(naive_accepted and not correct)
        out["gate_error"] = bool(verdict.ok and not correct)

    if emit_receipt:
        receipt = build_record(
            seq=seq,
            question=question,
            evidence=evidence,
            answer=answer,
            model_id=model_id or "rag-under-test",
            prev_hash=prev_hash,
        )
        out["receipt"] = receipt
    return out


def ground_and_verify_item(
    *,
    question: str,
    grounder: KnowledgeGrounder,
    answer: Optional[str] = None,
    two_hop: bool = False,
    max_docs: int = 3,
    item_id: Optional[Any] = None,
    gold: Optional[Any] = None,
    has_gold: bool = False,
    model_id: str = "rag-under-test",
    emit_receipt: bool = True,
    seq: int = 0,
    prev_hash: str = GENESIS,
) -> Dict[str, Any]:
    """Retrieve grounded evidence via FTS5, then run fail-closed RAG verification & receipting."""
    grounded = grounder.ground(question, two_hop=two_hop, max_docs=max_docs)
    evidence = grounded["evidence"]
    grounding_meta = {
        "titles": grounded["titles"],
        "docs": grounded["docs"],
        "crag_relevance_score": grounded["crag_relevance_score"],
        "two_hop": bool(two_hop),
        "elapsed_ms": grounded["elapsed_ms"],
        "total_facts": grounder.total_facts,
    }

    ans_str = "" if answer is None else str(answer)
    if ans_str.strip() == "":
        out: Dict[str, Any] = {
            "kind": "ground",
            "id": item_id,
            "question": question,
            "evidence": evidence,
            "status": "RETRIEVED" if evidence else "NO_EVIDENCE",
            "ok": bool(evidence),
            "grounded": True,
            "grounding": grounding_meta,
        }
        return out

    out = evaluate_rag_item(
        question=question,
        evidence=evidence,
        answer=ans_str,
        item_id=item_id,
        gold=gold,
        has_gold=has_gold,
        model_id=model_id,
        emit_receipt=emit_receipt,
        seq=seq,
        prev_hash=prev_hash,
    )
    out["evidence"] = evidence
    out["grounded"] = True
    out["grounding"] = grounding_meta
    return out


def evaluate_tool_item(
    *,
    question: str,
    tool: str,
    args: Dict[str, Any],
    item_id: Optional[Any] = None,
    numeric_keys: Sequence[str] = (),
    date_keys: Sequence[str] = (),
    literal_keys: Sequence[str] = (),
    model_id: str = "agent-under-test",
    emit_receipt: bool = True,
    seq: int = 0,
    prev_hash: str = GENESIS,
) -> Dict[str, Any]:
    """Validate tool choice and argument provenance against the prompt before execution."""
    use_generic = bool(numeric_keys or date_keys or literal_keys) or tool not in BUILTIN_TOOLS
    if use_generic and isinstance(args, dict) and tool not in BUILTIN_TOOLS:
        verdict = verify_generic_spans(
            question,
            tool,
            args,
            numeric_keys=numeric_keys,
            date_keys=date_keys,
            literal_keys=literal_keys,
        )
    else:
        verdict = verify_tool_call(question, tool, args)

    args_text = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    out: Dict[str, Any] = {
        "kind": "tool",
        "id": item_id,
        "question": question,
        "tool": verdict.tool,
        "args": args,
        "status": verdict.status,
        "ok": verdict.ok,
        "reroute": verdict.reroute,
        "reason": verdict.reason,
        "ungrounded": verdict.ungrounded,
    }
    if emit_receipt:
        receipt = build_record(
            seq=seq,
            question=question,
            evidence=question,
            answer=f"{tool}:{args_text}",
            model_id=model_id or "agent-under-test",
            prev_hash=prev_hash,
        )
        out["receipt"] = receipt
    return out


def evaluate_batch(
    items: Sequence[Dict[str, Any]],
    *,
    mode: str = "auto",
    default_model_id: str = "rag-under-test",
    emit_receipts: bool = True,
    start_seq: int = 0,
    initial_prev: str = GENESIS,
    grounder: Optional[KnowledgeGrounder] = None,
    two_hop: bool = False,
    max_docs: int = 3,
) -> Dict[str, Any]:
    """Verify a heterogeneous or homogeneous batch of RAG, grounded, and tool-call items."""
    results: List[Dict[str, Any]] = []
    receipts: List[Dict[str, Any]] = []
    seq = start_seq
    prev_hash = initial_prev

    rag_count = 0
    grounded_count = 0
    tool_count = 0
    certified_count = 0
    refused_count = 0
    caught_containment_count = 0
    gold_evaluated = 0
    containment_errors = 0
    gate_errors = 0

    for idx, raw in enumerate(items):
        if not isinstance(raw, dict):
            raise ValueError(f"items[{idx}] must be a JSON object")
        item_id = raw.get("id", idx)
        question = str(raw.get("question", "") or "")
        model_id = str(raw.get("modelId") or raw.get("model_id") or default_model_id)

        is_tool = mode == "tool_verify" or (mode == "auto" and "tool" in raw)
        if is_tool:
            tool_count += 1
            res = evaluate_tool_item(
                question=question,
                tool=str(raw.get("tool", "") or ""),
                args=raw.get("args"),
                item_id=item_id,
                numeric_keys=raw.get("numericKeys") or raw.get("numeric_keys") or (),
                date_keys=raw.get("dateKeys") or raw.get("date_keys") or (),
                literal_keys=raw.get("literalKeys") or raw.get("literal_keys") or (),
                model_id=model_id,
                emit_receipt=emit_receipts,
                seq=seq,
                prev_hash=prev_hash,
            )
        else:
            raw_ev = str(raw.get("evidence", "") or "").strip()
            should_ground = grounder is not None and (mode == "ground_verify" or not raw_ev)
            has_gold = "gold" in raw
            if should_ground:
                grounded_count += 1
                res = ground_and_verify_item(
                    question=question,
                    grounder=grounder,
                    answer=raw.get("answer"),
                    two_hop=bool(raw.get("twoHop", raw.get("two_hop", two_hop))),
                    max_docs=int(raw.get("maxDocs", raw.get("max_docs", max_docs)) or max_docs),
                    item_id=item_id,
                    gold=raw.get("gold"),
                    has_gold=has_gold,
                    model_id=model_id,
                    emit_receipt=emit_receipts,
                    seq=seq,
                    prev_hash=prev_hash,
                )
            else:
                rag_count += 1
                res = evaluate_rag_item(
                    question=question,
                    evidence=str(raw.get("evidence", "") or ""),
                    answer=str(raw.get("answer", "") or ""),
                    item_id=item_id,
                    gold=raw.get("gold"),
                    has_gold=has_gold,
                    model_id=model_id,
                    emit_receipt=emit_receipts,
                    seq=seq,
                    prev_hash=prev_hash,
                )
            if res.get("caught_containment_false_positive"):
                caught_containment_count += 1
            if has_gold and "containment_error" in res:
                gold_evaluated += 1
                if res.get("containment_error"):
                    containment_errors += 1
                if res.get("gate_error"):
                    gate_errors += 1

        if res["ok"]:
            certified_count += 1
        else:
            refused_count += 1

        if emit_receipts and "receipt" in res:
            receipt = res["receipt"]
            receipts.append(receipt)
            prev_hash = receipt["hash"]
            seq += 1

        results.append(res)

    chain_status = (
        verify_records(receipts, start_seq=start_seq, initial_prev=initial_prev)
        if emit_receipts and receipts
        else None
    )
    summary: Dict[str, Any] = {
        "total_items": len(results),
        "rag_items": rag_count,
        "grounded_items": grounded_count,
        "tool_items": tool_count,
        "certified_count": certified_count,
        "refused_count": refused_count,
        "certification_rate_pct": round(100.0 * certified_count / len(results), 1) if results else 0.0,
        "caught_containment_false_positives": caught_containment_count,
        "receipt_chain_ok": chain_status["ok"] if chain_status is not None else None,
        "receipt_head_hash": chain_status["head_hash"] if chain_status is not None else None,
    }
    if gold_evaluated:
        summary["gold_evaluated_items"] = gold_evaluated
        summary["naive_containment_errors"] = containment_errors
        summary["gate_errors"] = gate_errors

    return {
        "summary": summary,
        "results": results,
        "receipts": receipts,
        "chain_verification": chain_status,
    }


def audit_receipt_input(payload: Any) -> Dict[str, Any]:
    """Verify either a JSON array of receipt dicts or raw newline-delimited JSONL receipt text."""
    if isinstance(payload, str):
        return verify_jsonl_text(payload)
    if isinstance(payload, list):
        return verify_records(payload)
    return {
        "ok": False,
        "records": None,
        "verified_count": 0,
        "first_failing_seq": 0,
        "reason": "verifyReceiptChain must be a list of receipt objects or JSONL string",
        "head_hash": None,
    }
