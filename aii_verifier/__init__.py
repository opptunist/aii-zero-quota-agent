"""aii_verifier — decide whether evidence can answer a question, before a model is allowed to speak.

The problem this solves is narrow and real. Retrieval-augmented systems check whether an answer is
*grounded* in the evidence. They almost never check whether the evidence is *sufficient* to answer the
question, so a note containing several candidate answers will certify whichever one the model guessed.

This module asks three questions in order and refuses when any fails:

    MINIMAL   is the answer a bounded span of the evidence, rather than a fragment of an echoed sentence?
    PRESENT   is a candidate of the required type present at all?
    UNIQUE    among those candidates, is exactly one bound by the question's own wording?

The verdict is one of CERTIFIED, ECHO, AMBIGUOUS, ABSENT. Only CERTIFIED may be presented as verified.

Design commitments:
  * deterministic: no model, no training, no network, no dependencies beyond the standard library;
  * fail closed: an answer that cannot be shown to be bound by the question is refused, not guessed;
  * inspectable: every verdict carries the candidate list, so a human can audit the decision.

Known limits, stated up front rather than discovered later:
  * it is a typed-span reasoner. It is strongest on numbers, years, percentages and short names, and it
    degrades on questions whose answer type cannot be inferred from the question;
  * it needs the question to carry some signal. A question like "and what is the value?" binds nothing,
    and the gate will refuse rather than choose;
  * it cannot detect a factually wrong note. Sufficiency is not truth.
"""

from .gate import Verdict, judge, judge_many, required_type
from .knowledge_fts5 import KnowledgeGrounder, crag_relevance_score, extract_relevant_excerpt
from .persistent_memory import PersistentMemoryStore
from .tool_gate import (
    CERTIFIED as TOOL_CERTIFIED,
    INVALID_ARGS,
    UNGROUNDED,
    WRONG_TOOL,
    ToolVerdict,
    verify_generic_spans,
    verify_tool_call,
)

__all__ = [
    "Verdict",
    "judge",
    "judge_many",
    "required_type",
    "KnowledgeGrounder",
    "PersistentMemoryStore",
    "crag_relevance_score",
    "extract_relevant_excerpt",
    "ToolVerdict",
    "TOOL_CERTIFIED",
    "WRONG_TOOL",
    "UNGROUNDED",
    "INVALID_ARGS",
    "verify_tool_call",
    "verify_generic_spans",
]
__version__ = "0.2.0"
