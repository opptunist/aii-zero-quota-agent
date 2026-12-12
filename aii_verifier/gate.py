"""The gate itself: three structural checks, one verdict."""

import re
from dataclasses import dataclass, field
from typing import List, Optional

STOP = set("""the a an and or but if then than that this these those is are was were be been being of to in on
for with by as at from into about over under how what why when where which who whom whose does do did can
could should would may might will just also not more most less least such very same other another any some
each both few many much own only too so it its they them their there here we you i he she his her""".split())

UNIT = set("bit bits byte bytes ms s sec secs kg g mb gb tb kb ghz mhz hz k m b x percent pct".split())

WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-_.]*")
NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")
YEAR = re.compile(r"(?<![\d.])(1[5-9]\d{2}|2[01]\d{2})(?![\d])")
CENTURY = re.compile(
    r"\b(\d{1,2}(?:st|nd|rd|th)(?:\s+(?:and|or|to|-)\s+\d{1,2}(?:st|nd|rd|th))?\s+centur(?:y|ies))\b",
    re.IGNORECASE,
)
PCT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%")
PROPER = re.compile(r"\b([A-Z][a-zA-Z0-9]*(?:[-'][A-Za-z0-9]+)*(?:\s+[A-Z][a-zA-Z0-9]*(?:[-'][A-Za-z0-9]+)*)*)\b")

MIN_SUPPORT = 0.5
CERTIFIED = "CERTIFIED"
ECHO = "ECHO"
AMBIGUOUS = "AMBIGUOUS"
ABSENT = "ABSENT"


@dataclass
class Verdict:
    """One decision, with the evidence needed to audit it."""
    status: str
    reason: str
    answer_type: str
    candidates: List[str] = field(default_factory=list)
    support: float = 0.0
    better: Optional[str] = None

    @property
    def ok(self):
        """True only when the answer may be shown to a user as verified."""
        return self.status == CERTIFIED

    def __bool__(self):
        return self.ok

    def to_dict(self):
        return {"status": self.status, "ok": self.ok, "reason": self.reason,
                "answer_type": self.answer_type, "candidates": self.candidates,
                "support": self.support, "better": self.better}


def canon(text):
    """Lowercase, strip non-decimal punctuation, collapse whitespace."""
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", (text or "").lower())
    s = re.sub(r"[^a-z0-9.\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(text):
    return [w for w in canon(text).split() if len(w) > 1 and w not in STOP]


def norm_number(value):
    """Normalise a numeric string so 40, 40.0 and 40% compare equal."""
    try:
        f = float(str(value).replace(",", "").replace("%", ""))
        return str(int(f)) if f == int(f) else "%g" % f
    except (TypeError, ValueError):
        return canon(str(value))


def required_type(question):
    """Infer what kind of answer the question asks for. Coarse by design."""
    s = (question or "").lower()
    if re.search(r"\b(year|date|when|century)\b", s):
        return "year"
    if "%" in s or re.search(r"\b(percent|percentage)\b", s):
        return "percent"
    if (re.search(r"\b(how many|how much|number of|count|how large|how long|how wide|how tall)\b", s)
            or re.search(r"\b(which|what) (number|value|digit|amount)\b", s)
            or re.search(r"\b(number|value) is associated\b", s)):
        return "number"
    if re.search(r"\b(who|whom)\b", s):
        return "proper"
    return "any"


def candidates(evidence, answer_type):
    """Every span in the evidence that could answer a question of this type."""
    out = []
    if answer_type in ("year", "number", "percent", "any"):
        pat = YEAR if answer_type == "year" else (PCT if answer_type == "percent" else NUM)
        for m in pat.finditer(evidence):
            raw = m.group(1) if m.groups() else m.group(0)
            out.append({"text": m.group(0).strip(), "key": norm_number(raw),
                        "start": m.start(), "end": m.end()})
        if answer_type == "year" and not out:
            for m in CENTURY.finditer(evidence):
                span = m.group(1).strip()
                out.append({"text": span, "key": canon(span), "start": m.start(), "end": m.end()})
    if answer_type in ("proper", "any"):
        for m in PROPER.finditer(evidence):
            span = m.group(1).strip()
            if len(span) < 3 or canon(span) in STOP:
                continue
            out.append({"text": span, "key": canon(span), "start": m.start(), "end": m.end()})
    seen, uniq = set(), []
    for c in out:
        if c["key"] and c["key"] not in seen:
            seen.add(c["key"])
            uniq.append(c)
    return uniq


def support(question, evidence, cand, window=6):
    """How strongly the question's own wording binds to this candidate.

    Distance-weighted local binding plus head-noun attachment. A bag of nearby words cannot tell
    "middle 40%" from "middle" merely sitting near a "30%"; the token a number attaches to can.
    """
    qw = set(tokens(question))
    if not qw:
        return 0.0
    left = [w.lower() for w in WORD.findall(evidence[:cand["start"]])]
    right = [w.lower() for w in WORD.findall(evidence[cand["end"]:])]

    score = 0.0
    for i, t in enumerate(reversed(left[-window:]), start=1):
        if t in qw:
            score += 1.0 / i
    for i, t in enumerate(right[:window], start=1):
        if t in qw:
            score += 1.0 / i

    # Extended same-sentence clause fallback (indices 7..12) when a subject/verb sits slightly farther left/right.
    left_seg = re.split(r"[.!?\n]+", evidence[:cand["start"]])[-1]
    right_seg = re.split(r"[.!?\n]+", evidence[cand["end"]:])[0]
    sent_left = [w.lower() for w in WORD.findall(left_seg)]
    sent_right = [w.lower() for w in WORD.findall(right_seg)]
    for i, t in enumerate(reversed(sent_left[-12:]), start=1):
        if i > window and t in qw:
            score += 1.5 / i
    for i, t in enumerate(sent_right[:12], start=1):
        if i > window and t in qw:
            score += 1.5 / i
    sent_words = set(sent_left) | set(sent_right)
    if len(sent_words & qw) >= 2:
        score += 0.35

    head = None
    for t in right[:3]:
        if t in UNIT:
            continue
        head = t
        break
    if head and head in qw:
        score += 2.0
    return score


def is_bounded(answer, evidence):
    """True when the answer appears in the evidence as whole tokens."""
    a, n = canon(answer), canon(evidence)
    if not a or a not in n:
        return False
    return (" " + a + " ") in (" " + n + " ")


def shorter_span_inside(answer, evidence):
    """If a leading part of the answer stands alone in the evidence, the answer is an echo of it."""
    parts = canon(answer).split()
    padded = " " + canon(evidence) + " "
    for k in range(1, len(parts)):
        prefix = " ".join(parts[:k])
        if len(prefix) >= 3 and (" " + prefix + " ") in padded:
            return prefix
    return None


def judge(question, evidence, answer):
    """Decide whether `evidence` is sufficient to answer `question` with `answer`.

    Returns a Verdict. Only Verdict.ok == True may be shown as verified.

        >>> judge("What percentage is the middle band?",
        ...       "Low 30%, medium is the middle 40%, high 30%.", "40").status
        'CERTIFIED'
        >>> judge("What percentage is the middle band?",
        ...       "Low 30%, medium is the middle 40%, high 30%.", "30").status
        'AMBIGUOUS'
    """
    answer_type = required_type(question)
    cands = candidates(evidence, answer_type)
    names = [c["text"] for c in cands]
    a_key = norm_number(answer) if answer_type in ("year", "number", "percent") else canon(answer)

    if not (answer or "").strip():
        return Verdict(ABSENT, "empty answer", answer_type, names)

    if answer_type in ("year", "number", "percent") and not cands:
        return Verdict(ABSENT, "the evidence contains no %s" % answer_type, answer_type, names)

    if not is_bounded(answer, evidence) and not any(c["key"] == a_key for c in cands):
        return Verdict(ABSENT, "the answer does not appear in the evidence", answer_type, names)

    if not (answer_type == "year" and CENTURY.fullmatch((answer or "").strip())):
        echo = shorter_span_inside(answer, evidence)
        if echo:
            return Verdict(ECHO, "the answer extends the shorter span %r found in the evidence" % echo,
                           answer_type, names)

    chosen = next((c for c in cands if c["key"] == a_key), None)
    if chosen is None:
        return Verdict(ABSENT, "the answer is not a candidate of type %s" % answer_type,
                       answer_type, names)

    scored = sorted(((support(question, evidence, c), c) for c in cands), key=lambda t: -t[0])
    top_score, top = scored[0]
    tied = [c for s, c in scored if abs(s - top_score) < 1e-9]

    if top_score < MIN_SUPPORT:
        return Verdict(AMBIGUOUS,
                       "no candidate is bound by the question's wording (best support %.2f < %.2f)"
                       % (top_score, MIN_SUPPORT), answer_type, names)

    if len(tied) > 1 and all(t["key"] != a_key for t in tied):
        return Verdict(AMBIGUOUS, "%d candidates tie at support %.2f and the answer is not one of them"
                       % (len(tied), top_score), answer_type, names, better=tied[0]["text"])

    if top["key"] != a_key:
        return Verdict(AMBIGUOUS, "the evidence binds %r to the question more strongly than %r"
                       % (top["text"], chosen["text"]), answer_type, names, better=top["text"])

    return Verdict(CERTIFIED, "bounded, present and uniquely bound to the question", answer_type,
                   names, support=top_score)


def judge_many(pairs):
    """Judge an iterable of (question, evidence, answer) triples."""
    return [judge(q, e, a) for q, e, a in pairs]
