"""Question decomposition — the four typed slots every ask parses into.

The retrieval discipline's first step (see ``plan_tools`` and the
extractive composer, lava.agent): a question is not a string to throw
at BM25. It is four slots, and missing one is where answers drift:

    ENTITY        the subject — which documents it lives in
    PREDICATE     what is asked ABOUT the entity — definition / hard
                  number / comparison / existence / procedure. Classify
                  this FIRST: it picks the retrieval strategy.
    CONSTRAINTS   the scope — which document, which section, what time,
                  verbatim precision. They FILTER, they don't retrieve.
    CONTRACT      the answer's shape — a number, a list, steps, code, a
                  citation, a document. The composer grades candidates
                  against it; a DOCUMENT contract is bigger than a turn's
                  text — the answer ships as a file (see
                  ``Agent._deliverable_step``).

And then three moves on top of the slots:

  * Step 2 — the predicate drives the retrieval strategy
    (``retrieval_queries``): a comparison runs PARALLEL queries for both
    sides (the trap is answering one side); a procedure reads a fuller
    passage to preserve the sequence; everything else runs one targeted
    query and reads the strongest hit.
  * Step 3 — anchor to the corpus's own vocabulary
    (``anchor_terms``): a question word that appears in a document's
    title or heading is the corpus's sense of it — the strongest
    disambiguation signal a $0 assistant has. Terms are rewritten to the
    corpus's own forms (``losses`` → ``loss`` when the heading says so);
    words absent from every title/heading are kept but trusted less
    (chunk text may still hold them).
  * Step 4 — the validation loop lives in the turn itself (``Agent.
    _requery_plan``): after retrieval, an UNSUPPORTED answer gets ONE
    re-query round with DIFFERENT terms (``requeries``) — never the same
    query again; still nothing and the composer names the gap explicitly
    with the queries it ran.

Honest limits: this is regexes and term sets, not semantics — no NER,
no embeddings, no LLM. The slots are best-effort surfaces over the
question's own words. Where the classification misses, retrieval
degrades to the general workhorse (one query, read the best hit) — the
same plan an unclassified question always got.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from lava.utils import STOPWORDS, content_terms

# --------------------------------------------------------------------------- #
# the predicates (Step 2's table)                                              #
# --------------------------------------------------------------------------- #

DEFINITION = "definition"     # one targeted query, read the passage, quote it
HARD_NUMBER = "hard-number"   # find the span, copy it VERBATIM, never recompute
COMPARISON = "comparison"     # parallel queries for A and B, then align
EXISTENCE = "existence"       # search, and handle the negative explicitly
PROCEDURE = "procedure"       # ordered passage extraction, preserve sequence
OPEN = "open"                 # everything else: the general workhorse

# classification order IS the semantics: comparison before definition
# ("what is the difference between X and Y" is a comparison), number
# before procedure ("how many steps" is a count), existence before
# procedure ("is there a guide" is a yes/no about a thing), procedure
# before definition ("what is the process for X" wants the sequence).
_VS_RE = re.compile(r"\b(.{2,60}?)\s+(?:vs\.?|versus)\s+(.{2,60})", re.I)
_DIFFERENCE_RE = re.compile(r"difference(?:s)? between (.+?) and (.+)",
                            re.I)
_COMPARED_RE = re.compile(r"(.{2,60}?)\s+compared (?:to|with)\s+(.{2,60})",
                          re.I)
_NUMBER_RE = re.compile(
    r"\bhow (?:many|much)\b|\bnumber of\b|\bcount of\b|"
    r"\b(?:total|grand total)\b", re.I)
_EXISTENCE_RE = re.compile(
    r"\b(?:is|are) there\b|\bdo(?:es)? (?:the |this )?(?:corpus|doc(?:ument)?s?|"
    r"sources?|files?)\b|\bdo we have\b|\bdoes .{2,40} exist\b", re.I)
# 'guide' is deliberately NOT here: a guide is usually a DOCUMENT the user
# asks about ("summarize the guide"), not a request for a procedure
_PROCEDURE_RE = re.compile(
    r"\bhow (?:do|does|can|should) (?:i|we|you)\b|\bhow to\b|"
    r"\b(?:walk me|take me) through\b|\bstep[- ]by[- ]step\b|\bsteps?\b|"
    r"\binstructions?\b|\bhow[- ]to\b|\bworkflow\b|\bprocess for\b",
    re.I)
_DEFINITION_RE = re.compile(
    r"\bwhat (?:is|are|was|were)\b|\bwho (?:is|was)\b|\bdefine\b|"
    r"\bmeaning of\b|\btell me about\b|\bexplain\b|\bwhat does\b", re.I)

# the contract: explicit shape words first, then what the predicate
# already implies (a count wants a number; a procedure wants steps)
_LIST_RE = re.compile(r"\blist\b|\ball of the\b|\bwhat are all\b|"
                      r"\bwhich ones\b|\bevery\b|\bname all\b", re.I)
_CODE_RE = re.compile(r"\bcode\b|\bsnippet\b|\bscript\b|\bcommand\b|"
                      r"\bfunction\b|\bapi\b|\bregex\b", re.I)
_CITATION_RE = re.compile(r"\bcite\b|\bsource\b|\breference\b|\bquote\b|"
                          r"\bwhere does it say\b", re.I)
# a DOCUMENT contract — the ask whose answer's shape is a FILE (a
# report, a summary, an analysis; or an ask that names the file itself:
# "as a spreadsheet"). Checked LAST of the explicit shapes so the
# sharper contracts win their overlaps ("list the report's findings"
# wants a list; "cite the sources for the report" wants citations) —
# and before the predicate-derived fallback, so "summarize X" never
# degrades to "other". Detection here is the ONE vocabulary both
# planners share: the rules path gates its deliverable step on it, and
# the agentic path's prompt asks the same question of the same words.
_DOCUMENT_RE = re.compile(
    r"\b(summari[sz]e|summary|tl;?dr|analy[sz]e|analysis|report|"
    r"breakdown|write[- ]up|overview|digest|briefing)\b|"
    r"\bas (?:a |an )?(?:file|document|markdown|spreadsheet|excel|"
    r"workbook|xlsx|csv|doc|docs|word file)\b|"
    r"\bin (?:a |an )?(?:file|document|markdown|spreadsheet|excel|"
    r"workbook|xlsx|csv)\b|"
    r"\bto (?:a |an )?(?:file|markdown|spreadsheet|xlsx|csv)\b", re.I)

# the constraints: scope words the retrieval can filter on (the doc) or
# keep in the query (section, time), never lose to the stopwords. The
# doc is a SINGLE TOKEN ("policy.pdf") — a filename with spaces in it is
# beyond a regex's honesty (it would swallow the question around it)
_DOC_RE = re.compile(
    r"\b([\w-]+\.(?:pdf|docx?|xlsx?|pptx?|epub|csv|tsv|md|txt|html?))\b",
    re.I)
_SECTION_RE = re.compile(
    r"\b(?:section|chapter|part|appendix|page)\s+(\d+[a-z0-9.]*)\b|"
    r"\bin the (summary|introduction|conclusion|overview)\b", re.I)
_TIME_RE = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:q[1-4]|h[12])\b|"
    r"\b(?:last|this|previous|current|next) "
    r"(?:year|month|quarter|week)\b|\bplan year\b", re.I)
_VERBATIM_RE = re.compile(r"\b(?:exact(?:ly)?|verbatim|precise(?:ly)?|"
                         r"word for word)\b", re.I)


@dataclass
class Question:
    """One ask, decomposed. ``queries`` is what Step 2 actually runs —
    anchored (Step 3) and ready; everything else explains them."""
    text: str
    predicate: str = OPEN
    terms: list[str] = field(default_factory=list)    # content words, in order
    constraints: dict = field(default_factory=dict)   # doc/section/time/verbatim
    contract: str = "other"     # number / list / steps / code / citation /
                                # document / other
    sides: list[tuple[str, list[str]]] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)

    @property
    def entity(self) -> str:
        """The subject phrase: side A for a comparison, else the leading
        content words — the 'which docs' slot, informational (retrieval
        uses the anchored terms; the doc constraint does the filtering)."""
        if self.sides:
            return self.sides[0][0]
        return " ".join(self.terms[:5])


def _ordered_terms(text: str) -> list[str]:
    """Content words in question order, duplicates dropped (a repeated
    word is emphasis, not a second term)."""
    seen: set[str] = set()
    out: list[str] = []
    for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if word in STOPWORDS or len(word) <= 2 or word in seen:
            continue
        seen.add(word)
        out.append(word)
    return out


def _classify(text: str) -> tuple[str, list[tuple[str, list[str]]]]:
    """The predicate + comparison sides, if any. The sides are
    (phrase, terms); a side with no content words is not a side — that
    comparison degrades to OPEN (half a comparison retrieves half an
    answer)."""
    for pattern in (_VS_RE, _DIFFERENCE_RE, _COMPARED_RE):
        m = pattern.search(text)
        if m:
            sides: list[tuple[str, list[str]]] = []
            for group in (m.group(1), m.group(2)):
                phrase = (group or "").strip(" .,;:?!'\"")
                terms = _ordered_terms(phrase)
                if terms:
                    sides.append((phrase, terms))
            if len(sides) == 2:
                return COMPARISON, sides
            break                      # matched, but not two real sides
    if _NUMBER_RE.search(text):
        return HARD_NUMBER, []
    if _EXISTENCE_RE.search(text):
        return EXISTENCE, []
    if _PROCEDURE_RE.search(text):
        return PROCEDURE, []
    if _DEFINITION_RE.search(text):
        return DEFINITION, []
    return OPEN, []


def decompose(question: str) -> Question:
    """Parse one ask into the four slots. Cheap (regexes), pure, and
    wrong only in the safe direction: an unclassified question gets the
    general workhorse it always got."""
    text = (question or "").strip()
    terms = _ordered_terms(text)
    predicate, sides = _classify(text)

    contract = "other"
    for name, pattern in (("list", _LIST_RE), ("code", _CODE_RE),
                          ("citation", _CITATION_RE),
                          ("document", _DOCUMENT_RE)):
        if pattern.search(text):
            contract = name
            break
    if contract == "other":
        if predicate == HARD_NUMBER:
            contract = "number"
        elif predicate == PROCEDURE:
            contract = "steps"

    constraints: dict = {}
    m = _DOC_RE.search(text)
    if m:
        constraints["doc"] = m.group(1)
    m = _SECTION_RE.search(text)
    if m:
        constraints["section"] = (m.group(1) or m.group(0)).strip()
    m = _TIME_RE.search(text)
    if m:
        constraints["time"] = m.group(0).strip()
    if _VERBATIM_RE.search(text):
        constraints["verbatim"] = True

    q = Question(text=text, predicate=predicate, terms=terms,
                 constraints=constraints, contract=contract, sides=sides)
    q.queries = retrieval_queries(q)
    return q


# --------------------------------------------------------------------------- #
# Step 2 — predicate → retrieval queries                                       #
# --------------------------------------------------------------------------- #

def retrieval_queries(q: Question) -> list[str]:
    """The queries Step 2 runs, in order. A comparison runs one query
    PER SIDE — parallel retrieval, aligned at composition (the trap is
    answering only one side). Everything else is one targeted query:
    the terms are the question minus its filler, time tokens included
    (a year is a strong BM25 term), capped to keep the query a query."""
    if q.predicate == COMPARISON and len(q.sides) == 2:
        return [" ".join(terms)[:200] for _phrase, terms in q.sides]
    return [" ".join(q.terms[:8])[:200]]


# --------------------------------------------------------------------------- #
# Step 3 — anchor to the corpus's own vocabulary                               #
# --------------------------------------------------------------------------- #

def _variants(term: str) -> list[str]:
    """The term's close forms: plural/singular flips only — enough to
    meet the corpus's own wording halfway, never enough to change
    meaning ('loss' and 'losses' are the same thing; 'policy' and
    'police' are not, and no rule here maps between them)."""
    out = [term]
    if term.endswith("ies") and len(term) > 4:
        out.append(term[:-3] + "y")
        out.append(term[:-1])
    if term.endswith("es") and len(term) > 3:
        out.append(term[:-2])
        out.append(term[:-1])
    elif term.endswith("s") and len(term) > 3:
        out.append(term[:-1])
    if term.endswith("y") and len(term) > 3:
        out.append(term[:-1] + "ies")
    else:
        out.append(term + "s")
    out.append(term + "es")
    return [v for v in out if v != term]


def _anchor(term: str, vocabulary: set[str]) -> str:
    """The corpus's own form of a term, if it has one: the term itself
    when a title/heading uses it, its close form when that is what the
    corpus says, the question's word untouched otherwise."""
    if term in vocabulary:
        return term
    for variant in _variants(term):
        if variant in vocabulary:
            return variant
    return term


def anchor_terms(q: Question, vocabulary: set[str]) -> Question:
    """Rewrite the question's terms to the corpus's own forms.

    The vocabulary is the indexed titles and headings
    (``corpus_vocabulary``): a word there is a word the corpus
    actually uses, in its own sense — trust it over the question's
    inflection. A term nowhere in any title/heading is kept as-is:
    absence from the headings is not absence from the text (the chunk
    bodies may still hold it). Empty vocabulary (nothing indexed yet,
    index unreadable) anchors nothing — the terms run untouched.
    """
    if not vocabulary or not q.terms:
        return q
    terms = [_anchor(t, vocabulary) for t in q.terms]
    seen: set[str] = set()
    terms = [t for t in terms if not (t in seen or seen.add(t))]
    if terms == q.terms and all(
            _anchor(t, vocabulary) == t for _p, ts in q.sides for t in ts):
        return q                     # nothing to anchor: the question as-is
    sides = [(phrase, [_anchor(t, vocabulary) for t in ts])
             for phrase, ts in q.sides] if q.sides else []
    new = replace(q, terms=terms or q.terms, sides=sides)
    new.queries = retrieval_queries(new)
    return new


# --------------------------------------------------------------------------- #
# Step 4 — the re-query variants ("different terms, not the same query")       #
# --------------------------------------------------------------------------- #

def _morph(terms: list[str]) -> list[str]:
    """Flip every term's inflection: 'claims denied' → 'claim denied'.
    The corpus's headings may use either form; the question's choice is
    not evidence of the corpus's. Digits flip never — '2023' has no
    plural, and pretending it does only buries the query in noise."""
    out: list[str] = []
    for term in terms:
        variants = _variants(term) if not term.isdigit() else []
        out.append(variants[0] if variants else term)
    return out or list(terms)


def requeries(q: Question, already_ran: list[str]) -> list[str]:
    """Alternative queries for the second round, guaranteed different
    from every query that already ran (token-set comparison — word
    order is not a difference a retriever can see) and from each other,
    strongest first, at most two:

      1. the time tokens dropped — a doc that says 'last plan year'
         will not match '2023', and the year is the question's guess,
         not the corpus's;
      2. every inflection flipped — the heading says 'loss', the
         question said 'losses'.

    Still the same query after both? There is no honest second try —
    the turn names the gap instead of re-running noise."""
    ran = [frozenset(content_terms(a)) for a in already_ran if a]
    candidates: list[list[str]] = []

    time = q.constraints.get("time", "")
    time_terms = content_terms(time) if time else set()
    without_time = [t for t in q.terms if t not in time_terms]
    if without_time and without_time != q.terms:
        candidates.append(without_time)

    flipped = _morph(q.terms)
    if flipped != q.terms:
        candidates.append(flipped)

    out: list[str] = []
    seen: list[frozenset] = list(ran)
    for terms in candidates:
        query = " ".join(terms)[:200]
        tokens = frozenset(content_terms(query))
        if not tokens or tokens in seen:
            continue
        seen.append(tokens)
        out.append(query)
    return out[:2]
