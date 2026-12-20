#!/usr/bin/env python3
"""Reference-free content filter for the "<step>_info" lever of the composer: the info text may restate the question's own
entities, give structure, sub-goals, output format and constraints, but may not introduce names, multi-digit numbers or
quoted spans that are absent from the question. Segments carrying novel content are stripped."""
import re
Q_RE = re.compile(r"(?:\[Question\]|Question)\s*:\s*(.*?)(?:\n\s*\n\s*(?:Answer|Exact Answer|Context)\s*:|\Z)", re.S | re.I)
WHITELIST = set("""output only the a an and or of to in on for with from by as at is are was were be been it its this that these those each one two three four five
first second third then next finally step hop hops bridge comparison type yes no answer question context list compare return format exactly exact span contiguous
copy write state give do not don't never use words word sentence sentences label number year name names entity entities both which who what when where why how
if else same different single short final check verify sub-goal sub-goals subgoal subgoals goal goals constraint constraints retrieve retrieved find identify
locate confirm select choose decide determine compute count sum difference earlier later older younger larger smaller longer shorter before after between
true false none null n/a e.g. i.e. etc json field fields key keys value values string integer float boolean line lines item items option options letter letters
abcd option-letter paragraph paragraphs document documents docid docids search query queries tool tools reasoning""".split())
TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]+|\d[\d,./-]*")


def question_of(task):
    """the question part of a task text (last 'Question:' segment); the whole text when no marker exists (then nothing is novel by construction)"""
    ms = list(Q_RE.finditer(task or ""))
    return ms[-1].group(1).strip() if ms else (task or "")


def _toks(text):
    return [t for t in TOKEN.findall(text or "")]


def _content(seg):
    """content tokens of an info segment: capitalised words, multi-digit numbers, words inside quotes"""
    out = set()
    for t in _toks(seg):
        if re.match(r"\d", t) and len(re.sub(r"\D", "", t)) >= 2: out.add(t.lower().strip(",./-"))
        elif t[:1].isupper() and len(t) >= 2 and t.lower() not in WHITELIST: out.add(t.lower().strip("'-"))
    for q in re.findall(r"['\"“‘]([^'\"”’]{2,80})['\"”’]", seg or ""):
        for t in _toks(q): out.add(t.lower().strip(",./'-"))
    return {t for t in out if t and t not in WHITELIST}


def sanitize(info, question):
    """-> (kept_text, stripped_segments:list[str], novel_tokens:list[str])"""
    allowed = {t.lower().strip(",./'-") for t in _toks(question)} | WHITELIST
    segs = [s for s in re.split(r"(?<=[.;!?])\s+|\n+", info or "") if s.strip()]
    kept, stripped, novel = [], [], set()
    for s in segs:
        nov = _content(s) - allowed
        if nov: stripped.append(s); novel |= nov
        else: kept.append(s)
    return "\n".join(kept).strip(), stripped, sorted(novel)
