"""The entry point the rest of the project calls: pipeline.extract_skills(text, extractor="llm").

Returns the same row fields as the lexicon extractor (sent_id, sentence, span,
skill, vocab, extractor, confidence) plus the extra columns described in
extractors.py. Rules are learned once from the gold labels in
DATA/gold/labels/A when any exist; without labels the result is llm_prov only.
LLM answers are cached, so a document already seen costs nothing.

If the LLM can't be reached (or a sentence never gets a usable answer),
extract_rows raises ExtractorUnavailable instead of returning a quietly
incomplete list, so the app can say so and fall back to the word matcher.
"""
from functools import cache

from . import llm
from .extractors import extract_final, lexicon
from .gold import gold_docs, labeled
from .rules import RuleExtractor
from .sentences import split


class ExtractorUnavailable(RuntimeError):
    """Some of the text got no answer from the LLM."""


@cache
def learned_rules():
    labels = labeled("A")
    if not labels:
        return None
    data = [(split(d["text"]), labels[d["doc_id"]]) for d in gold_docs() if d["doc_id"] in labels]
    return RuleExtractor(lexicon()).fit(data)


def extract_rows(text, doc_type="resume"):
    failures_before = len(llm.FAILURES)
    # No learned rules: E1 shows they lower F1 (0.63 -> 0.57), so skills_llm.csv and
    # the page use the provenance-checked LLM output plus the cleanup only.
    rows = extract_final(None, doc_type, text, rules=None)
    if len(llm.FAILURES) > failures_before:
        raise ExtractorUnavailable(llm.FAILURES[-1][2])
    for r in rows:
        r.pop("doc_id")
        r.pop("doc_type")
    return rows
