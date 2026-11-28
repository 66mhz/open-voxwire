"""Your words, spelled your way: re-spell a heard word that is nearly one of the
speaker's own terms (voice-data/<profile>/words.txt).

A speech model has never seen "Voxwire" or "Supabase", so it writes the nearest
thing it knows: "box wire", "super base". This step puts the term back. It is
deterministic (no model), and it follows the same rule as the fixup's guard
(faithful.py): a word may only become a close spelling of what was heard, two
heard words may only merge into one, and nothing is ever added or dropped.

    snap("Open box wire and check tail scale.", ["Voxwire", "Tailscale"])
    -> "Open Voxwire and check Tailscale."

It is deliberately narrow, because there is no dictionary to say "that was a
real word". An earlier version also re-spelled a single heard word that shared
80% of a term's letters; run over 540 real transcripts with a 24-term list it
made 31 wrong changes ("change" became "Exchange", "line" became "Linear") and
no right ones, so the rule is now:
- a term shorter than MIN_LETTERS is never used (four letters are too close to
  ordinary words: "read" is nearly "Reda");
- one heard word is re-spelled only when it is the term letter for letter
  (its case, hyphen or apostrophe is all that changes);
- two heard words merge only at the guard's own bar for a merge
  (faithful.MIN_MERGE_SIMILARITY), and never when either word alone is the term
  or a form of it, so a merge cannot swallow the word next to a term
  ("is voxwire" stays two words).
A mis-hearing further off than that ("super base" for "Supabase") is left for
training to fix: record the word's sentences on the /train page.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from faithful import MIN_MERGE_SIMILARITY

MIN_LETTERS = 5      # terms shorter than this are left alone
EXACT = 1.0          # one heard word must be the term, letter for letter
_TOKEN = re.compile(r"^(\W*)(.*?)((?:'s|’s)?\W*)$", re.S)
_HIT, _FORM, _MISS = "hit", "form", "miss"


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def snap(text: str, terms: list[str]) -> str:
    """`text` with each word (or pair of adjacent words) that is nearly one of
    `terms` re-spelled as that term. Punctuation, a possessive 's and every
    other word stay as they are; a plural of a term is left alone."""
    keys = {_letters(t): t for t in terms if len(_letters(t)) >= MIN_LETTERS}
    if not keys:
        return text
    tokens = text.split()
    parts = [_TOKEN.match(tok).groups() for tok in tokens]       # (lead, word, trail)
    alone = [_nearest(_letters(word), keys, EXACT) for _, word, _ in parts]
    out, i = [], 0
    while i < len(tokens):
        kind, term = alone[i]
        if kind == _HIT:
            out.append(tokens[i] if parts[i][1] == term else parts[i][0] + term + parts[i][2])
            i += 1
            continue
        # Two heard words, one term: only when a space alone parts them and
        # neither is the term (or a form of it) by itself.
        if (kind == _MISS and i + 1 < len(tokens) and alone[i + 1][0] == _MISS
                and not parts[i][2] and not parts[i + 1][0]):
            joined = _letters(parts[i][1]) + _letters(parts[i + 1][1])
            pair_kind, pair_term = _nearest(joined, keys, MIN_MERGE_SIMILARITY)
            if pair_kind == _HIT:
                out.append(parts[i][0] + pair_term + parts[i + 1][2])
                i += 2
                continue
        out.append(tokens[i])
        i += 1
    return " ".join(out)


def _nearest(heard: str, keys: dict[str, str], bar: float) -> tuple[str, str | None]:
    """(_HIT, term) when `heard` is nearly a spelling of a term, (_FORM, None)
    when it is a plural or other suffixed form of one ("parakeets": not a
    mis-hearing, and not to be merged with its neighbour), else (_MISS, None)."""
    best, best_ratio = None, 0.0
    for key, term in keys.items():
        if heard != key and heard.startswith(key):
            return _FORM, None
        ratio = 1.0 if heard == key else SequenceMatcher(None, heard, key).ratio()
        if ratio > best_ratio:
            best, best_ratio = term, ratio
    return (_HIT, best) if best_ratio >= bar else (_MISS, None)
