"""Your words, spelled your way (voicetrain/words.py): a heard word that is
nearly one of the speaker's terms becomes that term, and nothing else moves."""
import pytest

import faithful
from voicetrain import words

TERMS = ["Voxwire", "Supabase", "Tailscale", "Parakeet", "Reda", "LoRA"]


@pytest.mark.parametrize("heard, typed", [
    ("Open box wire and check the latest changes.", "Open Voxwire and check the latest changes."),
    ("I talked about tail scale again.", "I talked about Tailscale again."),
    ("Open Vox Wire now", "Open Voxwire now"),
    ("is voxwire running", "is Voxwire running"),                    # one word, case only
    ("Restart VoxWire, then wait.", "Restart Voxwire, then wait."),   # punctuation stays
    ("Check tailscale's status.", "Check Tailscale's status."),       # so does a possessive
    ('He said "vox wire" twice.', 'He said "Voxwire" twice.'),
    ("pull from supa-base again", "pull from Supabase again"),         # a hyphen is not a letter
])
def test_a_near_miss_becomes_the_term(heard, typed):
    assert words.snap(heard, TERMS) == typed


@pytest.mark.parametrize("text", [
    "Please read the logs and load the page.",          # "read" is nearly "Reda": too short to trust
    "The database is super, based on what I saw.",      # punctuation between: not one word
    "Two parakeets sat on the wire.",                   # a plural is not a mis-hearing
    "Open Voxwire and check Tailscale.",                # already right
    "is Voxwire running, or the voxwires?",             # the word next to a term is never swallowed
    "Send it to super base and para kit.",              # a merge must be nearly exact: left for training
    "Restart boxwire and the parakit model.",           # one word is only re-cased, never re-spelled
    "The fox fired a box of wires.",
    "",
])
def test_ordinary_words_and_correct_terms_are_left_alone(text):
    assert words.snap(text, TERMS) == text


def test_a_term_that_looks_like_an_ordinary_word_does_not_eat_that_word():
    """Measured on real transcripts: with "Exchange" and "Linear" as terms, a
    looser rule turned "changed" into "Exchange" and "line" into "Linear"."""
    terms = ["Exchange", "Linear", "Postgres"]
    for text in ("List every file that changed since last Tuesday.",
                 "Change the subject line to something shorter.",
                 "The tick box settled over the post and the ship slowed down."):
        assert words.snap(text, terms) == text


def test_no_terms_or_only_short_ones_changes_nothing():
    assert words.snap("open box wire", []) == "open box wire"
    assert words.snap("please read lora docs", ["Reda", "LoRA"]) == "please read lora docs"


def test_every_change_is_one_the_fixup_guard_would_accept():
    """The same rule as faithful.py: close spellings and two-into-one merges only."""
    for heard in ("Open box wire and check tail scale.", "send it to supabase now",
                  "look up para keet and vox wire", "is voxwire up"):
        assert faithful.is_faithful(heard, words.snap(heard, TERMS))


def test_word_count_never_grows_and_other_words_keep_their_order():
    heard = "first open box wire then check tail scale and stop"
    typed = words.snap(heard, TERMS).split()
    assert typed == ["first", "open", "Voxwire", "then", "check", "Tailscale", "and", "stop"]
