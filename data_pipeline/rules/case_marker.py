from collections import defaultdict

from grammar.devanagari import strip_zero_width
from grammar.nouns import (
    CASE_MARKERS, ERGATIVE_TO_NOMINATIVE, GENITIVE_PRONOUN_STEMS, NOMINATIVE_TO_ERGATIVE,
    SUBJECT_PRONOUNS, strip_plural, swap_genitive,
)
from grammar.verbs import AUXILIARIES, COMPATIBLE_CELLS, PERFECT_PARTICIPLE, transitivity
from sentence import chance

PROBABILITY = 0.35
ASPECT_HELPERS = (
    {stem + ending for stem in ("आए", "थाले", "सके", "लागे", "पाए") for ending in ("को", "का", "की", "")}
    | {"आयो", "थाल्यो", "सक्यो", "लाग्यो", "पायो", "थालिन्", "सकिन्", "लागिन्"}
)


def _lexical_verb(sent, lex):
    k = len(sent.words) - 1
    nonfinite = lambda j: lex.is_nonfinite_verb(strip_zero_width(sent.core(sent.words[j])))
    if strip_zero_width(sent.core(sent.words[k])) in AUXILIARIES and k >= 1 and nonfinite(k - 1):
        k -= 1
    while strip_zero_width(sent.core(sent.words[k])) in ASPECT_HELPERS and k >= 1 and nonfinite(k - 1):
        k -= 1
    return sent.words[k]


def _is_perfective(sent, lex):
    final = sent.final_verb(lex)
    if final is None:
        return False
    if final.word in AUXILIARIES and len(sent.words) >= 2:
        if PERFECT_PARTICIPLE.search(strip_zero_width(sent.core(sent.words[-2]))):
            return True
    if final.family == "HON":
        return final.tense == "past"
    return final.family in ("PAST_C", "PAST_V") and final.stem != "थि"


def _detach_case_marker(core, lex):
    for marker in CASE_MARKERS:
        if core.endswith(marker):
            stem = core[: -len(marker)]
            if len(stem) >= 2 and (stem in GENITIVE_PRONOUN_STEMS or lex.is_nominal(strip_plural(stem))):
                return stem + " " + marker
    return None


def case_marker(sent, lex, rng, force=False):
    if not sent.words or not chance(rng, PROBABILITY, force):
        return []
    final = sent.final_verb(lex)
    perfective = _is_perfective(sent, lex)
    verb_type = transitivity(sent.core(_lexical_verb(sent, lex)), lex) if perfective else None
    f = sent.words[-1]
    word_set = set(sent.words)
    candidates = defaultdict(list)
    for i in sent.words:
        pre, core, post = sent.parts[i]
        if i != f and verb_type == "transitive":
            if core in ERGATIVE_TO_NOMINATIVE:
                if final.cell in COMPATIBLE_CELLS[SUBJECT_PRONOUNS[core]]:
                    candidates["ergative_missing"].append((i, ERGATIVE_TO_NOMINATIVE[core]))
            elif core.endswith("ले") and lex.is_nominal(strip_plural(core[:-2])):
                candidates["ergative_missing"].append((i, core[:-2]))
        if i != f and verb_type == "intransitive":
            if core in NOMINATIVE_TO_ERGATIVE and final.cell in COMPATIBLE_CELLS[SUBJECT_PRONOUNS[core]]:
                candidates["ergative_wrongly_added"].append((i, NOMINATIVE_TO_ERGATIVE[core]))
        nxt = i + 1
        if not post and nxt in word_set and not sent.parts[nxt][0]:
            swapped = swap_genitive(core, lex)
            if swapped:
                candidates["genitive_agreement"].append((i, swapped))
        detached = _detach_case_marker(core, lex)
        if detached:
            candidates["case_marker_detached"].append((i, detached))
    if not candidates:
        return []
    kind = rng.choice(sorted(candidates))
    i, new_core = rng.choice(candidates[kind])
    return [("case_marker_error", kind, sent.with_core(i, new_core))]
