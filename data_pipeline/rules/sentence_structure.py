from grammar.devanagari import is_word, strip_zero_width
from grammar.nouns import CASE_MARKERS, POSSESSIVES, SUBJECT_PRONOUNS, strip_plural, swap_genitive
from grammar.verbs import AUXILIARIES, verb_infinitives
from sentence import chance

PROBABILITY = 0.35
CONJUNCTIONS = {"र", "तथा", "वा", "अनि", "एवं", "एवम्", "अथवा", "तर"}
COPULAR_VERBS = {"हु", "रह्", "बन्"}


def _is_modifier(core, lex):
    return (lex.is_modifier(core) or core in POSSESSIVES
            or swap_genitive(core, lex) is not None)


def _is_head_noun(core, lex):
    if lex.is_noun(core) or lex.is_noun(strip_plural(core)):
        return True
    for marker in CASE_MARKERS:
        if core.endswith(marker) and lex.is_noun(strip_plural(core[: -len(marker)])):
            return True
    return False


def _is_number(core, lex):
    tags = lex.tags(core)
    return core.isdigit() or (bool(tags) and all(t.startswith("M") for t in tags))


def _stranded_after_noun(sent, i, lex):
    modifier = strip_zero_width(sent.core(i))
    if modifier in SUBJECT_PRONOUNS or modifier == "जो" or _is_number(modifier, lex):
        return False
    nxt = i + 2
    if sent.parts[i + 1][2] or nxt >= len(sent.tokens) or not is_word(sent.core(nxt)) or sent.parts[nxt][0]:
        return False
    word = strip_zero_width(sent.core(nxt))
    return not (_is_head_noun(word, lex) or _is_modifier(word, lex)
                or word in AUXILIARIES or word in CONJUNCTIONS
                or bool(COPULAR_VERBS & set(verb_infinitives(word, lex))))


def sentence_structure(sent, lex, rng, force=False):
    if len(sent.words) < 3 or not chance(rng, PROBABILITY, force):
        return []
    options = {}
    f = sent.words[-1]
    start = f
    if (strip_zero_width(sent.core(f)) in AUXILIARIES and sent.words[-2] == f - 1
            and lex.is_nonfinite_verb(strip_zero_width(sent.core(f - 1)))):
        start = f - 1
    if start >= 2:
        options["verb_not_final"] = None
    pairs = [i for i, j in zip(sent.words, sent.words[1:])
             if j == i + 1 and _is_modifier(sent.core(i), lex) and _is_head_noun(sent.core(j), lex)
             and _stranded_after_noun(sent, i, lex)]
    if pairs:
        options["modifier_after_noun"] = pairs
    if not options:
        return []
    kind = rng.choice(sorted(options))
    if kind == "modifier_after_noun":
        i = rng.choice(options[kind])
        return [("sentence_structure_error", kind, sent.with_cores_swapped(i, i + 1))]
    pre, core, post = sent.parts[f]
    group = sent.tokens[start:f] + [pre + core]
    before, after = sent.tokens[:start], sent.tokens[f + 1:]
    j = rng.randint(1, len(before) - 1)
    moved = before[:j] + group + before[j:]
    moved[-1] += post
    return [("sentence_structure_error", kind, " ".join(moved + after))]
