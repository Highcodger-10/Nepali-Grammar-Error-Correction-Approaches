from grammar.devanagari import strip_zero_width
from grammar.nouns import ERGATIVE_TO_NOMINATIVE, strip_plural
from grammar.verbs import AUXILIARIES, PERFECT_PARTICIPLE, analyze_verb, transitivity
from sentence import chance

MAIN_VERB_PROBABILITY = 0.39
AUXILIARY_VERB_PROBABILITY = 0.23


def _is_verb(core, lex):
    word = strip_zero_width(core)
    return (lex.has_tag(word, "V") or bool(PERFECT_PARTICIPLE.search(word))
            or analyze_verb(word, lex) is not None)


def _is_ergative(core, lex):
    return core in ERGATIVE_TO_NOMINATIVE or (
        core.endswith("ले") and len(core) > 2 and lex.is_nominal(strip_plural(core[:-2])))


def _participle_removal_breaks(sent, main, lex):
    k = sent.words.index(main)
    if k > 0 and lex.is_nonfinite_verb(strip_zero_width(sent.core(sent.words[k - 1]))):
        return False
    if transitivity(sent.core(main), lex) != "transitive":
        return False
    return any(_is_ergative(strip_zero_width(sent.core(i)), lex) for i in sent.words[:k])


def verb_missing(sent, lex, rng, force=False):
    if len(sent.tokens) < 4 or not sent.words:
        return []
    f = sent.words[-1]
    main = aux = None
    if (strip_zero_width(sent.core(f)) in AUXILIARIES and len(sent.words) >= 2
            and lex.is_nonfinite_verb(strip_zero_width(sent.core(sent.words[-2])))):
        main, aux = sent.words[-2], f
    else:
        main = next((i for i in reversed(sent.words) if _is_verb(sent.core(i), lex)), None)
    out = []
    if (main is not None and chance(rng, MAIN_VERB_PROBABILITY, force)
            and (aux is None or _participle_removal_breaks(sent, main, lex))):
        out.append(("main_verb_missing", "main_verb_removed", sent.without(main)))
    if aux is not None and chance(rng, AUXILIARY_VERB_PROBABILITY, force):
        out.append(("auxiliary_verb_missing", "auxiliary_removed", sent.without(aux)))
    return out
