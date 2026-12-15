from grammar.nouns import SUBJECT_PRONOUNS, strip_plural
from grammar.verbs import CELLS, COMPATIBLE_CELLS, inflect
from sentence import chance

PROBABILITY = 1.0


def _subject_group(sent, upto, lex):
    for i in sent.words:
        if i >= upto:
            break
        group = SUBJECT_PRONOUNS.get(sent.core(i))
        if group:
            return group
    for i in sent.words:
        if i >= upto:
            break
        core = sent.core(i)
        if core.endswith(("हरूले", "हरुले")) and lex.is_nominal(strip_plural(core[:-2])):
            return "3PL_NOUN"
    return None


def _agreement_kind(old, new):
    if "HON" in (old, new):
        return "honorific"
    if old[0] != new[0]:
        return "person"
    if old[:4] == new[:4]:
        return "gender"
    return "number_or_respect"


def agreement(sent, lex, rng, force=False):
    if not sent.words or not chance(rng, PROBABILITY, force):
        return []
    final = sent.final_verb(lex)
    if final is None:
        return []
    f = sent.words[-1]
    group = _subject_group(sent, f, lex)
    if group is None or final.cell not in COMPATIBLE_CELLS[group]:
        return []
    options = [(cell, form) for cell in CELLS if cell not in COMPATIBLE_CELLS[group]
               for form in inflect(final, cell) if form != final.word and lex.attested(form)]
    if not options:
        return []
    cell, form = rng.choice(options)
    return [("agreement_error", _agreement_kind(final.cell, cell), sent.with_core(f, form))]
