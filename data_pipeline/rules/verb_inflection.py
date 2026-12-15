from grammar.devanagari import is_well_formed


def verb_inflections(sent, lex, rng, force=False):
    out = []
    for i in sent.words:
        core = sent.core(i)
        lemma = lex.verb_lemmas.get(core)
        if not lemma or not core.startswith(lemma):
            continue
        suffix = core[len(lemma):]
        alternatives = lex.suffixes.get(suffix) if suffix else None
        if not alternatives:
            continue
        wrong = lemma + rng.choice(alternatives)
        if wrong != core and is_well_formed(wrong):
            out.append(("verb_inflections", "wrong_suffix", sent.with_core(i, wrong)))
    return out
