def pronouns_missing(sent, lex, rng, force=False):
    if len(sent.tokens) < 4:
        return []
    return [("pronouns_missing", "pronoun_removed", sent.without(i))
            for i in sent.words if lex.is_pronoun(sent.core(i))]
