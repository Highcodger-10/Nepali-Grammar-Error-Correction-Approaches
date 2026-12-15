def homophones(sent, lex, rng, force=False):
    return [("homophones_error", "homophone", sent.with_core(i, alt))
            for i in sent.words for alt in lex.homophones.get(sent.core(i), ())]
