from sentence import Sentence

NOT_IN_MULTI_ERROR = {"pronouns_missing"}


def multi_error(sent, lex, rng, rules):
    wanted = rng.choice((2, 3))
    names = sorted(set(rules) - NOT_IN_MULTI_ERROR)
    rng.shuffle(names)
    current, applied = sent, []
    for name in names:
        variants = [v for v in rules[name](current, lex, rng, force=True) if v[2] != current.text]
        if variants:
            _, _, text = rng.choice(variants)
            current = Sentence(text)
            applied.append(name)
            if len(applied) == wanted:
                break
    if len(applied) < 2 or current.text == sent.text:
        return []
    return [("multi_error", f"{len(applied)}_errors", current.text)]
