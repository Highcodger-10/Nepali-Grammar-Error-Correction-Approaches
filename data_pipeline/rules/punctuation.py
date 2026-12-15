from sentence import chance

PROBABILITY = 0.35
PUNCTUATION_MARKS = ["।", ",", ";", "?", "!", "(", ")", '"', "-"]
TERMINALS = ["।", "?", "!"]


def punctuation(sent, lex, rng, force=False):
    positions = [k for k, ch in enumerate(sent.text) if ch in PUNCTUATION_MARKS]
    if not positions or not chance(rng, PROBABILITY, force):
        return []
    k = rng.choice(positions)
    mark = sent.text[k]
    replacement = rng.choice([""] + [t for t in TERMINALS if t != mark]) if mark in TERMINALS else ""
    text = " ".join((sent.text[:k] + replacement + sent.text[k + 1:]).split())
    return [("punctuation_error", "removed" if not replacement else "replaced", text)]
