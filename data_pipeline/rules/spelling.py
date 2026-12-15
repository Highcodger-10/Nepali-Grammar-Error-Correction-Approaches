from grammar.devanagari import ANUSVARA, CHANDRABINDU, VIRAMA, is_devanagari_word
from sentence import chance

PROBABILITY = 0.35
SPELLING_MIN_COUNT = 20
SPELLING_DOMINANCE = 10

SPELLING_SUBSTITUTIONS = [
    ("vowel_length", "ि", "ी"), ("vowel_length", "ी", "ि"),
    ("vowel_length", "ु", "ू"), ("vowel_length", "ू", "ु"),
    ("vowel_length", "इ", "ई"), ("vowel_length", "ई", "इ"),
    ("vowel_length", "उ", "ऊ"), ("vowel_length", "ऊ", "उ"),
    ("sibilant", "श", "स"), ("sibilant", "ष", "स"), ("sibilant", "ष", "श"),
    ("sibilant", "श", "ष"), ("sibilant", "स", "श"),
    ("ba_va", "ब", "व"), ("ba_va", "व", "ब"),
    ("retroflex_na", "ण", "न"),
    ("conjunct", "ज्ञ", "ग्य"), ("conjunct", "क्ष", "छ"),
    ("ri", "ृ", "्रि"),
    ("nasal_omission", CHANDRABINDU, ""), ("nasal_omission", ANUSVARA, ""),
]


def spelling_variants(word):
    for name, source, target in SPELLING_SUBSTITUTIONS:
        start = word.find(source)
        while start != -1:
            yield name, word[:start] + target + word[start + len(source):]
            start = word.find(source, start + 1)
    if word.endswith(VIRAMA) and len(word) >= 3:
        yield "halant_omission", word[:-1]


def spelling(sent, lex, rng, force=False):
    if not sent.words or not chance(rng, PROBABILITY, force):
        return []
    order = list(sent.words)
    rng.shuffle(order)
    for i in order:
        core = sent.core(i)
        count = lex.count(core)
        if count < SPELLING_MIN_COUNT or not is_devanagari_word(core):
            continue
        variants = [(kind, wrong) for kind, wrong in spelling_variants(core)
                    if lex.count(wrong) * SPELLING_DOMINANCE <= count]
        if variants:
            kind, wrong = rng.choice(variants)
            return [("spelling_error", kind, sent.with_core(i, wrong))]
    return []
