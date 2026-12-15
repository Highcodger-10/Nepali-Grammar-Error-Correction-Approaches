import re
from dataclasses import dataclass

from grammar.devanagari import CHANDRABINDU, NASALS, VIRAMA, is_consonant, is_vowel, strip_zero_width

CELLS = ("1SG", "1PL", "2LOW", "2MID", "3LOW_M", "3LOW_F", "3MID_M", "3MID_F", "HON")
COMPATIBLE_CELLS = {
    "1SG": {"1SG"}, "1PL": {"1PL"}, "2LOW": {"2LOW"}, "2MID": {"2MID"},
    "3LOW": {"3LOW_M", "3LOW_F"}, "3MID": {"3MID_M", "3MID_F"}, "HON": {"HON"},
    "3PL_NOUN": {"3MID_M", "3MID_F", "HON"},
}

PRESENT = {
    "1SG": ["छु"], "1PL": ["छौं", "छौँ"], "2LOW": ["छस्"], "2MID": ["छौ"],
    "3LOW_M": ["छ"], "3LOW_F": ["छे"], "3MID_M": ["छन्"], "3MID_F": ["छिन्"],
}
NEG_PRESENT = {
    "1SG": ["दिनँ", "दिनं"], "1PL": ["दैनौं", "दैनौँ"], "2LOW": ["दैनस्"], "2MID": ["दैनौ"],
    "3LOW_M": ["दैन"], "3MID_M": ["दैनन्"], "3MID_F": ["दिनन्"],
}
PAST_HABITUAL = {
    "1SG": ["थें", "थेँ"], "1PL": ["थ्यौं", "थ्यौँ"], "2LOW": ["थिस्"], "2MID": ["थ्यौ"],
    "3LOW_M": ["थ्यो"], "3LOW_F": ["थी"], "3MID_M": ["थे"], "3MID_F": ["थिन्"],
}
PAST_CONSONANT = {
    "1SG": ["ें", "ेँ"], "1PL": ["्यौं", "्यौँ"], "2LOW": ["िस्"], "2MID": ["्यौ"],
    "3LOW_M": ["्यो"], "3LOW_F": ["ी"], "3MID_M": ["े"], "3MID_F": ["िन्"],
}
PAST_VOWEL = {
    "1SG": ["एँ", "एं"], "1PL": ["यौं", "यौँ"], "2LOW": ["इस्"], "2MID": ["यौ"],
    "3LOW_M": ["यो"], "3LOW_F": ["ई"], "3MID_M": ["ए"], "3MID_F": ["इन्"],
}
COPULA = {"1SG": ["हुँ"], "1PL": ["हौं", "हौँ"], "2MID": ["हौ"], "3LOW_M": ["हो"], "3MID_M": ["हुन्"]}
NEG_CHHA = {
    "1SG": ["छैनँ", "छैनं"], "1PL": ["छैनौं", "छैनौँ"], "2LOW": ["छैनस्"], "2MID": ["छैनौ"],
    "3LOW_M": ["छैन"], "3MID_M": ["छैनन्"],
}
PARADIGMS = {
    "PRESENT": PRESENT, "NEG_PRESENT": NEG_PRESENT, "PAST_HABITUAL": PAST_HABITUAL,
    "PAST_C": PAST_CONSONANT, "PAST_V": PAST_VOWEL, "COPULA": COPULA, "NEG_CHHA": NEG_CHHA,
}
STANDALONE = {"COPULA", "NEG_CHHA"}

HONORIFIC_ENDINGS = {
    "नुहुन्थ्यो": "past_habitual", "नुहुँदैन": "neg_present", "नुहुन्न": "neg_present",
    "नुहुनेछ": "future", "नुहुन्छ": "present", "नुभएन": "neg_past", "नुभयो": "past",
}

AUXILIARIES = (
    {e for v in PRESENT.values() for e in v}
    | {e for v in COPULA.values() for e in v}
    | {e for v in NEG_CHHA.values() for e in v}
    | {"थि" + e for v in PAST_VOWEL.values() for e in v}
    | {"हुनुहुन्छ", "हुनुहुन्थ्यो", "हुनुहुन्न", "होला", "होइन", "होइनन्"}
)

PERFECT_PARTICIPLE = re.compile(r"(?:ए|े)(?:को|का|की)$")


def _endings_longest_first(paradigm):
    pairs = [(cell, ending) for cell, endings in paradigm.items() for ending in endings]
    return sorted(pairs, key=lambda pair: -len(pair[1]))


_ENDINGS = {family: _endings_longest_first(p) for family, p in PARADIGMS.items()}
_HONORIFIC_LONGEST_FIRST = sorted(HONORIFIC_ENDINGS, key=len, reverse=True)

_STEM_OK = {
    "PRESENT": lambda s: s == "" or s[-1] in (VIRAMA, *NASALS) or s.endswith(("ने", "दै")),
    "NEG_PRESENT": lambda s: bool(s) and s[-1] in (VIRAMA, *NASALS),
    "PAST_HABITUAL": lambda s: bool(s) and s[-1] in (VIRAMA, *NASALS),
    "PAST_C": lambda s: bool(s) and is_consonant(s[-1]),
    "PAST_V": lambda s: bool(s) and s[-1] != VIRAMA,
}


@dataclass(frozen=True)
class VerbForm:
    word: str
    family: str
    cell: str
    stem: str
    tense: str = ""


def analyze_verb(word, lexicon):
    w = strip_zero_width(word)
    tags = lexicon.tags(w)
    if tags is not None and not any(t.startswith("V") for t in tags):
        return None
    for ending in _HONORIFIC_LONGEST_FIRST:
        if w.endswith(ending) and len(w) > len(ending):
            return VerbForm(w, "HON", "HON", w[: -len(ending)], HONORIFIC_ENDINGS[ending])
    for family in STANDALONE:
        for cell, ending in _ENDINGS[family]:
            if w == ending:
                return VerbForm(w, family, cell, "")
    for family in ("NEG_PRESENT", "PRESENT", "PAST_HABITUAL"):
        for cell, ending in _ENDINGS[family]:
            if w.endswith(ending) and _STEM_OK[family](w[: -len(ending)]):
                return VerbForm(w, family, cell, w[: -len(ending)])
    if tags is None or not any(t.startswith("VV") for t in tags):
        return None
    for family in ("PAST_C", "PAST_V"):
        for cell, ending in _ENDINGS[family]:
            if cell == "3LOW_F":
                continue
            if w.endswith(ending) and _STEM_OK[family](w[: -len(ending)]):
                return VerbForm(w, family, cell, w[: -len(ending)])
    return None


_IRREGULAR_PAST_STEM = {"जा": "ग", "हु": "भ"}
_IRREGULAR_INFINITIVE = {past: inf for inf, past in _IRREGULAR_PAST_STEM.items()}


def _present_stem_to_infinitive(stem):
    if stem == "":
        return "हु"
    if stem[-1] in NASALS:
        return stem[:-1]
    if stem.endswith("न्") and len(stem) >= 3 and is_vowel(stem[-3]):
        return stem[:-2]
    if stem.endswith(VIRAMA):
        return stem
    return None


def _infinitive_to_present_stem(inf):
    if inf.endswith(VIRAMA):
        return inf
    if inf[-1] in "उओ" and len(inf) >= 2 and is_vowel(inf[-2]):
        return inf + CHANDRABINDU
    return inf + "न्"


def _infinitive_to_negative_stem(inf):
    return inf if inf.endswith(VIRAMA) else inf + CHANDRABINDU


def _negative_stem_to_infinitive(stem):
    return stem[:-1] if stem[-1] in NASALS else stem


def _past_forms(inf, cell):
    if inf in _IRREGULAR_PAST_STEM:
        return [_IRREGULAR_PAST_STEM[inf] + PAST_VOWEL[cell][0]]
    if inf.endswith(VIRAMA):
        return [inf[:-1] + PAST_CONSONANT[cell][0]]
    if inf[-1] == "उ" and len(inf) >= 2 and is_vowel(inf[-2]):
        return [inf[:-1] + PAST_VOWEL[cell][0]]
    return [inf + PAST_VOWEL[cell][0]]


def _past_stem_to_infinitives(form):
    if form.family == "PAST_C":
        return [form.stem + VIRAMA]
    if form.stem in _IRREGULAR_INFINITIVE:
        return [_IRREGULAR_INFINITIVE[form.stem]]
    return [form.stem + "उ", form.stem]


def inflect(form, cell):
    family, stem = form.family, form.stem
    if family == "HON":
        if cell == "HON":
            return []
        if form.tense == "present" and cell in PRESENT:
            return [_infinitive_to_present_stem(stem) + PRESENT[cell][0]]
        if form.tense == "future" and cell in PRESENT:
            return [stem + "ने" + PRESENT[cell][0]]
        if form.tense == "past":
            return _past_forms(stem, cell)
        if form.tense == "past_habitual":
            return [_infinitive_to_present_stem(stem) + PAST_HABITUAL[cell][0]]
        if form.tense == "neg_present" and cell in NEG_PRESENT:
            return [_infinitive_to_negative_stem(stem) + NEG_PRESENT[cell][0]]
        return []
    if cell == "HON":
        if family == "PRESENT":
            if stem.endswith("दै"):
                return []
            if stem.endswith("ने"):
                return [stem[:-2] + "नुहुनेछ"]
            inf = _present_stem_to_infinitive(stem)
            return [inf + "नुहुन्छ"] if inf else []
        if family == "PAST_HABITUAL":
            inf = _present_stem_to_infinitive(stem)
            return [inf + "नुहुन्थ्यो"] if inf else []
        if family == "NEG_PRESENT":
            return [_negative_stem_to_infinitive(stem) + "नुहुँदैन"]
        if family in ("PAST_C", "PAST_V"):
            if stem == "थि":
                return ["हुनुहुन्थ्यो"]
            return [inf + "नुभयो" for inf in _past_stem_to_infinitives(form)]
        if family == "COPULA":
            return ["हुनुहुन्छ"]
        if family == "NEG_CHHA":
            return ["हुनुहुन्न"]
        return []
    paradigm = PARADIGMS[family]
    if cell not in paradigm:
        return []
    ending = paradigm[cell][0]
    return [ending] if family in STANDALONE else [stem + ending]


INTRANSITIVE_VERBS = {
    "हु", "जा", "आउ", "रह्", "बस्", "पुग्", "पर्", "बन्", "बढ्", "घट्", "लाग्", "मर्",
    "सुत्", "डुब्", "उठ्", "फर्क्", "निस्क्", "पस्", "खस्", "झर्", "छुट्", "टुट्", "फुट्",
    "बिग्र्", "जन्म्", "हुर्क्", "थाक्", "नाच्", "दौड्", "हिँड्", "चल्", "उड्", "बग्",
    "सुक्", "खुल्", "चढ्", "मिल्", "डर्", "डराउ", "रु", "डग्मगाउ", "उत्र्",
}
EITHER_WAY_VERBS = {"हार्", "जित्", "बोल्", "हाँस्"}

_PASSIVE = re.compile(r"^.{2,}(?:ि|इ)(?:एको|एका|एकी|ए|यो|यौं|यौँ|एँ|एन|एनन्)$")
_PROGRESSIVE = re.compile(r"^(.+?)(ि|इ)(?:रहेको|रहेका|रहेकी|सकेको|सकेका|सकेकी)$")
_PARTICIPLE = re.compile(r"^(.+?)(ेको|ेका|ेकी|एको|एका|एकी)$")


def _vowel_stem_infinitives(stem):
    if stem in _IRREGULAR_INFINITIVE:
        return [_IRREGULAR_INFINITIVE[stem]]
    return [stem + "उ", stem]


def verb_infinitives(word, lexicon):
    w = strip_zero_width(word)
    match = _PROGRESSIVE.match(w)
    if match:
        prefix, vowel = match.groups()
        return [prefix + VIRAMA] if vowel == "ि" else _vowel_stem_infinitives(prefix)
    match = _PARTICIPLE.match(w)
    if match:
        stem, ending = match.groups()
        return [stem + VIRAMA] if ending.startswith("े") else _vowel_stem_infinitives(stem)
    form = analyze_verb(w, lexicon)
    if form is not None:
        if form.family in ("PAST_C", "PAST_V"):
            return _past_stem_to_infinitives(form)
        if form.family == "HON":
            return [form.stem]
        if form.family in ("PRESENT", "PAST_HABITUAL") and not form.stem.endswith(("दै", "ने")):
            inf = _present_stem_to_infinitive(form.stem)
            return [inf] if inf else []
        if form.family == "NEG_PRESENT":
            return [_negative_stem_to_infinitive(form.stem)]
        return []
    for ending in ("दै", "ने", "न"):
        if w.endswith(ending) and len(w) > len(ending) + 1:
            return [_negative_stem_to_infinitive(w[: -len(ending)])]
    return []


def transitivity(word, lexicon):
    w = strip_zero_width(word)
    if _PASSIVE.match(w):
        return "intransitive"
    stems = verb_infinitives(w, lexicon)
    if not stems or any(s in EITHER_WAY_VERBS for s in stems):
        return None
    return "intransitive" if any(s in INTRANSITIVE_VERBS for s in stems) else "transitive"
