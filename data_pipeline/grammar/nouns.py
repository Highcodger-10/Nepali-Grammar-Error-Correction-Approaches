def strip_plural(word):
    for plural in ("हरू", "हरु"):
        if word.endswith(plural) and len(word) > len(plural):
            return word[: -len(plural)]
    return word


NOMINATIVE_TO_ERGATIVE = {
    "म": "मैले", "हामी": "हामीले", "तँ": "तैँले", "तिमी": "तिमीले",
    "ऊ": "उसले", "उनी": "उनले", "यिनी": "यिनले", "तिनी": "तिनले",
    "तपाईं": "तपाईंले", "तपाई": "तपाईले", "तपाईँ": "तपाईँले", "उहाँ": "उहाँले",
}
for _base in ("हामी", "तिमी", "तपाईं", "तपाई", "तपाईँ", "उहाँ", "उनी"):
    for _plural in ("हरू", "हरु"):
        NOMINATIVE_TO_ERGATIVE[_base + _plural] = _base + _plural + "ले"
ERGATIVE_TO_NOMINATIVE = {erg: nom for nom, erg in NOMINATIVE_TO_ERGATIVE.items()}
ERGATIVE_TO_NOMINATIVE["तैंले"] = "तँ"

_GROUP_OF_BASE = {
    "म": "1SG", "हामी": "1PL", "तँ": "2LOW", "तिमी": "2MID",
    "ऊ": "3LOW", "उनी": "3MID", "यिनी": "3MID", "तिनी": "3MID",
    "तपाईं": "HON", "तपाई": "HON", "तपाईँ": "HON", "उहाँ": "HON",
}
SUBJECT_PRONOUNS = {}
for _nom, _erg in NOMINATIVE_TO_ERGATIVE.items():
    SUBJECT_PRONOUNS[_nom] = SUBJECT_PRONOUNS[_erg] = _GROUP_OF_BASE[strip_plural(_nom)]
SUBJECT_PRONOUNS["तैंले"] = "2LOW"

POSSESSIVE_STEMS = ("मेर", "हाम्र", "तेर", "तिम्र", "आफ्न")
POSSESSIVES = {stem + ending for stem in POSSESSIVE_STEMS for ending in ("ो", "ी", "ा")}
GENITIVE_PRONOUN_STEMS = {
    "उस", "उन", "यस", "त्यस", "यिन", "तिन", "तपाईं", "तपाई", "तपाईँ", "उहाँ",
    "हामीहरू", "हामीहरु", "उनीहरू", "उनीहरु", "तिमीहरू", "तिमीहरु",
}
GENITIVE_SWAP = {"को": "की", "की": "को", "का": "की"}
POSSESSIVE_SWAP = {"ो": "ी", "ी": "ो", "ा": "ी"}

CASE_MARKERS = ("लाई", "बाट", "देखि", "सँग", "सम्म", "भन्दा", "तिर", "ले", "मा", "को", "का", "की")


def swap_genitive(core, lexicon):
    if core in POSSESSIVES:
        return core[:-1] + POSSESSIVE_SWAP[core[-1]]
    for ending, swapped in GENITIVE_SWAP.items():
        if core.endswith(ending) and len(core) > len(ending):
            stem = core[: -len(ending)]
            if stem in GENITIVE_PRONOUN_STEMS or lexicon.is_nominal(strip_plural(stem)):
                return stem + swapped
    return None
