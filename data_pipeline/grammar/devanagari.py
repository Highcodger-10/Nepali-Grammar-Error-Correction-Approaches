import re

VIRAMA = "्"
CHANDRABINDU = "ँ"
ANUSVARA = "ं"
NASALS = (CHANDRABINDU, ANUSVARA)
_ZERO_WIDTH = dict.fromkeys([0x200C, 0x200D], None)

PUNCTUATION = set("।॥?!,;:\"'“”‘’()[]{}<>-–—.…/|")


def strip_zero_width(text):
    return text.translate(_ZERO_WIDTH)


def is_consonant(ch):
    return "क" <= ch <= "ह" or "क़" <= ch <= "य़"


def is_vowel(ch):
    return "ऄ" <= ch <= "औ" or "ा" <= ch <= "ौ"


def is_devanagari_word(text):
    return bool(text) and all("ऀ" <= ch <= "ॿ" for ch in text)


_MALFORMED = re.compile(
    "्[ा-ौ्ँंऄ-औ]"
    "|[ा-ौ][ा-ौ्]"
    "|[ऄ-औ][ा-ौ्]"
)


def is_well_formed(word):
    return not _MALFORMED.search(word)


def split_token(token):
    start, end = 0, len(token)
    while start < end and token[start] in PUNCTUATION:
        start += 1
    while end > start and token[end - 1] in PUNCTUATION:
        end -= 1
    return token[:start], token[start:end], token[end:]


def is_word(core):
    return any(ch.isalnum() for ch in core)
