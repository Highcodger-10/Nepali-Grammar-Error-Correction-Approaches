import ast
import csv
from collections import Counter
from pathlib import Path

from grammar.devanagari import split_token, strip_zero_width
from grammar.verbs import PERFECT_PARTICIPLE


class Lexicon:
    def __init__(self, pos=None, vocab=None, homophones=None, suffixes=None, verb_lemmas=None):
        self.pos = pos or {}
        self.vocab = vocab or Counter()
        self.homophones = homophones or {}
        self.suffixes = suffixes or {}
        self.verb_lemmas = verb_lemmas or {}

    @classmethod
    def load(cls, resource_dir, sentences_path):
        resource_dir = Path(resource_dir)

        def literal(name):
            return ast.literal_eval((resource_dir / name).read_text(encoding="utf-8"))

        with open(resource_dir / "verb_lemma.csv", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        return cls(
            pos=literal("modified_possible_tags"),
            vocab=word_frequencies(sentences_path),
            homophones=literal("homophones_dict"),
            suffixes=literal("suffix"),
            verb_lemmas={row[0]: row[1] for row in rows},
        )

    def tags(self, word):
        return self.pos.get(word)

    def has_tag(self, word, prefix):
        return any(t.startswith(prefix) for t in self.pos.get(word, ()))

    def count(self, word):
        return self.vocab.get(word, 0)

    def attested(self, word, min_count=3):
        return self.vocab.get(word, 0) >= min_count

    def is_nominal(self, word):
        return any(t[0] in "NP" for t in self.pos.get(word, ()))

    def is_pronoun(self, word):
        tags = self.pos.get(word)
        return bool(tags) and all(t.startswith("P") for t in tags)

    def is_nonfinite_verb(self, word):
        if PERFECT_PARTICIPLE.search(word) or word.endswith("दै"):
            return True
        tags = self.pos.get(word)
        return bool(tags) and all(t.startswith("V") and not t.startswith("VV") for t in tags)

    def is_noun(self, word):
        tags = self.pos.get(word)
        return bool(tags) and all(t.startswith("N") for t in tags)

    def is_modifier(self, word):
        tags = self.pos.get(word)
        return bool(tags) and all(t[0] in "JDM" for t in tags)


def word_frequencies(sentences_path):
    raw = Counter()
    with open(sentences_path, encoding="utf-8") as f:
        for line in f:
            raw.update(line.split())
    vocab = Counter()
    for token, count in raw.items():
        core = strip_zero_width(split_token(token)[1])
        if core:
            vocab[core] += count
    return vocab
