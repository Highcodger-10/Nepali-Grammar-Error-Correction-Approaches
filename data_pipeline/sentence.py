from grammar.devanagari import is_word, split_token
from grammar.verbs import analyze_verb


class Sentence:
    _UNSET = object()

    def __init__(self, text):
        self.text = " ".join(text.split())
        self.tokens = self.text.split(" ") if self.text else []
        self.parts = [split_token(t) for t in self.tokens]
        self.words = [i for i, (_, core, _) in enumerate(self.parts) if is_word(core)]
        self._final = self._UNSET

    def core(self, i):
        return self.parts[i][1]

    def final_verb(self, lex):
        if self._final is self._UNSET:
            self._final = analyze_verb(self.core(self.words[-1]), lex) if self.words else None
        return self._final

    def with_core(self, i, new_core):
        pre, _, post = self.parts[i]
        tokens = list(self.tokens)
        tokens[i] = pre + new_core + post
        return " ".join(tokens)

    def with_cores_swapped(self, i, j):
        tokens = list(self.tokens)
        (pre_i, core_i, post_i), (pre_j, core_j, post_j) = self.parts[i], self.parts[j]
        tokens[i], tokens[j] = pre_i + core_j + post_i, pre_j + core_i + post_j
        return " ".join(tokens)

    def without(self, i):
        pre, _, post = self.parts[i]
        tokens = list(self.tokens)
        if post and i > 0:
            tokens[i - 1] += post
            post = ""
        if pre and i + 1 < len(tokens):
            tokens[i + 1] = pre + tokens[i + 1]
            pre = ""
        tokens[i] = pre + post
        return " ".join(t for t in tokens if t)


def chance(rng, probability, force):
    return force or rng.random() < probability
