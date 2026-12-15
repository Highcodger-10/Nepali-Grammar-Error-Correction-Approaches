import random
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grammar.lexicon import Lexicon
from grammar.verbs import analyze_verb, inflect
from rules.agreement import agreement
from rules.case_marker import case_marker
from rules.homophone import homophones
from rules.missing_pronoun import pronouns_missing
from rules.missing_verb import verb_missing
from rules.multi_error import multi_error
from rules.sentence_structure import sentence_structure
from rules.spelling import spelling
from rules.verb_inflection import verb_inflections
from sentence import Sentence


def make_lexicon(vocab_words=()):
    pos = {
        "म": ["PMX"], "हामी": ["PMX"], "उनी": ["DDX"], "उहाँ": ["PTH"], "राम": ["NP"],
        "घर": ["NN"], "भात": ["NN"], "काम": ["NN"], "कुरा": ["NN"], "बहिनी": ["NN"],
        "नेपाल": ["NP"], "ठूलो": ["JM"], "यो": ["DDX"],
        "भने": ["VVYX2"], "गयो": ["VVYN1"], "गएँ": ["VVMX1"], "खायो": ["VVYN1"],
        "गर्यो": ["VVYN1"], "बताए": ["VVYX2"], "थियो": ["VVYN1"], "आइन्": ["VVYN1F"],
        "छ": ["VVYN1", "MM"], "छन्": ["VVYX2"], "स्वच्छ": ["JX"], "गर्ने": ["VN"],
    }
    vocab = Counter({w: 100 for w in vocab_words})
    lex = Lexicon(pos=pos, vocab=vocab, homophones={"आदि": ["आधी"]},
                  suffixes={"्यो": ["छन्"]}, verb_lemmas={"गर्यो": "गर"})
    return lex


class TestVerbAnalysis(unittest.TestCase):
    def setUp(self):
        self.lex = make_lexicon()

    def check(self, word, family, cell, stem):
        form = analyze_verb(word, self.lex)
        self.assertIsNotNone(form, word)
        self.assertEqual((form.family, form.cell, form.stem), (family, cell, stem), word)

    def test_recognises_tenses(self):
        self.check("गर्छ", "PRESENT", "3LOW_M", "गर्")
        self.check("गर्छन्", "PRESENT", "3MID_M", "गर्")
        self.check("गर्नेछ", "PRESENT", "3LOW_M", "गर्ने")
        self.check("छ", "PRESENT", "3LOW_M", "")
        self.check("भने", "PAST_C", "3MID_M", "भन")
        self.check("गयो", "PAST_V", "3LOW_M", "ग")
        self.check("गर्‍यो", "PAST_C", "3LOW_M", "गर")
        self.check("भन्नुभयो", "HON", "HON", "भन्")

    def test_rejects_non_verbs(self):
        self.assertIsNone(analyze_verb("स्वच्छ", self.lex))
        self.assertIsNone(analyze_verb("घर", self.lex))
        self.assertIsNone(analyze_verb("नदी", self.lex))
        self.assertIsNone(analyze_verb("गर्ने", self.lex))

    def test_inflect(self):
        lex = self.lex
        bhane = analyze_verb("भने", lex)
        self.assertEqual(inflect(bhane, "3LOW_M"), ["भन्यो"])
        self.assertEqual(inflect(bhane, "HON"), ["भन्नुभयो"])
        self.assertEqual(inflect(analyze_verb("भन्नुभयो", lex), "3MID_M"), ["भने"])
        self.assertIn("बताउनुभयो", inflect(analyze_verb("बताए", lex), "HON"))
        self.assertEqual(inflect(analyze_verb("गयो", lex), "HON"), ["जानुभयो"])
        self.assertEqual(inflect(analyze_verb("जानुभयो", lex), "3LOW_M"), ["गयो"])
        self.assertEqual(inflect(analyze_verb("जान्छ", lex), "HON"), ["जानुहुन्छ"])
        self.assertEqual(inflect(analyze_verb("जानुहुन्छ", lex), "3MID_M"), ["जान्छन्"])
        self.assertEqual(inflect(analyze_verb("आउँछ", lex), "HON"), ["आउनुहुन्छ"])
        self.assertEqual(inflect(analyze_verb("आउनुहुन्छ", lex), "3MID_M"), ["आउँछन्"])
        self.assertEqual(inflect(analyze_verb("गर्नेछ", lex), "HON"), ["गर्नुहुनेछ"])
        self.assertEqual(inflect(analyze_verb("थियो", lex), "HON"), ["हुनुहुन्थ्यो"])


class TestGrammarRules(unittest.TestCase):
    def test_agreement_changes_only_the_verb(self):
        lex = make_lexicon(["भन्यो", "भनें", "भन्नुभयो"])
        out = agreement(Sentence("उनले यो कुरा भने ।"), lex, random.Random(1), force=True)
        self.assertEqual(len(out), 1)
        _, kind, text = out[0]
        self.assertTrue(text.startswith("उनले यो कुरा "), text)
        self.assertIn(text.split()[-2], {"भन्यो", "भनें", "भन्नुभयो"})

    def test_agreement_skips_if_subject_does_not_match_verb(self):
        lex = make_lexicon(["भन्यो", "भनें"])
        self.assertEqual(agreement(Sentence("मैले यो कुरा भने ।"), lex, random.Random(1), force=True), [])

    def test_agreement_needs_attested_forms(self):
        lex = make_lexicon([])
        self.assertEqual(agreement(Sentence("उनले यो कुरा भने ।"), lex, random.Random(1), force=True), [])

    def case_candidates(self, text, lex=None):
        lex = lex or make_lexicon()
        found = {}
        for seed in range(200):
            for _, kind, out in case_marker(Sentence(text), lex, random.Random(seed), force=True):
                found.setdefault(kind, set()).add(out)
        return found

    def test_ergative_missing(self):
        found = self.case_candidates("रामले भात खायो ।")
        self.assertEqual(found["ergative_missing"], {"राम भात खायो ।"})
        self.assertEqual(found["case_marker_detached"], {"राम ले भात खायो ।"})

    def test_ergative_wrongly_added(self):
        found = self.case_candidates("म घर गएँ ।")
        self.assertEqual(found["ergative_wrongly_added"], {"मैले घर गएँ ।"})

    def test_no_ergative_missing_with_intransitive_verb(self):
        found = self.case_candidates("लिभरपुलले जितेको खेल भएको छ ।")
        self.assertNotIn("ergative_missing", found)
        found = self.case_candidates("आगलागीले घर गयो ।")
        self.assertNotIn("ergative_missing", found)

    def test_ergative_missing_looks_past_aspect_helper(self):
        found = self.case_candidates("रामले भात खाँदै आएको छ ।")
        self.assertEqual(found["ergative_missing"], {"राम भात खाँदै आएको छ ।"})

    def test_no_ergative_wrongly_added_with_transitive_verb(self):
        found = self.case_candidates("म भात खाइरहेको छु ।")
        self.assertNotIn("ergative_wrongly_added", found)
        found = self.case_candidates("म घर गएको छु ।")
        self.assertEqual(found["ergative_wrongly_added"], {"मैले घर गएको छु ।"})

    def test_no_ergative_change_in_present_tense(self):
        found = self.case_candidates("रामले भात खान्छ ।")
        self.assertNotIn("ergative_missing", found)

    def test_genitive_agreement(self):
        found = self.case_candidates("मेरी बहिनी आइन् ।")
        self.assertEqual(found["genitive_agreement"], {"मेरो बहिनी आइन् ।"})
        found = self.case_candidates("नेपालको घर ठूलो छ ।")
        self.assertEqual(found["genitive_agreement"], {"नेपालकी घर ठूलो छ ।"})

    def test_spelling_respects_dominance(self):
        lex = make_lexicon()
        lex.vocab = Counter({"पनि": 1000, "पनी": 5})
        _, kind, text = spelling(Sentence("उनी पनि आए ।"), lex, random.Random(0), force=True)[0]
        self.assertEqual((kind, text), ("vowel_length", "उनी पनी आए ।"))
        lex.vocab = Counter({"पनि": 1000, "पनी": 500})
        self.assertEqual(spelling(Sentence("उनी पनि आए ।"), lex, random.Random(0), force=True), [])

    def test_verb_not_final_keeps_auxiliary_and_danda(self):
        lex = make_lexicon()
        for seed in range(20):
            out = sentence_structure(Sentence("उनले नेपालमा काम गरेको छ।"), lex, random.Random(seed), force=True)
            for _, kind, text in out:
                if kind == "verb_not_final":
                    self.assertIn("गरेको छ", text)
                    self.assertTrue(text.endswith("।") and not text.endswith("छ।"), text)

    def test_multi_error_never_counts_a_no_op(self):
        lex = make_lexicon()

        def no_op(sent, lex, rng, force=False):
            return [("x", "noop", sent.text)]

        def real(sent, lex, rng, force=False):
            return [("x", "real", sent.text + " ।")]

        out = multi_error(Sentence("उनी घर गए"), lex, random.Random(0), {"a": no_op, "b": real})
        self.assertEqual(out, [])

    def test_modifier_after_noun(self):
        lex = make_lexicon()
        out = sentence_structure(Sentence("ठूलो घर"), lex, random.Random(0), force=True)
        self.assertEqual(out, [])
        found = set()
        for seed in range(20):
            for _, kind, text in sentence_structure(Sentence("उनले ठूलो घर किने ।"), lex,
                                                      random.Random(seed), force=True):
                if kind == "modifier_after_noun":
                    found.add(text)
        self.assertEqual(found, {"उनले घर ठूलो किने ।"})

    def modifier_swaps(self, text):
        lex = make_lexicon()
        return {t for seed in range(20)
                for _, kind, t in sentence_structure(Sentence(text), lex, random.Random(seed), force=True)
                if kind == "modifier_after_noun"}

    def test_no_modifier_swap_that_reads_correctly(self):
        self.assertEqual(self.modifier_swaps("उनले ठूलो घर काम गरे ।"), set())
        self.assertEqual(self.modifier_swaps("उनको ठूलो घर नेपालमा छ ।"), set())
        self.assertEqual(self.modifier_swaps("नेपालको घर हो ।"), set())
        self.assertEqual(self.modifier_swaps("अब ठूलो घर भएको छ ।"), set())
        self.assertEqual(self.modifier_swaps("उनले ठूलो घर र भात किने ।"), set())
        self.assertEqual(self.modifier_swaps("उनले ठूलो घर, भात किने ।"), set())

    def test_no_modifier_swap_for_numbers_or_pronouns(self):
        lex = make_lexicon()
        lex.pos["५०"] = ["MM"]
        found = {t for seed in range(20)
                 for _, kind, t in sentence_structure(Sentence("उनले ५० घर किने ।"), lex, random.Random(seed), force=True)
                 if kind == "modifier_after_noun"}
        self.assertEqual(found, set())
        self.assertEqual(self.modifier_swaps("अनि उनी घर गए ।"), set())


class TestWordRules(unittest.TestCase):
    def test_verb_missing_labels_auxiliary_correctly(self):
        lex = make_lexicon()
        out = {k: t for k, _, t in verb_missing(Sentence("उनले काम गरेको छ ।"), lex, random.Random(0), force=True)}
        self.assertEqual(out["main_verb_missing"], "उनले काम छ ।")
        self.assertEqual(out["auxiliary_verb_missing"], "उनले काम गरेको ।")

    def test_main_verb_kept_where_removing_it_leaves_a_correct_sentence(self):
        lex = make_lexicon()

        def kinds(text):
            return {k for k, _, _ in verb_missing(Sentence(text), lex, random.Random(0), force=True)}

        self.assertEqual(kinds("उनी घर गएका छन् ।"), {"auxiliary_verb_missing"})
        self.assertEqual(kinds("काम गरिएको छ ।"), {"auxiliary_verb_missing"})
        self.assertEqual(kinds("काम राम्रो गरेको छ ।"), {"auxiliary_verb_missing"})
        self.assertEqual(kinds("उनले काम गर्दै आएको छ ।"), {"auxiliary_verb_missing"})
        self.assertEqual(kinds("रामले भात खाएको छ ।"), {"main_verb_missing", "auxiliary_verb_missing"})
        self.assertEqual(kinds("उनले भात खायो ।"), {"main_verb_missing"})

    def test_auxiliary_only_after_participle(self):
        lex = make_lexicon()
        lex.pos["बढी"] = ["MM", "JX", "VR", "RR", "VQ"]
        kinds = {k for k, _, _ in verb_missing(Sentence("अवसर अझै पनि बढी छ ।"), lex, random.Random(0), force=True)}
        self.assertEqual(kinds, {"main_verb_missing"})

    def test_pronoun_rule_skips_ambiguous_words(self):
        lex = make_lexicon()
        lex.pos.update({"सरकार": ["NP", "PXR", "NN"], "त": ["PTN", "VCH", "CC", "TT", "FZ"]})
        out = pronouns_missing(Sentence("सरकार त हामी सबैको हो ।"), lex, random.Random(0))
        self.assertEqual([t for _, _, t in out], ["सरकार त सबैको हो ।"])

    def test_verb_inflection_skips_malformed_words(self):
        lex = make_lexicon()
        lex.suffixes = {"्यो": ["िछ"]}
        self.assertEqual(len(verb_inflections(Sentence("उसले काम गर्यो ।"), lex, random.Random(0))), 1)
        lex.verb_lemmas = {"गर्यो": "गर्"}
        lex.suffixes = {"यो": ["िछ"]}
        self.assertEqual(verb_inflections(Sentence("उसले काम गर्यो ।"), lex, random.Random(0)), [])
        lex.suffixes = {"यो": ["इने"]}
        self.assertEqual(verb_inflections(Sentence("उसले काम गर्यो ।"), lex, random.Random(0)), [])

    def test_removal_keeps_attached_danda(self):
        self.assertEqual(Sentence("उनी घर गए।").without(2), "उनी घर।")

    def test_verb_inflection_uses_whole_suffix(self):
        out = verb_inflections(Sentence("उसले काम गर्यो ।"), make_lexicon(), random.Random(0))
        self.assertEqual([t for _, _, t in out], ["उसले काम गरछन् ।"])

    def test_homophones_handle_repeated_word(self):
        out = homophones(Sentence("आदि र आदि ।"), make_lexicon(), random.Random(0))
        self.assertEqual([t for _, _, t in out], ["आधी र आदि ।", "आदि र आधी ।"])


if __name__ == "__main__":
    unittest.main()
