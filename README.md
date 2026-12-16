# Grammatical Error Correction for Nepali

No public corpus of real Nepali writing annotated for grammatical errors was found, so a synthetic corpus was built instead and used to compare three ways of correcting Nepali grammar:

1. **A Rewriter:** a Transformer trained from scratch to rewrite the whole sentence;
2. **A Tagger:** a pretrained encoder (NepBERTa or MuRIL) fine-tuned to tag each word with an edit, in the style of GECToR;
3. **A Gated Rewriter:** the tagger decides whether a sentence needs correcting, and the rewriter decides how.

The 7,308,068 training pairs were made by corrupting correct news sentences with hand-written rules. All systems are scored on the same 22,000 held-out test pairs.

The chart below places eleven systems by how many test sentences they get exactly right and how often they change a sentence that was already correct. The labels in the chart are:

**Rewriters (blue):** encoder-decoder Transformers trained from scratch. All five use a 16,000-token SentencePiece vocabulary shared by the encoder and decoder, layer normalisation before each sublayer, GELU activations and dropout 0.1.

- **A:** a small Transformer: model width (d_model) 256, 4 attention heads, 4 encoder and 4 decoder layers, feed-forward size 1,024; 11.5M parameters. Trained on 550,000 pairs (50,000 per category) for 5 epochs.
- **A10:** run A trained for 5 more epochs, after the learning rate warms up again to 2.5 × 10⁻⁴.
- **B:** Transformer-base, the base size from the original Transformer paper: model width (d_model) 512, 8 attention heads, 6 encoder and 6 decoder layers, feed-forward size 2,048; 52.3M parameters. Trained on the same 550,000 pairs for 5 epochs.
- **C:** the same architecture as B, trained on all the training pairs for 5 epochs: 7.8 million, with copies of correct sentences added so that 10% need no change.
- **C10:** run C trained for 5 more epochs, after the learning rate warms up again to 2.5 × 10⁻⁴. This is "the rewriter" in every later comparison.

**Taggers (orange):** pretrained encoders fine-tuned to tag each word with an edit.

- **MuRIL tagger:** the tagger built on MuRIL, a multilingual encoder, with the thresholds its training notebook picked.
- **NepBERTa tagger, as trained:** the same tagger built on NepBERTa, an encoder pretrained on Nepali only, with the thresholds its training notebook picked.
- **tagger, exact-match settings** and **tagger, F0.5 settings:** the NepBERTa tagger with its thresholds and number of passes chosen on validation data, either for exact match or for edit F0.5, a score that weights precision above recall. The dashed lines join them to the NepBERTa tagger as trained.

**Gated rewriters (green):** the NepBERTa tagger decides whether C10 may rewrite a sentence.

- **gated, exact-match settings** and **gated, F0.5 settings:** the gate's thresholds chosen on validation data, either for exact match or for edit F0.5.

![Exact match against false alarms for all eleven systems on the 22,000 test pairs](images/results-overview.svg)

> [!NOTE]
> *The three NepBERTa tagger points are one trained model with identical weights. Only the settings it uses when correcting a sentence differ: how strongly it favours keeping a word unchanged, how sure it must be that a sentence has an error, and how many passes it makes.*

## Contents

- [Summary](#summary)
- [Project overview](#project-overview)
- [How to run](#how-to-run)
- [The problem](#the-problem-grammar-correction-with-no-annotated-errors)
- [Data](#data-73-million-error-pairs-made-by-rule)
- [System 1: the rewriter](#system-1-a-transformer-that-rewrites-the-sentence)
- [System 2: the tagger](#system-2-a-pretrained-encoder-that-tags-each-word-with-an-edit)
- [System 3: the gated rewriter](#system-3-the-tagger-as-a-gate-for-the-rewriter)
- [How the systems are scored](#how-the-systems-are-scored)
- [Results](#results)
- [Where the remaining gap comes from](#where-the-remaining-gap-comes-from)
- [What these results do not show](#what-these-results-do-not-show)
- [Next steps](#next-steps)
- [References](#references)

## Summary

| System                                    | Exact match | False alarms | Edit precision | Edit recall | Edit F0.5 |
| ----------------------------------------- | ----------: | -----------: | -------------: | ----------: | --------: |
| Rewriter (C10)                            |       81.7% |        18.4% |           85.1 |        83.4 |      84.8 |
| NepBERTa tagger, as trained               |       76.0% |         7.4% |           86.0 |        80.0 |      84.8 |
| NepBERTa tagger, settings for exact match |       80.8% |        14.6% |           84.4 |        82.7 |      84.1 |
| NepBERTa tagger, settings for F0.5        |       76.8% |         5.5% |           91.0 |        77.6 |      87.9 |
| Gated rewriter, settings for exact match  |       81.9% |        11.1% |           86.0 |        83.0 |      85.4 |
| Gated rewriter, settings for F0.5         |       74.8% |         3.8% |           92.9 |        75.3 |      88.7 |
| MuRIL tagger, as trained                  |       67.9% |         8.1% |           85.2 |        72.0 |      82.2 |

*Exact match: the output equals the reference correction. False alarms: the share of the 2,000 already-correct test sentences that the system changed. Edit precision, recall and F0.5 are word-level (see [How the systems are scored](#how-the-systems-are-scored)). Returning every input unchanged scores 9.1% exact match.*

- **More data helped the rewriter far more than a bigger model.** On the same 550,000 pairs, Transformer-base beats a small Transformer by 4.0 points of exact match. Training it on all 7.8 million pairs adds 10.0 more.
- **The pretrained taggers are precise but conservative.** The NepBERTa tagger matches the rewriter's edit F0.5 (84.8 against 84.8) and changes 7.4% of correct sentences against the rewriter's 18.4%, but it gets fewer sentences exactly right (76.0% against 81.7%).
- **Most of that gap was in the decision thresholds, not the model.** Choosing the tagger's thresholds and number of passes on validation data brings it to 80.8% exact match, or, tuned for precision, to an F0.5 of 87.9 at 91.0 precision: +3.1 points above the rewriter.
- **What remains is the tag vocabulary.** On the test pairs that its 5,000 tags can express in one pass, the tuned tagger is ahead of the rewriter (85.2% against 83.6% exact match). It falls behind on the 903 pairs the tags cannot express, mostly moved and inserted content words.
- **The two approaches are complementary.** Letting the tagger decide which sentences the rewriter may change cuts false alarms from 18.4% to 11.1%, blocking 146 of the rewriter's 368, while exact match stays where it was (81.9% against 81.7%). That small difference in exact match comes from one training run of each model, so it shows that the gate costs nothing, not that it gains anything.
- **A monolingual encoder beat a multilingual one.** With an identical recipe, the tagger built on NepBERTa scores 8.1 points of exact match above the one built on MuRIL.

> [!NOTE]
> *All errors here are synthetic, made by the same rules as the training data, so these numbers describe how well each system learns those rules. How they transfer to errors that people actually make is not yet measured (see [What these results do not show](#what-these-results-do-not-show)).*

## Project overview

The project is a pipeline: build training data from a news corpus, train models on it, and score every model on the same test pairs.

```mermaid
flowchart TD
    corpus["Nepali news corpus"] --> clean["Clean and filter"]
    clean -->|"correct sentences"| corrupt["Insert errors by rule"]
    corrupt -->|"error pairs"| split["Split by sentence<br/>training / validation / test"]
    split -->|"pairs"| rw["Train the rewriter<br/>runs A to C10"]
    split -->|"pairs"| tags["Turn pairs into word edits"]
    tags -->|"tagged examples"| tg["Train the tagger<br/>MuRIL and NepBERTa"]
    rw -->|"test predictions"| score["Score and compare"]
    tg -->|"test predictions"| score
```

1. **Data.** Correct sentences from a Nepali news corpus are cleaned, corrupted by hand-written error rules into pairs of an erroneous sentence and its correction, and split into training, validation and test sets.
2. **Tags.** For the tagger, every pair is rewritten as one edit tag per word.
3. **Training.** Each model is trained, tested and saved by its own notebook.
4. **Scoring.** One script reads every run's saved test predictions and computes every score, interval and comparison in this README.

## How to run

The corpus and everything built from it, and the trained models, which take 0.4 to 2.7 GB per run are not included in this repository. The corpus licence allows non-commercial research only and the articles belong to their publishers, so download the corpus yourself from its [IEEE DataPort page](https://ieee-dataport.org/open-access/large-scale-nepali-text-corpus) (Note: A free IEEE login is required; see step 3). Every `artifacts/` folder is created when its notebook runs.

The validation search over the tagger's settings and the gated rewriter, which produce the tuned and gated results above, are in `training/tuning/` (see step 7).

### What you need

- **Python 3.13** and [uv](https://docs.astral.sh/uv/) (or plain `pip`).
- **About 12 GB of free disk** for the corpus (1.8 GB) and the data built from it (10.2 GB), plus 0.4 to 2.7 GB for each trained run.
- **A free IEEE account**, to download the corpus.
- **GPUs for training.** Runs A and A10 trained on an Apple M4 laptop. Every other run trained on Kaggle's free notebooks with two NVIDIA T4 GPUs; a Kaggle account gives about 30 GPU hours a week, in sessions of at most 12 hours.
- **Internet access for the tagger notebooks:** they download MuRIL (about 950 MB) or NepBERTa (534 MB) from Hugging Face. NepBERTa is released under CC BY-NC-SA 4.0.

### 1. Set up the environment

From the repository root:

```bash
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

All commands below run from the repository root with this environment active.

### 2. Check the install (no data needed)

```bash
cd data_pipeline && python -m unittest discover -s tests -v; cd ..
```

30 tests of the error rules and the split run in under a second.

### 3. Get the corpus

Download `compiled.txt` from the [corpus page](https://ieee-dataport.org/open-access/large-scale-nepali-text-corpus) (a free IEEE login is required) and put it in `data/raw/`. Check that it is the same file:

```bash
shasum -a 256 data/raw/compiled.txt
```

The result should be `ce5e39aca8b36beb5ebda17a36a59cc519b52f01c714053f4f7bc57e6b795f9d` (on Linux, use `sha256sum`).

### 4. Build the data

Four scripts turn the corpus into training data. Each reads the output of the one before it, so run them in this order, from the repository root.

#### 4.1 Clean the corpus

```bash
python data_pipeline/preprocess.py data/raw/compiled.txt data/processed/filtered_sentences.txt
```

Reads the raw corpus (3,253,409 lines) and keeps the sentences of 3 to 20 words, dropping lines with Latin letters, list numbering, unbalanced quotes or brackets, and similar noise. It writes `data/processed/filtered_sentences.txt`, one sentence per line: 3,024,665 sentences, 0.6 GB. It needs about 2.1 GB of RAM.

#### 4.2 Insert errors by rule

```bash
python data_pipeline/augment.py data/processed/filtered_sentences.txt data/processed/augmented
```

Applies the hand-written error rules to every clean sentence, making pairs of an erroneous sentence and its correct original. Each error type gets its own file, `data/processed/augmented/<error_type>.txt`. In addition, 10% of the sentences get a version with two or three errors (`multi_error`), and 10% are copied unchanged (`no_error`), so that models also learn to leave correct sentences alone. It writes 8,338,620 pairs and a `stats.json` with the counts, 3.5 GB. The rules draw random choices from `--seed 42`, so a rerun gives the same pairs.

#### 4.3 Split into training, validation and test sets

```bash
python data_pipeline/split_dataset.py data/processed/augmented data/processed/splits
```

Splits the pairs 90 / 5 / 5 into training, validation and test sets. The set is chosen from a hash of the correct sentence, so every version of a sentence lands in the same set, and no test sentence is seen in training under another error type. The pairs of the dropped-pronoun rule are left out (`--exclude pronouns_missing`, the default). It writes `data/processed/splits/<error_type>/{train,valid,test}.txt` and a `stats.json`: 7,308,068 training pairs, 3.4 GB.

#### 4.4 Turn the pairs into tags (taggers only)

```bash
python training/tagger/make_tagged_data.py --splits data/processed/splits --out data/processed/tagged
```

Rewrites every pair as one edit tag per word, which is what the tagger learns to predict. The 5,000 most frequent tags become the tag vocabulary (`labels.txt`; change it with `--vocab`), and `tag_counts.tsv` counts every tag seen. Pairs that need more than one pass of tags also get examples for the later passes (`*.more_passes.txt`). It writes `data/processed/tagged/`, 2.6 GB, using all but one CPU core. The rewriters don't use this step.

Every pair file holds two lines per pair: the erroneous sentence, then the correct one. The tagged files hold, per example, the words (starting with `$START`) on one line and their tags on the next.

**Quick check on a small sample**, once `filtered_sentences.txt` exists:

```bash
python data_pipeline/augment.py data/processed/filtered_sentences.txt /tmp/gec-smoke/augmented --limit 2000
python data_pipeline/split_dataset.py /tmp/gec-smoke/augmented /tmp/gec-smoke/splits
python training/tagger/make_tagged_data.py --splits /tmp/gec-smoke/splits --out /tmp/gec-smoke/tagged --limit 200
```

### 5. Train the models

| Notebook                                                                                                                                                        | Run                                                        | Where it was trained |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- | -------------------- |
| [`training/transformer/train_transformer.ipynb`](training/transformer/train_transformer.ipynb)                                                                 | A; its step 14 continues to A10                            | Apple M4 laptop      |
| [`training/transformer_base_small_data/train_transformer_base_small_data.ipynb`](training/transformer_base_small_data/train_transformer_base_small_data.ipynb) | B                                                          | Kaggle, 2× T4       |
| [`training/transformer_base/train_transformer_base.ipynb`](training/transformer_base/train_transformer_base.ipynb)                                             | C with `EXTRA_EPOCHS = 0`; C10 with `EXTRA_EPOCHS = 5` | Kaggle, 2× T4       |
| [`training/tagger/train_tagger.ipynb`](training/tagger/train_tagger.ipynb)                                                                                     | MuRIL tagger                                               | Kaggle, 2× T4       |
| [`training/tagger_nepberta/train_tagger_nepberta.ipynb`](training/tagger_nepberta/train_tagger_nepberta.ipynb)                                                 | NepBERTa tagger                                            | Kaggle, 2× T4       |

Each notebook starts with a description of its steps, and keeps every setting in a cell. Data paths are relative to the notebook's own folder, so a notebook opened from its folder finds `data/processed/` without changes. For a quick test run, set `TRAIN_PAIRS_PER_TYPE = 2_000` in that cell.

### 6. Score the runs

```bash
python training/summarize_results.py
```

This prints Markdown tables of the scores, the scores by error type, detection rates, 95% bootstrap intervals and paired comparisons, for every run whose `test_predictions.csv` is present; it skips the others. It also reads each run's `best.pt` and history for the parameter counts and training times. It takes a few seconds.

### 7. Tune the tagger and the gate

The tuned and gated results come from a search over the NepBERTa tagger's settings on the 11,000 validation pairs. It needs three things from earlier steps: the trained NepBERTa tagger (`training/tagger_nepberta/artifacts/`), its converted encoder (`training/tagger_nepberta/nepberta_pytorch/`, which step 2 of its notebook creates) and run C10 (`training/transformer_base/ten_epochs/artifacts/`). Run these five scripts in order.

```bash
python training/tuning/transformer_outputs.py
```

Corrects the validation pairs with C10. The gate needs these outputs to score its settings.

```bash
python training/tuning/tune_tagger.py grid
```

Runs the tagger on the validation pairs with all 689 combinations of `keep_bias`, first-pass threshold and later-pass threshold, and records its output after each of 1 to 5 passes.

```bash
python training/tuning/tune_tagger.py final
```

Scores every combination on validation, both as the tagger alone and as a gate for C10, and keeps the best for exact match and for F0.5 (`picks.json`). It then runs those settings once on the test pairs and compares each with C10: exact match with a McNemar test, F0.5 with a paired bootstrap interval (`test_final.csv`).

```bash
python training/tuning/gate_stats.py
```

Counts what each gate setting sends to the rewriter and what it holds back (`gate_stats.json`).

```bash
python training/tuning/measure_passes.py
```

Scores the tagger after each pass on the test pairs, with its trained settings and with no thresholds at all (`nepberta_passes.csv`). Everything is written to `training/tuning/artifacts/`.

### 8. Correct your own sentences

The last step of each notebook corrects a few example sentences with the model it has just trained, and you can replace them with your own. The rewriter notebooks call `correct_batch(model, sentences)`; the tagger notebooks call `explain(sentence)`, which also prints the tags applied in each pass. The trained models are not distributed, so a notebook has to be run first.

## The problem: grammar correction with no annotated errors

For English, systems are trained and evaluated on corpora in which teachers have annotated real learner writing, such as the CoNLL-2014 and BEA-2019 shared-task data. Each sentence a learner wrote is stored with the corrections made to it. An illustration of the format:

| Learner's sentence                              | Corrected                                                                           |
| ----------------------------------------------- | ----------------------------------------------------------------------------------- |
| Yesterday I go to the market and buy two apple. | Yesterday I **went** to the market and **bought** two **apples**. |

No comparable public corpus for Nepali was available at the time this project was made.

Nepali is written in Devanagari and is morphologically rich. Case markers attach to nouns: `घर` "house" becomes `घरमा` "in the house", and `राम` "Ram" becomes `रामले` when Ram is the one doing the action. Verbs inflect for person, number, gender and honorific level. The present tense of `खानु` "to eat":

| Subject  | Verb               | Meaning                    |
| -------- | ------------------ | -------------------------- |
| म       | खान्छु       | I eat                      |
| हामी | खान्छौं     | we eat                     |
| तिमी | खान्छौ       | you (familiar) eat         |
| ऊ       | खान्छ         | he eats                    |
| ऊ       | खान्छे       | she eats                   |
| उहाँ | खानुहुन्छ | he or she (honorific) eats |

English marks agreement too (*he eat* instead of *he eats*), but for most verbs it rests on one ending, `-s`, in the present tense only. However, unlike English verbs, a Nepali verb ending carries person, number, gender and honorific level whatever the tense, and the verb comes last, often several words after its subject. A single wrong ending can therefore break agreement across the whole sentence:

| With an error                        | Corrected                                              | What is wrong                                                                                         |
| ------------------------------------ | ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| म भात खान्छ ।              | म भात **खान्छु** ।                    | "I eat rice": `म` "I" needs the first-person ending `-छु`, not the third-person `-छ`        |
| उहाँ भोलि घर जान्छ । | उहाँ भोलि घर **जानुहुन्छ** । | "He or she will go home tomorrow": `उहाँ` is honorific, so the verb must be honorific too       |
| राम भात खायो ।            | **रामले** भात खायो ।                | "Ram ate rice": with a transitive verb in the past tense, the subject takes the case marker `-ले` |

For this project, correct sentences were taken from a large news corpus, and rules were written that introduce typical errors, so that each pair is a corrupted sentence and its correct original.

The same idea was used in an earlier undergraduate team project at Pulchowk Campus, Tribhuvan University (Rishav Bhattarai (Me), Sumit Aryal and Takshak Bikram Bist, supervised by Anku Jaiswal), described in a paper by Aryal and Jaiswal (2024). That system fine-tuned MuRIL and NepBERTa to detect whether a sentence contains an error, then suggested corrections by predicting masked words, keeping only the suggestions the detector judged correct. The error rules here extend that project's data pipeline, and the word lists in `data_pipeline/` were built in it. The correction systems compared below take a different approach from that system's: they rewrite the whole sentence or tag each word with an edit, and they are evaluated on held-out test pairs.

Two common designs are compared here. They differ in what the model outputs:

- **Rewriting**: the model writes out the whole corrected sentence, one token at a time. It can be an encoder–decoder (sequence-to-sequence) Transformer, which reads the erroneous sentence with an encoder and writes the correction with a decoder, as the rewriters here do. It can also be a decoder-only large language model, which reads the sentence as part of its prompt and continues with the correction. Either way it can produce any correction, including reordering, but it can also change words that were fine.
- **Edit tagging**, introduced as GECToR (Omelianchuk et al., 2020), predicts one edit per input word, such as keep, delete, or replace with a given word. The output is limited to what the tag vocabulary can express, but the model is an encoder that can start from a pretrained language model, runs in parallel over the words, and tends to leave correct text alone.

The questions are therefore: given only synthetic data, how do the two designs compare; where does each fail, and why; and can they be combined?

## Data: 7.3 million error pairs made by rule

![Data pipeline: news corpus, clean sentences, error pairs, split by sentence, scored subsets](images/data-pipeline.svg)

*Figure 1. From news text to scored pairs. Every version of a correct sentence lands in the same split, so no test sentence is seen in training under another error type.*

1. **Clean.** [`preprocess.py`](data_pipeline/preprocess.py) keeps sentences of 3 to 20 words from Rabindra Lamsal's *Large Scale Nepali Text Corpus* (IEEE DataPort, 2020), which collects articles from eleven Nepali news portals. It drops lines with Latin letters, list numbering, unbalanced quotes or brackets, and similar noise, leaving **3,024,665 sentences**.
2. **Corrupt.** [`augment.py`](data_pipeline/augment.py) applies the error rules and makes **8,338,620 pairs**. Rules were written for ten error types. A *multi-error* category applies two or three rules to one sentence, and *no error* pairs copy the sentence unchanged, so that models also learn when to leave a sentence alone. A rule for dropped pronouns was generated but left out of training, because Nepali drops pronouns freely and most of its "errors" were grammatical sentences.
3. **Split.** [`split_dataset.py`](data_pipeline/split_dataset.py) splits the pairs 90 / 5 / 5 by a hash of the correct sentence: 7,308,068 training, 405,734 validation and 408,195 test pairs.
4. **Sample.** Validation uses the first 1,000 pairs of each of the 11 categories (11,000 pairs) and testing the first 2,000 (22,000 pairs). Because the test categories are equal in size, the overall scores weight every error type equally; this is not how often each error occurs in real writing.

| Error type                                                   | What the rule does                                                               | Example: with error → corrected                                                                                                                                                  | Training pairs |
| ------------------------------------------------------------ | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------: |
| [Agreement](data_pipeline/rules/agreement.py)                 | The verb no longer agrees with its subject in person, number or honorific level. | हामी दुई मिल्ने साथी हुँ। → हामी दुई मिल्ने साथी हौँ।                                                                                  |        232,337 |
| [Missing auxiliary verb](data_pipeline/rules/missing_verb.py) | An auxiliary such as छ, छन् or थियो is removed.                          | ट्याक्सी र कारहरूको व्यवस्थापन नगण्य देखिँदो। → ट्याक्सी र कारहरूको व्यवस्थापन नगण्य देखिँदो छ। |        229,501 |
| [Case marker](data_pipeline/rules/case_marker.py)             | A case marker is dropped, swapped or split from its noun.                        | यस को कारण कसैले नबिगारुन भन्ने थियो। → यसको कारण कसैले नबिगारुन भन्ने थियो।                                       |        837,384 |
| [Homophone](data_pipeline/rules/homophone.py)                 | A word is replaced by one that sounds alike.                                     | बधाई दीन हिँडेको । → बधाई दिन हिँडेको ।                                                                                                            |        466,842 |
| [Missing main verb](data_pipeline/rules/missing_verb.py)      | The main verb is removed.                                                        | पाहुनालाई नेपालीले हृदयदेखि स्वागत । → पाहुनालाई नेपालीले हृदयदेखि स्वागत गर्छन् ।                         |      1,041,220 |
| [Several errors](data_pipeline/rules/multi_error.py)          | Two or three of the other rules applied to one sentence.                         | त्यो कमजोरि भएकै । → त्यो कमजोरी भएकै छ ।                                                                                                         |        270,690 |
| [No error](data_pipeline/augment.py)                          | The correct sentence is left unchanged.                                          | पानी एकदमै बढी पिउँछु । → पानी एकदमै बढी पिउँछु ।                                                                                          |        271,262 |
| [Punctuation](data_pipeline/rules/punctuation.py)             | The sentence-final mark is removed or changed.                                   | यो लक्ष्यको ५९ प्रतिशत थियो → यो लक्ष्यको ५९ प्रतिशत थियो।                                                                        |        951,175 |
| [Word order](data_pipeline/rules/sentence_structure.py)       | A word or phrase is moved to another position.                                   | ट्राफिक नियम गर्नुभयो उल्लंघन ? → ट्राफिक नियम उल्लंघन गर्नुभयो ?                                                            |        947,114 |
| [Spelling](data_pipeline/rules/spelling.py)                   | A common misspelling, such as a short for a long vowel or श for ष.             | यो देशको अख्तीयार हो । → यो देशको अख्तियार हो ।                                                                                              |        946,950 |
| [Verb inflection](data_pipeline/rules/verb_inflection.py)     | A verb gets a wrong ending.                                                      | यो प्रतियोगितापछि के हुन्छौ ? → यो प्रतियोगितापछि के हुन्छ ?                                                                      |      1,113,593 |

## System 1: A Transformer that rewrites the sentence

The first system is a standard encoder-decoder Transformer (Vaswani et al., 2017), trained from scratch on the synthetic pairs with no pretraining. The sentence with errors goes in, and the decoder writes the corrected sentence one subword at a time.

![The rewriter: SentencePiece, a six-layer encoder and a six-layer decoder](images/rewriter.svg)

*Figure 2. The rewriter: Transformer-base, as in the original Transformer paper. The SentencePiece tokenizer (Kudo and Richardson, 2018) is trained on a random million of the 2.6 million correct training sentences. At test time the decoder takes the most likely subword at each step (greedy decoding).*

**Training.** AdamW with a peak learning rate of 5 × 10⁻⁴, 4,000 warm-up steps and cosine decay, label smoothing of 0.1, dropout of 0.1, batches of 24,576 tokens, and mixed precision on two T4 GPUs. Copies of correct sentences are added so that 10% of the training pairs need no change.

**Runs.** To separate the effect of model size from the effect of data, five versions were trained:

- **A:** a small Transformer (width 256, 4 + 4 layers, 11.5M parameters) on 550,000 pairs, 50,000 per category, for 5 epochs; **A10** continues it to 10 epochs.
- **B:** Transformer-base (52.3M parameters) on the same 550,000 pairs with the same recipe.
- **C:** Transformer-base on all 7.8 million pairs for 5 epochs; **C10** continues it to 10 after a warm restart of the learning rate to 2.5 × 10⁻⁴. C10 is "the rewriter" in the rest of this README.

## System 2: A pretrained encoder that tags each word with an edit

The second system follows GECToR. Instead of writing the corrected sentence, the model gives every input word one tag that says how to change it. Applying the tags produces the output.

### From sentence pairs to tags

Sentences are split into words on spaces. Punctuation at the edge of a word is split off and, if it was attached, marked with `@@`, so `छ।` becomes `छ @@।`. A `$START` token goes in front so that a word can be inserted at the beginning. [`training/tagger/make_tagged_data.py`](training/tagger/make_tagged_data.py) aligns each erroneous sentence with its correction and writes the edits as tags, defined in [`training/tagger/tags.py`](training/tagger/tags.py):

| Tag                                                                                                      | Effect on the word       | Example                                                   | In the vocabulary |
| -------------------------------------------------------------------------------------------------------- | ------------------------ | --------------------------------------------------------- | ----------------: |
| `$KEEP`                                                                                                | leave the word           |                                                           |                 1 |
| `$DELETE`                                                                                              | remove it                | a misplaced word is removed here and added back elsewhere |                 1 |
| `$APPEND_x` | insert the word x after it | गरेको → गरेको थियो (`$APPEND_थियो`)    | 4,211                    |                                                           |                   |
| `$REPLACE_x` | replace it with x | भय → भए (`$REPLACE_भए`)                                    | 237                      |                                                           |                   |
| `$SUF_a_b` | change its ending a to b | नगरपालिका → नगरपालिकाले (`$SUF__ले`)  | 340                      |                                                           |                   |
| `$SUB_a_b` | change a piece a that occurs once in it to b | षर्मा → शर्मा (`$SUB_ष_श`)  | 209                      |                                                           |                   |
| `$MERGE`                                                                                               | join it to the next word | सरकार ले → सरकारले                         |                 1 |
| `$SPLIT_x` | split its ending x off as a separate word | बस्नेछ → बस्ने छ (`$SPLIT_छ`) | 0                        |                                                           |                   |

**Example** (a multi-error pair: a spelling error and a missing auxiliary):

| Word          | `$START`            | त्यो                        | कमजोरि | भएकै | । |
| ------------- | --------------------- | ------------------------------- | ------------ | -------- | -- |
| **Tag** | `$KEEP` | `$KEEP` | `$SUB_ि_ी` | `$APPEND_छ` | `$KEEP`    |          |    |

Applying the tags gives त्यो कमजोरी भएकै छ ।, the reference correction.

Three design choices follow from the data:

- **One tag per word per pass.** A pair that needs two edits on one word, or that moves a phrase, is corrected over several passes, and each later pass becomes an extra training example. 96.4% of the training pairs with an error need a single pass.
- **The most common way to write each change.** The same change can often be written as a suffix change, a substitution or a whole-word replacement: `गयो` → `गयौं` could be `$SUF_ो_ौं`, `$SUB_ो_ौं` or `$REPLACE_गयौं`. The script picks whichever is possible most often in a sample of the training pairs, so that one tag serves many words.
- **A fixed vocabulary of 5,000 tags.** The training data uses 98,351 distinct tags, most of them rare. The model predicts the 5,000 most frequent, which express every edit of 95.5% of the training pairs with an error. Moving a word is written as a deletion plus `$APPEND_x` at its new place, so it is only possible when that word is among the append tags.

**Why not more than 5,000 tags.** Most tags are rare: 51,665 of the 98,351 are used only once, and every tag left out is used at most 38 times in the 7.6 million tagged training examples. A larger vocabulary would add little:

| Tags kept       | Uses of the rarest kept tag | Edits in training covered |
| --------------- | --------------------------- | ------------------------- |
| 1,000           | 324                         | 91.7%                     |
| 2,000           | 135                         | 94.0%                     |
| **5,000** | **38**                | **96.3%**           |
| 10,000          | 14                          | 97.6%                     |
| 20,000          | 5                           | 98.6%                     |
| 50,000          | 1                           | 99.5%                     |
| 98,351 (all)    | 1                           | 100%                      |

Edits are all tags except `$KEEP`. Going to 10,000 would add 1.3 points, with tags that have 14 to 38 examples each, too few to learn from. The output layer would also grow by 768 weights per tag: 3.8M weights for 5,000 tags, 75.5M for all of them.

> [!NOTE]
> *An edit outside the 5,000 tags has no tag of its own. In training, such a word gets no tag target: the tag layer is neither rewarded nor penalised there, but the detection layer still learns that the word is wrong. At inference, the tag layer can only choose among the 5,000 tags, so such an edit is never produced. The tagger leaves the word as it is or picks another tag, and rarely gets the sentence right. 903 test pairs need at least one such edit ([click here for more info](#the-5000-tags-cannot-express-moved-content-words)).*

### The model: one encoder, two output layers

![The tagger: a pretrained encoder reads each word at its first subword; a tag layer and a detection layer sit on top](images/tagger-model.svg)

*Figure 3. The tagger, with the training targets for the example pair. Both output layers read the same word vectors and are trained together, with equal weight on the two losses. The detection target is simply whether the word's tag is anything other than `$KEEP`, so it needs no extra labels, and it is learned even for words whose tag falls outside the 5,000.*

**Encoders.** The same tagger was trained twice: on NepBERTa (Timilsina et al., 2022), a BERT model pretrained on Nepali news text only, and on MuRIL (Khanuja et al., 2021), pretrained on Indian languages including Nepali. For MuRIL, only the 24,595 of its 197,258 subwords that occur in this data were kept, to make the model smaller: the rest, mostly from other languages and scripts, are never used, and their vectors made up more than half of MuRIL's 237M parameters. The two models have 112.7M and 108.2M parameters respectively.

**Training.** 8,108,450 training examples: every pair, the extra examples for later passes, and copies of correct sentences so that 10% need no change. For the first 2,000 steps the encoder is frozen and only the two output layers learn, at a learning rate of 10⁻³; then the whole model trains at 2 × 10⁻⁵ with 1,000 warm-up steps and linear decay. Batches hold 16,384 subwords; there are two epochs, in mixed precision on two T4 GPUs.

### At test time: three settings and a pass limit

![Tagger inference: run the tagger, check for an error, choose which words to edit, apply the tags, repeat](images/tagger-inference.svg)

*Figure 4. Turning the tagger's probabilities into edits. `keep_bias` is a per-word confidence bar from the tag layer; `min_error_prob` is a sentence-level check from the detection layer. Both come from GECToR. A separate, stricter threshold was added for passes 2 and later, for reasons given in the analysis.*

Raising `keep_bias` or the thresholds trades recall for precision. The training notebook chose `keep_bias` = 0.5 and `min_error_prob` = 0.7 from a small grid on validation, with up to five passes; this is called the tagger "as trained" here. All four settings were later chosen on validation more thoroughly ([below](#choosing-the-thresholds-on-validation-closes-most-of-the-gap)).

## System 3: the tagger as a gate for the rewriter

The rewriter's main weakness is changing sentences that were already correct; the tagger's is that it cannot express some corrections at all. The third system uses each for what it does best: the tagger decides whether a sentence needs correcting, and the rewriter decides how.

![The gated rewriter: the tagger runs one pass; if it would change anything, the rewriter rewrites the sentence, otherwise it is kept](images/gated-rewriter.svg)

*Figure 5. The gated rewriter. With the gate chosen for exact match, 90.9% of the test sentences go to the rewriter: 98.3% of those with an error and 16.7% of those already correct.*

Using an error detector to guide a corrector is an established idea. Chen et al. (2020) tag erroneous spans and let a sequence-to-sequence model rewrite only those spans, mainly to save time; Yuan et al. (2021) feed a detector's predictions into the corrector and use them to re-rank its outputs. The gate here is simpler: it acts on whole sentences and needs no retraining of either model. The question is whether it helps in this setting.

## How the systems are scored

- **Test set.** 22,000 held-out pairs, 2,000 from each of the 11 categories. 9.1% of them are already correct, so returning the input unchanged scores 9.1% exact match.
- **Exact match:** the output equals the reference word for word.
- **False alarms:** the share of the 2,000 correct test sentences that a system changed. Lower is better.
- **Edit precision, recall and F0.5.** The source is aligned word by word with the reference (the needed edits) and with the output (the edits made), using Python's `difflib` on whitespace-separated words. An edit counts only if it matches a needed edit exactly. F0.5 weights precision more than recall, as is usual in GEC, because a wrong correction is worse than a missed one. This is a simple word-level scorer, not M2 (Dahlmeier and Ng, 2012) or ERRANT (Bryant et al., 2017), so its numbers are not comparable with published English results.
- **Uncertainty.** 95% intervals come from 1,000 bootstrap resamples of the test pairs, the same resamples for every system, so differences between systems are paired. Differences in exact match are tested with McNemar's test (McNemar, 1947) on the paired outcomes. The test uses only the sentences on which two systems disagree: if the systems were equally good, those would split about evenly between them. Its statistic z measures how far the actual split is from even, in standard deviations; values above about 2 are unlikely to arise by chance (p < 0.05).
- **Choosing settings.** Thresholds and the number of passes were chosen on the 11,000 validation pairs only. Each chosen setting was then scored on the test set once. Two design choices were prompted by test results, though: the gate was first tried on the test set, and the separate threshold for later passes came from the analysis of test outputs described below. Their settings were chosen on validation, but for these two the test set is not untouched (see [What these results do not show](#what-these-results-do-not-show)).
- **Checks.** All test-time code was rebuilt outside the training notebooks. The rebuilt rewriter reproduces the notebook's test outputs on all 1,100 sentences checked, the rebuilt tagger on 99.95% of the 22,000, and the tuning grid reproduces the notebook's validation scores within 0.03 points.

## Results

### More data helped the rewriter far more than a bigger model

![Exact match of the five rewriter runs](images/rewriter-runs.svg)

On the same 550,000 pairs, the larger model adds 4.0 points (B against A, McNemar z = 19.0); all the data adds 10.0 more (C against B, z = 37.5). Run C also trained for many more steps, so this compares more data together with the training it brings. Five more epochs gave C10 1.0 point over C (z = 6.9); its validation exact match was 81.5% after epoch 9 and 81.4% after epoch 10, so it had stopped improving. False alarms grow with the data: the full-data models change more than one correct sentence in six.

| Run | Model        | Training pairs | Epochs | Exact match | False alarms |    P |    R | F0.5 |       Training |
| --- | ------------ | -------------: | -----: | ----------: | -----------: | ---: | ---: | ---: | -------------: |
| A   | Small, 11.5M |        549,998 |      5 |       66.7% |         8.2% | 77.5 | 67.3 | 75.2 |     55 min, M4 |
| A10 | Small, 11.5M |        549,998 |     10 |       69.5% |         9.6% | 78.4 | 70.6 | 76.7 |      2.0 h, M4 |
| B   | Base, 52.3M  |        549,998 |      5 |       70.7% |        10.0% | 79.5 | 71.3 | 77.7 | 36 min, 2× T4 |
| C   | Base, 52.3M  |      7,818,645 |      5 |       80.7% |        17.1% | 84.8 | 82.3 | 84.3 |  5.2 h, 2× T4 |
| C10 | Base, 52.3M  |      7,818,645 |     10 |       81.7% |        18.4% | 85.1 | 83.4 | 84.8 | 10.3 h, 2× T4 |

<details>
<summary>Exact match of every rewriter run by error type</summary>

| Error type             |               A |             A10 |               B |               C |             C10 |
| ---------------------- | --------------: | --------------: | --------------: | --------------: | --------------: |
| Agreement              |           79.9% |           82.5% |           84.9% |           89.4% |           89.7% |
| Missing auxiliary verb |           65.5% |           67.2% |           67.7% |           72.1% |           73.8% |
| Case marker            |           76.2% |           78.8% |           79.2% |           92.5% |           93.6% |
| Homophone              |           87.4% |           89.7% |           91.3% |           96.7% |           97.2% |
| Missing main verb      |           29.3% |           31.5% |           33.3% |           47.9% |           49.7% |
| Several errors         |           30.5% |           34.4% |           32.2% |           45.4% |           48.2% |
| No error               |           91.9% |           90.4% |           90.1% |           83.0% |           81.6% |
| Punctuation            |           73.0% |           73.3% |           75.0% |           81.2% |           82.6% |
| Word order             |           65.2% |           69.5% |           72.5% |           89.7% |           90.3% |
| Spelling               |           53.2% |           62.2% |           64.1% |           93.2% |           94.6% |
| Verb inflection        |           82.0% |           85.4% |           87.9% |           97.2% |           97.7% |
| **All**          | **66.7%** | **69.5%** | **70.7%** | **80.7%** | **81.7%** |

</details>

### Out of the box, the taggers are precise but conservative

| System                      | Parameters | Exact match (95% interval) | False alarms |    P |    R | F0.5 (95% interval) |
| --------------------------- | ---------: | -------------------------: | -----------: | ---: | ---: | ------------------: |
| Rewriter (C10)              |      52.3M |         81.7% (81.2–82.2) |        18.4% | 85.1 | 83.4 |   84.8 (84.3–85.3) |
| NepBERTa tagger, as trained |     112.7M |         76.0% (75.4–76.6) |         7.4% | 86.0 | 80.0 |   84.8 (84.3–85.2) |
| MuRIL tagger, as trained    |     108.2M |         67.9% (67.3–68.5) |         8.1% | 85.2 | 72.0 |   82.2 (81.7–82.6) |

| Comparison                  | Only the first right | Only the second right | Exact match difference, points | McNemar z | F0.5 difference (95% interval) |
| --------------------------- | -------------------: | --------------------: | -----------------------------: | --------: | -----------------------------: |
| NepBERTa vs MuRIL tagger    |                2,353 |                   561 |                           +8.1 |      33.2 |            +2.6 (+2.2 to +2.9) |
| Rewriter vs NepBERTa tagger |                2,294 |                 1,043 |                           +5.7 |      21.6 |            0.0 (−0.4 to +0.5) |
| Rewriter vs MuRIL tagger    |                3,829 |                   786 |                          +13.8 |      44.8 |            +2.6 (+2.1 to +3.1) |

The NepBERTa tagger matches the rewriter's F0.5 (difference 0.0, interval −0.4 to +0.5), with slightly higher precision and lower recall, and a third of its false alarms. But it gets 5.7 points fewer sentences exactly right. Two questions follow: how much of this gap comes from the thresholds, and how much from what the tagger can express at all.

### Choosing the thresholds on validation closes most of the gap

The tagger's four settings were searched on the validation set: `keep_bias` from −0.2 to 1.0 in steps of 0.1; a first-pass `min_error_prob` of 0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9 or 0.95; for later passes either the same value or a stricter one of 0.9 to 0.999; and one to five passes. That makes 689 settings, each scored after every pass: 3,445 tagger systems, and the same number of gates. To make this cheap, the model is run once per distinct sentence and its per-word probabilities are cached; every setting is then simple arithmetic.

![Edit precision against recall for every tagger and gate setting tried on the 11,000 validation pairs](images/validation-settings.svg)

*Every setting tried, on the 11,000 validation pairs. Each dot is one setting; the few settings that change no sentence at all are left out. Ringed points are the four settings chosen: the best exact match and the best F0.5, for the tagger alone and for the gate. Their test scores are below.*

| System                                    | Settings                | Exact match | False alarms |    P |    R | F0.5 | Exact match vs rewriter | F0.5 vs rewriter (95% interval) |
| ----------------------------------------- | ----------------------- | ----------: | -----------: | ---: | ---: | ---: | ----------------------: | ------------------------------: |
| Rewriter (C10)                            | greedy decoding         |       81.7% |        18.4% | 85.1 | 83.4 | 84.8 |                         |                                 |
| NepBERTa tagger, as trained               | 0.5 / 0.7 / 0.7 / 5     |       76.0% |         7.4% | 86.0 | 80.0 | 84.8 |          −5.7 (z 21.6) |             0.0 (−0.5 to +0.4) |
| NepBERTa tagger, settings for exact match | −0.1 / 0.3 / 0.995 / 3 |       80.8% |        14.6% | 84.4 | 82.7 | 84.1 |           −0.9 (z 4.1) |          −0.7 (−1.1 to −0.3) |
| NepBERTa tagger, settings for F0.5        | 0.6 / 0.8 / 0.99 / 3    |       76.8% |         5.5% | 91.0 | 77.6 | 87.9 |          −4.9 (z 20.1) |             +3.1 (+2.7 to +3.5) |
| Gated rewriter, settings for exact match  | −0.2 / 0               |       81.9% |        11.1% | 86.0 | 83.0 | 85.4 |            +0.2 (z 2.9) |             +0.6 (+0.5 to +0.7) |
| Gated rewriter, settings for F0.5         | 0.8 / 0.8               |       74.8% |         3.8% | 92.9 | 75.3 | 88.7 |          −6.9 (z 33.0) |             +3.9 (+3.6 to +4.2) |

*Settings read as `keep_bias` / first-pass threshold / later-pass threshold / passes. The gate always runs one pass.*

Chosen for exact match, the tagger reaches 80.8%, 0.9 points below the rewriter (z = 4.1): the gap of 5.7 points mostly came from the decision settings. Chosen for F0.5, it reaches 87.9 with 91.0 precision and changes only 5.5% of correct sentences: +3.1 points of F0.5 above the rewriter, with an interval of +2.7 to +3.5. The rewriter has no comparable threshold in this study, which is part of why the tagger can trade recall for precision and the rewriter cannot.

### Gating the rewriter blocks 39.7% of its false alarms

| On the 22,000 test sentences                | Gate for exact match | Gate for F0.5 |
| ------------------------------------------- | -------------------: | ------------: |
| Settings: `keep_bias` / threshold         |            −0.2 / 0 |     0.8 / 0.8 |
| Sentences sent to the rewriter              |                90.9% |         73.5% |
| …of the 20,000 with an error               |                98.3% |         80.4% |
| …of the 2,000 already correct              |                16.7% |          4.4% |
| Sentences with an error held back           |                  334 |         3,920 |
| …that the rewriter alone would have fixed  |                   99 |         1,805 |
| False alarms blocked, of the rewriter's 368 |                  146 |           292 |
| Exact match                                 |                81.9% |         74.8% |
| False alarms                                |                11.1% |          3.8% |

Chosen for exact match, the gate passes 98.3% of the sentences with an error and 16.7% of the correct ones. It blocks 146 of the rewriter's 368 false alarms and loses 99 corrections the rewriter would have made. These are two separate groups of sentences. On a sentence with an error, the gate either passes on the rewriter's correction or returns the sentence unchanged, so it can never be right where the rewriter is wrong. All 146 sentences that only the gate gets right are therefore already correct, and all 99 that only the rewriter gets right contain an error.

The gate trades some corrections for precision, and its overall difference from the rewriter is the net of that trade, which is small: +0.2 points of exact match (z = 2.9) and +0.6 of F0.5 (+0.5 to +0.7). These tests cover only the choice of test sentences, and each model was trained once, so they are read as no loss from gating rather than as a gain. Chosen for F0.5, the gate is the most precise system here, at 92.9 precision and 3.8% false alarms, but holds back 3,920 sentences with errors.

On this test set the gate saves little computation, because 90.9% of the sentences reach the rewriter. In ordinary text most sentences are correct, so the gate would skip most of the rewriter's work; that has not been measured.

### Results by error type

![Exact match by error type for the rewriter, the tagger and the gated rewriter](images/results-by-error-type.svg)

*Exact match on the 2,000 test pairs of each type, sorted by how far the tagger (settings for exact match) is ahead of the rewriter. "Expressible" is the share of the type's test pairs whose every edit is among the 5,000 tags.*

| Error type             | Expressible by the tags |  Rewriter (C10) | NepBERTa tagger, as trained | NepBERTa tagger, settings for exact match | Gated rewriter, settings for exact match | MuRIL tagger, as trained |
| ---------------------- | ----------------------: | --------------: | --------------------------: | ----------------------------------------: | ---------------------------------------: | -----------------------: |
| Missing auxiliary verb |                  100.0% |           73.8% |                       72.2% |                           **80.6%** |                                    73.8% |                    67.2% |
| Missing main verb      |                   93.1% |           49.7% |                       44.0% |                           **54.5%** |                                    49.3% |                    33.6% |
| No error               |                  100.0% |           81.6% |             **92.6%** |                                     85.5% |                                    88.9% |                    91.9% |
| Punctuation            |                   99.8% |           82.6% |                       79.7% |                           **85.4%** |                                    82.4% |                    78.4% |
| Case marker            |                  100.0% |           93.6% |                       90.0% |                           **95.5%** |                                    93.4% |                    89.1% |
| Homophone              |                  100.0% |           97.2% |                       91.2% |                           **97.4%** |                                    97.0% |                    87.2% |
| Spelling               |                   99.6% | **94.6%** |                       87.2% |                                     94.1% |                                    93.1% |                    84.5% |
| Verb inflection        |                   99.8% | **97.7%** |                       90.9% |                                     96.8% |                                    97.1% |                    87.8% |
| Agreement              |                   97.9% | **89.7%** |                       81.1% |                                     87.7% |                                    88.5% |                    63.7% |
| Several errors         |                   84.5% | **48.2%** |                       48.0% |                                     43.7% |                                    48.1% |                    35.6% |
| Word order             |                   80.4% | **90.3%** |                       59.5% |                                     67.5% |                                    89.8% |                    27.8% |

*Bold: the highest exact match of the five systems in each row.*

The tagger is ahead on the types its tags express completely, such as case markers, and far behind on word order, where only 80.4% of the test pairs are expressible. A missing main verb remains the hardest error for every system: the reference verb is one of many plausible ones, and a different but valid verb counts as wrong.

### Cost

| System          | Parameters | Pretrained        |    Training time | Speed on one T4, batches of 256 | One sentence at a time |
| --------------- | ---------: | ----------------- | ---------------: | ------------------------------: | ---------------------: |
| Rewriter (C10)  |      52.3M | No                | 10.3 h on 2× T4 |                    not measured |           not measured |
| NepBERTa tagger |     112.7M | Yes, Nepali only  |  2.9 h on 2× T4 |               1,163 sentences/s |                26.2 ms |
| MuRIL tagger    |     108.2M | Yes, multilingual |  3.2 h on 2× T4 |               1,004 sentences/s |                28.2 ms |

Training times are for two epochs of each tagger and ten of the rewriter. The taggers' speed is from the training notebooks; the rewriter's has not been measured on the same hardware, so there is no speed comparison yet.

## Where the remaining gap comes from

### The 5,000 tags cannot express moved content words

Every word-order test pair moves a word. When the moved word is a less common one, the `$APPEND_` tag needed to put it back is not among the 5,000, and the tagger cannot produce the correction. That is the case for 393 of the 2,000 word-order test pairs: the NepBERTa tagger as trained gets 0.0% of them right, and the rewriter 81.4%. On the other word-order pairs the tagger as trained scores 74.1%, and 83.9% with settings for exact match, against the rewriter's 92.5%.

The same split explains the whole exact-match gap. The chart divides the test pairs by what the tags can express, and shows how many points of the gap between the rewriter and the tagger each group contributes; positive values favour the rewriter.

![How many points of the exact-match gap between the rewriter and the NepBERTa tagger each group of test pairs contributes](images/gap-decomposition.svg)

With thresholds chosen for exact match, the tagger is ahead of the rewriter on the 18,378 pairs it can fix in one pass (−1.40 points) and on correct sentences (−0.35). The whole remaining gap comes from the 903 pairs the tags cannot express (+2.07) and the 719 that need several passes (+0.62). A larger tag vocabulary would help little: every tag left out is used at most 38 times in training. Giving those sentences to the rewriter, as the gate does, is the more direct fix.

### Extra passes hurt until later passes were made stricter

![Best validation exact match of the tagger by number of passes](images/passes.svg)

*Best validation exact match over all settings with a given number of passes. With the same threshold on every pass it falls from 79.5% after one pass to 78.3% or below; with a stricter threshold after pass 1 it rises to 81.2% at three passes.*

With the same threshold on every pass, one pass is best. On the test set, the tagger as trained scores 76.9% after one pass and 76.0% after five: later passes fix 626 sentences (408 with several errors and 218 word-order pairs) but break 815 that the first pass had corrected exactly. Of those 815, 632 now differ from the reference in a single word, and in 476 of those the tagger's word is the more frequent of the two in the cleaned corpus.

The likely cause is the data rather than the model. Each training pair has one synthetic error, and every other word is tagged `$KEEP`, even where the original news sentence itself contains a misspelling. Once the first pass has fixed the synthetic error, a second pass sometimes "corrects" a real misspelling that the reference keeps, and is marked wrong. A stricter threshold from pass 2 on (0.99 or more, against 0.3 to 0.8 on pass 1) lets later passes act only when the detector is nearly certain, which keeps their gains on multi-error and word-order pairs.

### The references contain real errors

This also affects every system's false alarms. The "correct" sentences are unedited news text, so some contain misspellings, and a system that fixes them is scored as wrong. Some of the rewriter's false alarms are likely of this kind; how many has not been measured. The scores here are therefore lower bounds on how often outputs are acceptable, and a test set with human-checked references would change them.

### Training longer is not the explanation

The taggers trained for two epochs and the rewriter for ten. For the NepBERTa tagger, the second epoch added +1.0 points of exact match at its trained settings (75.0% to 76.0%), while choosing the settings on validation added +4.7. More epochs would likely help a little, but the gap was mostly in how the tagger's predictions are turned into edits.

### NepBERTa beat MuRIL by 8.1 points with the same recipe

The two taggers differ only in the encoder, yet NepBERTa's is ahead on every one of the 11 categories, with the largest differences on word order and agreement. The cause has not been tested. Two plausible reasons: NepBERTa was pretrained on Nepali news, the same domain as this data, while MuRIL spreads its capacity over many languages; and NepBERTa's vocabulary was built for Nepali, so it splits Nepali words into fewer, more meaningful subwords. The MuRIL tagger was also not re-tuned on validation, so the comparison uses both models' trained settings.

## What these results do not show

- **Real errors.** Every test error was made by the same rules as the training data. Performance on errors that people make is not measured, and is likely lower.
- **Alternative corrections.** Each test sentence has one reference, so a different but valid correction, such as another plausible verb, counts as wrong.
- **Run-to-run variation.** Each system was trained once, with one seed. The intervals cover the choice of test sentences, not training randomness, so small differences such as the gate's +0.2 points of exact match should be confirmed with more seeds.
- **An untouched test set for two design choices.** The gate and the stricter threshold for later passes were designed after looking at test results. Scoring the final systems once on a fresh sample from the 386,195 test pairs not yet scored would confirm them without any retraining.
- **A fair precision knob for the rewriter.** The tagger's thresholds let it trade recall for precision. The rewriter was used with greedy decoding and no confidence threshold; giving it one would make the F0.5 comparison fairer.
- **Other gaps.** The MuRIL tagger was not re-tuned on validation, and the rewriter's speed was not measured.
- **A natural mix of errors.** The test set has 2,000 sentences of each category, which is not how often each error occurs in real writing.
- **Standard scorers.** The word-level scorer is not M2 or ERRANT.

## Next steps

- **Pretrained sequence-to-sequence models:** fine-tuning mT5 and mBART-50, both pretrained on data that includes Nepali, on the same training pairs, and scoring them on the same 22,000 test pairs. Comparing them with the rewriter trained from scratch would separate the effect of pretraining from the effect of rewriting versus tagging.
- **Prompted LLMs:** correcting a fixed sample of the test sentences, the same number from each category, with multilingual LLMs prompted with no examples and with a few, without any training. They would be scored with the same scorer, including how many correct sentences they change. Because an LLM may give a valid correction that differs from the reference, a sample of their outputs would also be checked by hand.
- **A small test set of real errors:** 150 to 200 sentences with errors from real Nepali writing, plus 50 to 100 correct ones, corrected under a written guideline, with a second annotator on a subset to measure agreement. It would be used only for testing.
- **Better gates:** gating on the detection layer alone, which also flags errors the tags cannot express, and letting the tagger fix confident simple cases itself so that only hard sentences reach the rewriter.
- **Beam search and a confidence threshold for the rewriter**, and several training seeds for the key comparisons.

## References

- Aryal, S. and Jaiswal, A. (2024). BERT-based Nepali grammatical error detection and correction leveraging a new corpus. IEEE. [IEEE Xplore](https://ieeexplore.ieee.org/document/10896043).
- Bryant, C., Felice, M. and Briscoe, T. (2017). Automatic annotation and evaluation of error types for grammatical error correction. *Proceedings of ACL 2017.*
- Chen, M., Ge, T., Zhang, X., Wei, F. and Zhou, M. (2020). Improving the efficiency of grammatical error correction with erroneous span detection and correction. *Proceedings of EMNLP 2020*, 7162–7169.
- Dahlmeier, D. and Ng, H. T. (2012). Better evaluation for grammatical error correction. *Proceedings of NAACL-HLT 2012.*
- Khanuja, S. et al. (2021). MuRIL: Multilingual representations for Indian languages. arXiv:2103.10730.
- Kudo, T. and Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *Proceedings of EMNLP 2018: System Demonstrations.*
- Lamsal, R. (2020). A large scale Nepali text corpus. IEEE DataPort. [doi:10.21227/jxrd-d245](https://dx.doi.org/10.21227/jxrd-d245).
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Omelianchuk, K., Atrasevych, V., Chernodub, A. and Skurzhanskyi, O. (2020). GECToR: Grammatical error correction, tag, not rewrite. *Proceedings of the 15th Workshop on Innovative Use of NLP for Building Educational Applications (BEA).*
- Timilsina, S., Gautam, M. and Bhattarai, B. (2022). NepBERTa: Nepali language model trained in a large corpus. *Proceedings of AACL-IJCNLP 2022*, 273–284.
- Vaswani, A. et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems 30.*
- Yuan, Z., Taslimipoor, S., Davis, C. and Bryant, C. (2021). Multi-class grammatical error detection for correction: A tale of two systems. *Proceedings of EMNLP 2021*, 8722–8736.
