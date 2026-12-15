import argparse
import re
import sys
import time
from collections import Counter

SENTENCE_PATTERN = re.compile(r"[ऀ-ॿ](?:(?![.]{3})[^\n])*?[।!?]")

ENGLISH_CHARS = re.compile(r"[a-zA-Z]")
NUMBERED_ITEM = re.compile(r"^[0-9०-९]+\.(?![0-9०-९])")
JUNK_SYMBOLS = re.compile(r"&|#|@|:-|-:")

NEPALI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")

MIN_WORDS, MAX_WORDS = 3, 20

STARTS_WITH_DIGIT = re.compile(r"^[0-9०-९]")
MAX_WORDS_IF_STARTS_WITH_DIGIT = 3


def count_words(sentence):
    return sum(1 for token in sentence.split() if any(ch.isalnum() for ch in token))


def rejection_reason(sentence):
    if ENGLISH_CHARS.search(sentence) or "..." in sentence:
        return "english_chars_or_ellipsis"
    if NUMBERED_ITEM.match(sentence):
        return "numbered_list_item"
    if JUNK_SYMBOLS.search(sentence):
        return "junk_symbols"
    num_words = len(sentence.split())
    if num_words < MIN_WORDS or num_words > MAX_WORDS:
        return "length_outside_3_to_20_words"
    if STARTS_WITH_DIGIT.match(sentence) and count_words(sentence) <= MAX_WORDS_IF_STARTS_WITH_DIGIT:
        return "number_start_up_to_3_words"
    if any(sentence.count(q) % 2 == 1 for q in ("'", '"', "“", "”", "’", "‘")):
        return "odd_quote_count"
    if (sentence.count("(") != sentence.count(")")
            or sentence.count("[") != sentence.count("]")
            or sentence.count("{") != sentence.count("}")):
        return "unbalanced_brackets"
    return None


def extract_unique_sentences(input_path):
    sentences = set()
    start = time.time()
    with open(input_path, "r", encoding="utf-8") as corpus:
        for line_no, line in enumerate(corpus, 1):
            sentences.update(SENTENCE_PATTERN.findall(line))
            if line_no % 250_000 == 0:
                print(f"  {line_no:>9,} lines read, {len(sentences):>10,} unique "
                      f"sentences so far ({time.time() - start:,.0f}s)", flush=True)
    return sentences


def main():
    parser = argparse.ArgumentParser(description="Extract clean Nepali sentences from the raw news corpus.")
    parser.add_argument("input", help="raw corpus, e.g. data/raw/compiled.txt")
    parser.add_argument("output", help="where to write the filtered sentences")
    args = parser.parse_args()

    print(f"Reading {args.input}", flush=True)
    sentences = extract_unique_sentences(args.input)
    print(f"Number of sentences before preprocessing: {len(sentences):,}")

    dropped = Counter()
    kept = []
    for sentence in sentences:
        reason = rejection_reason(sentence)
        if reason:
            dropped[reason] += 1
        else:
            kept.append(sentence.translate(NEPALI_DIGITS).strip())
    kept.sort()

    with open(args.output, "w", encoding="utf-8") as out:
        for sentence in kept:
            out.write(sentence + "\n")

    print(f"Number of sentences after preprocessing:  {len(kept):,}")
    print(f"  (distinct after digit conversion: {len(set(kept)):,})")
    print("Dropped, by first failing rule:")
    for reason, count in dropped.most_common():
        print(f"  {reason:<32} {count:>10,}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    sys.exit(main())
