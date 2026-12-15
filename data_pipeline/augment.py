import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from grammar.lexicon import Lexicon
from rules.agreement import agreement
from rules.case_marker import case_marker
from rules.homophone import homophones
from rules.missing_pronoun import pronouns_missing
from rules.missing_verb import verb_missing
from rules.multi_error import multi_error
from rules.punctuation import punctuation
from rules.sentence_structure import sentence_structure
from rules.spelling import spelling
from rules.verb_inflection import verb_inflections
from sentence import Sentence

RULES = {
    "verb_inflections": verb_inflections,
    "homophones_error": homophones,
    "punctuation_error": punctuation,
    "sentence_structure_error": sentence_structure,
    "pronouns_missing": pronouns_missing,
    "verb_missing": verb_missing,
    "spelling_error": spelling,
    "case_marker_error": case_marker,
    "agreement_error": agreement,
}


def main():
    parser = argparse.ArgumentParser(description="Generate (erroneous, correct) Nepali sentence pairs for GEC.")
    parser.add_argument("sentences", help="one sentence per line, e.g. data/processed/filtered_sentences.txt")
    parser.add_argument("output_dir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="only process the first N sentences")
    parser.add_argument("--only", help="comma-separated rule names to run")
    parser.add_argument("--multi-error-fraction", type=float, default=0.10,
                        help="share of sentences that also get a 2-3 error version")
    parser.add_argument("--no-error-fraction", type=float, default=0.10,
                        help="share of sentences also written as unchanged pairs")
    parser.add_argument("--resources", default=str(Path(__file__).resolve().parent),
                        help="folder with modified_possible_tags, homophones_dict, suffix, verb_lemma.csv")
    args = parser.parse_args()

    rules = dict(RULES)
    if args.only:
        rules = {name: rules[name] for name in args.only.split(",")}
    rngs = {name: random.Random(f"{args.seed}:{name}") for name in [*rules, "multi_error", "no_error"]}

    start = time.time()
    print("Loading resources and counting word frequencies...", flush=True)
    lex = Lexicon.load(args.resources, args.sentences)
    print(f"  done in {time.time() - start:.0f}s "
          f"({len(lex.pos):,} tagged words, {len(lex.vocab):,} distinct corpus words)", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {}
    stats = defaultdict(Counter)

    def write(file_key, subtype, error, correct):
        if file_key not in writers:
            writers[file_key] = open(out_dir / f"{file_key}.txt", "w", encoding="utf-8")
        writers[file_key].write(f"{error}\n{correct}\n")
        stats[file_key][subtype] += 1

    n = 0
    with open(args.sentences, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if args.limit and n > args.limit:
                n -= 1
                break
            sent = Sentence(line.rstrip("\n"))
            if not sent.words:
                continue
            for name, rule in rules.items():
                for file_key, subtype, error in rule(sent, lex, rngs[name]):
                    if error != sent.text:
                        write(file_key, subtype, error, sent.text)
            if not args.only and rngs["multi_error"].random() < args.multi_error_fraction:
                for file_key, subtype, error in multi_error(sent, lex, rngs["multi_error"], rules):
                    write(file_key, subtype, error, sent.text)
            if not args.only and rngs["no_error"].random() < args.no_error_fraction:
                write("no_error", "unchanged", sent.text, sent.text)
            if n % 250_000 == 0:
                total = sum(sum(c.values()) for c in stats.values())
                print(f"  {n:>9,} sentences, {total:>11,} pairs ({time.time() - start:,.0f}s)", flush=True)

    for handle in writers.values():
        handle.close()

    summary = {
        "seed": args.seed,
        "input": args.sentences,
        "sentences": n,
        "seconds": round(time.time() - start, 1),
        "pairs_total": sum(sum(c.values()) for c in stats.values()),
        "files": {key: {"pairs": sum(c.values()), "subtypes": dict(c.most_common())}
                  for key, c in sorted(stats.items())},
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{n:,} sentences → {summary['pairs_total']:,} pairs in {summary['seconds']:.0f}s")
    for key, info in summary["files"].items():
        subtypes = ", ".join(f"{k} {v:,}" for k, v in info["subtypes"].items())
        print(f"  {key:<26} {info['pairs']:>10,}   ({subtypes})")
    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
