import argparse
import collections
import json
import multiprocessing as mp
import time
from pathlib import Path

from tags import KEEP, START, align, detokenize, make_chooser, tag_passes, tokenize

SPLITS = ["train", "valid", "test"]
CHUNK = 2000
_choose = None


# to read the already existing pair of error and correct sentences.
def read_pairs(path, step=1, limit=None):
    with open(path, encoding="utf-8") as f:
        n = 0
        while True:
            err, cor = f.readline(), f.readline()
            if not cor:
                return
            if n % step == 0:
                yield n, err.rstrip("\n"), cor.rstrip("\n")
            n += 1
            if limit is not None and n >= limit:
                return


# to split the items into batches of a given size. 
def batches(items, size):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


# to run in parallel using a multiprocessing pull for the batches
def run(pool, fn, items, workers):
    for window in batches(batches(items, CHUNK), workers * 4):
        yield from pool.imap(fn, window)


# to count the number of candidates for replacement tags in the pair.
def count_candidates(pairs):
    counts = collections.Counter()

    def choose(candidates):
        counts.update(candidates)
        return candidates[0]

    for _, err, cor in pairs:
        align(tokenize(err), tokenize(cor), choose)
    return counts


# to initialize the worker with the counts of candidates for the replacement tags. 
def init_worker(counts):
    global _choose
    _choose = make_chooser(counts)


# to convert the pairs into a tokenized format with tags and collect stats about the conversion process.
def convert(pairs):
    first, more = [], []
    stats, tag_counts = collections.Counter(), collections.Counter()
    for index, err, cor in pairs:
        tgt = tokenize(cor)
        examples, reached = tag_passes(tokenize(err), tgt, _choose)
        stats["pairs"] += 1
        stats["changed"] += err != cor
        stats["failed"] += not reached
        stats["not_lossless"] += detokenize(tgt) != cor
        stats[f"passes_{len(examples)}"] += 1
        for k, (tokens, tags) in enumerate(examples):
            lines = f"{START} {' '.join(tokens)}\n{' '.join(tags)}\n"
            if k == 0:
                first.append(lines)
            else:
                more.append(f"#{index} {k + 1}\n{lines}")
            tag_counts.update(tags)
            stats["examples"] += 1
    return "".join(first), "".join(more), stats, tag_counts


def read_examples(path):
    with open(path, encoding="utf-8") as f:
        index = None
        for line in f:
            if line.startswith("#"):
                index = int(line[1:].split()[0])
            elif not line.startswith(START):
                yield index, line.split()
                index = None


def coverage(out, types, vocab):
    report = {}
    for t in types:
        report[t] = {}
        for split in SPLITS:
            pair_ok = [all(tag in vocab for tag in tags) for _, tags in read_examples(out / t / f"{split}.txt")]
            tags_total = tags_in = 0
            for _, tags in read_examples(out / t / f"{split}.txt"):
                tags_total += sum(tag != KEEP for tag in tags)
                tags_in += sum(tag != KEEP and tag in vocab for tag in tags)
            for index, tags in read_examples(out / t / f"{split}.more_passes.txt"):
                tags_total += sum(tag != KEEP for tag in tags)
                tags_in += sum(tag != KEEP and tag in vocab for tag in tags)
                if not all(tag in vocab for tag in tags):
                    pair_ok[index] = False
            report[t][split] = {
                "pairs_covered": sum(pair_ok) / max(len(pair_ok), 1),
                "edit_tags_covered": tags_in / max(tags_total, 1),
            }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits"))
    parser.add_argument("--out", type=Path, default=Path("data/processed/tagged"))
    parser.add_argument("--vocab", type=int, default=5000)
    parser.add_argument("--sample-step", type=int, default=10)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--limit", type=int, default=None, help="pairs per file, for a quick test")
    args = parser.parse_args()

    types = sorted(p.name for p in args.splits.iterdir() if p.is_dir())
    started = time.time()
    with mp.Pool(args.workers) as pool:
        candidates = collections.Counter()
        for t in types:
            pairs = read_pairs(args.splits / t / "train.txt", args.sample_step, args.limit)
            for counts in run(pool, count_candidates, pairs, args.workers):
                candidates.update(counts)
    print(f"counted replacement candidates in {time.time() - started:.0f}s", flush=True)

    stats = {t: {} for t in types}
    train_tags = collections.Counter()
    with mp.Pool(args.workers, initializer=init_worker, initargs=(candidates,)) as pool:
        for split in SPLITS:
            for t in types:
                (args.out / t).mkdir(parents=True, exist_ok=True)
                split_stats = collections.Counter()
                with open(args.out / t / f"{split}.txt", "w", encoding="utf-8") as f_first, open(
                    args.out / t / f"{split}.more_passes.txt", "w", encoding="utf-8"
                ) as f_more:
                    pairs = read_pairs(args.splits / t / f"{split}.txt", limit=args.limit)
                    for first, more, s, tag_counts in run(pool, convert, pairs, args.workers):
                        f_first.write(first)
                        f_more.write(more)
                        split_stats.update(s)
                        if split == "train":
                            train_tags.update(tag_counts)
                stats[t][split] = dict(split_stats)
                print(f"{split:5} {t:26} {split_stats['pairs']:>9} pairs  {time.time() - started:6.0f}s", flush=True)

    vocab = [tag for tag, _ in train_tags.most_common(args.vocab)]
    (args.out / "labels.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    with open(args.out / "tag_counts.tsv", "w", encoding="utf-8") as f:
        for tag, n in train_tags.most_common():
            f.write(f"{tag}\t{n}\n")
    report = {
        "vocab_size": len(vocab),
        "distinct_train_tags": len(train_tags),
        "sample_step": args.sample_step,
        "limit": args.limit,
        "seconds": round(time.time() - started),
        "per_type": stats,
        "coverage": coverage(args.out, types, set(vocab)),
        "top_tags": train_tags.most_common(60),
    }
    (args.out / "stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print_summary(report)


def print_summary(report):
    print(f"\n{report['distinct_train_tags']} distinct tags in train; vocabulary = top {report['vocab_size']}")
    print(f"{'type':26} {'pairs':>9} {'>1 pass':>8} {'failed':>7} {'covered':>8} {'valid cov':>9}")
    for t, splits in report["per_type"].items():
        s = splits["train"]
        multi = s["pairs"] - s.get("passes_1", 0)
        cov = report["coverage"][t]
        print(
            f"{t:26} {s['pairs']:>9} {100 * multi / s['pairs']:7.1f}% {s['failed']:>7}"
            f" {100 * cov['train']['pairs_covered']:7.1f}% {100 * cov['valid']['pairs_covered']:8.1f}%"
        )


if __name__ == "__main__":
    main()
