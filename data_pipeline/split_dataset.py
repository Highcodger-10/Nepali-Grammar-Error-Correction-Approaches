import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

SPLITS = ("train", "valid", "test")


def split_of(correct_sentence, valid_share, test_share, seed):
    digest = hashlib.blake2b(f"{seed}:{correct_sentence}".encode("utf-8"), digest_size=8).digest()
    x = int.from_bytes(digest, "big") / 2**64
    if x < test_share:
        return "test"
    if x < test_share + valid_share:
        return "valid"
    return "train"


def read_pairs(path):
    with open(path, encoding="utf-8") as f:
        while True:
            error = f.readline()
            if not error:
                return
            yield error.rstrip("\n"), f.readline().rstrip("\n")


def main():
    parser = argparse.ArgumentParser(description="Split the generated error pairs into train/valid/test, one folder per error type.")
    parser.add_argument("augmented_dir", help="output folder of augment.py")
    parser.add_argument("output_dir")
    parser.add_argument("--exclude", default="pronouns_missing",
                        help="comma-separated error types to leave out (default: pronouns_missing)")
    parser.add_argument("--valid", type=float, default=0.05, help="share of sentences for validation")
    parser.add_argument("--test", type=float, default=0.05, help="share of sentences for test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    excluded = set(filter(None, args.exclude.split(",")))
    files = sorted(p for p in Path(args.augmented_dir).glob("*.txt") if p.stem not in excluded)
    out_root = Path(args.output_dir)
    stats = {"seed": args.seed, "shares": {"train": round(1 - args.valid - args.test, 4),
                                            "valid": args.valid, "test": args.test},
             "excluded": sorted(excluded), "error_types": {}}

    for path in files:
        splits = {name: [] for name in SPLITS}
        seen, duplicates = set(), 0
        for pair in read_pairs(path):
            if pair in seen:
                duplicates += 1
                continue
            seen.add(pair)
            splits[split_of(pair[1], args.valid, args.test, args.seed)].append(pair)
        del seen

        out_dir = out_root / path.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, pairs in splits.items():
            random.Random(f"{args.seed}:{path.stem}:{name}").shuffle(pairs)
            with open(out_dir / f"{name}.txt", "w", encoding="utf-8") as out:
                for error, correct in pairs:
                    out.write(f"{error}\n{correct}\n")

        counts = {name: len(pairs) for name, pairs in splits.items()}
        stats["error_types"][path.stem] = {**counts, "duplicates_dropped": duplicates}
        print(f"  {path.stem:<26} train {counts['train']:>10,}  valid {counts['valid']:>8,}  "
              f"test {counts['test']:>8,}  (duplicates dropped: {duplicates:,})", flush=True)

    totals = {name: sum(t[name] for t in stats["error_types"].values()) for name in SPLITS}
    stats["totals"] = totals
    (out_root / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  {'TOTAL':<26} train {totals['train']:>10,}  valid {totals['valid']:>8,}  test {totals['test']:>8,}")
    print(f"Wrote {out_root}")


if __name__ == "__main__":
    sys.exit(main())
