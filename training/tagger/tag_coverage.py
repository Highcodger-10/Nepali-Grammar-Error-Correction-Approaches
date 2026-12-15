import collections
import difflib
import json
import sys
from pathlib import Path

SPLITS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/processed/splits")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_suffix(".json")
TRAIN_STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 10
VALID_PER_TYPE = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
KS = [500, 1000, 5000, 10000, 50000]
SCHEMES = ["literal", "suffix", "substr"]


def read_pairs(path, step=1, limit=None):
    with open(path, encoding="utf-8") as f:
        n = 0
        while True:
            err = f.readline()
            cor = f.readline()
            if not cor:
                return
            if n % step == 0:
                yield err.rstrip("\n"), cor.rstrip("\n")
                if limit is not None and n // step + 1 >= limit:
                    return
            n += 1


def suffix_tag(src, tgt):
    p = 0
    while p < min(len(src), len(tgt)) and src[p] == tgt[p]:
        p += 1
    if p == 0:
        return None
    return f"SUF_{src[p:]}_{tgt[p:]}"


def apply_suffix(src, tag):
    _, old, new = tag.split("_", 2)
    if not src.endswith(old) or len(src) == len(old):
        return None
    return src[: len(src) - len(old)] + new


def substr_tag(src, tgt):
    p = 0
    while p < min(len(src), len(tgt)) and src[p] == tgt[p]:
        p += 1
    s = 0
    while s < min(len(src), len(tgt)) - p and src[-1 - s] == tgt[-1 - s]:
        s += 1
    a0, a1 = p, len(src) - s
    b0, b1 = p, len(tgt) - s
    while True:
        old = src[a0:a1]
        if old and src.count(old) == 1:
            return f"SUB_{old}_{tgt[b0:b1]}"
        if a0 > 0:
            a0 -= 1
            b0 -= 1
        elif a1 < len(src):
            a1 += 1
            b1 += 1
        else:
            return None


def apply_substr(src, tag):
    _, old, new = tag.split("_", 2)
    if src.count(old) != 1:
        return None
    return src.replace(old, new)


def replace_tag(src, tgt, scheme):
    if scheme == "suffix":
        t = suffix_tag(src, tgt)
        if t and "_" not in src and "_" not in tgt and apply_suffix(src, t) == tgt:
            return t
    elif scheme == "substr":
        t = substr_tag(src, tgt)
        if t and "_" not in src and "_" not in tgt and apply_substr(src, t) == tgt:
            return t
    return f"REPLACE_{tgt}"


PUNCT = set("।॥?!,;:'\"’”‘“()[]{}.")


def tokenize(sentence):
    tokens = []
    for word in sentence.split():
        lead, trail = [], []
        while word and word[0] in PUNCT:
            lead.append(word[0] + "@@")
            word = word[1:]
        while word and word[-1] in PUNCT:
            trail.insert(0, "@@" + word[-1])
            word = word[:-1]
        if not word:
            if trail:
                trail[0] = trail[0][2:]
            elif lead:
                lead[-1] = lead[-1][:-2]
        tokens += lead + ([word] if word else []) + trail
    return tokens


def detokenize(tokens):
    return " ".join(tokens).replace(" @@", "").replace("@@ ", "")


def tags_for(err, cor, scheme):
    src, tgt = tokenize(err), tokenize(cor)
    slots = [[] for _ in range(len(src) + 1)]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, src, tgt, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "delete":
            for i in range(i1, i2):
                slots[i + 1].append("DELETE")
        elif op == "insert":
            for j in range(j1, j2):
                slots[i1].append(f"APPEND_{tgt[j]}")
        else:
            n, m = i2 - i1, j2 - j1
            for k in range(min(n, m)):
                slots[i1 + k + 1].append(replace_tag(src[i1 + k], tgt[j1 + k], scheme))
            for k in range(m, n):
                slots[i1 + k + 1].append("DELETE")
            for k in range(n, m):
                slots[i1 + n].append(f"APPEND_{tgt[j1 + k]}")
    return slots


def kind(tag):
    return tag.split("_", 1)[0]


def main():
    types = sorted(p.name for p in SPLITS.iterdir() if p.is_dir())
    freq = {s: collections.Counter() for s in SCHEMES}
    n_train = 0
    for t in types:
        for err, cor in read_pairs(SPLITS / t / "train.txt", step=TRAIN_STEP):
            n_train += 1
            for s in SCHEMES:
                for slot in tags_for(err, cor, s):
                    freq[s].update(slot)
    vocab = {s: {k: {tag for tag, _ in freq[s].most_common(k)} for k in KS} for s in SCHEMES}

    report = {
        "train_pairs_sampled": n_train,
        "train_step": TRAIN_STEP,
        "valid_pairs_per_type": VALID_PER_TYPE,
        "distinct_tags": {s: len(freq[s]) for s in SCHEMES},
        "top_tags": {s: freq[s].most_common(40) for s in SCHEMES},
        "per_type": {},
    }
    for t in types:
        stats = {
            "pairs": 0,
            "identical": 0,
            "one_pass": 0,
            "max_tags_on_one_token": collections.Counter(),
            "edit_kinds": collections.Counter(),
            "covered": {s: {k: 0 for k in KS} for s in SCHEMES},
            "edits": 0,
            "edits_covered": {s: {k: 0 for k in KS} for s in SCHEMES},
        }
        for err, cor in read_pairs(SPLITS / t / "valid.txt", limit=VALID_PER_TYPE):
            stats["pairs"] += 1
            stats["identical"] += err == cor
            for s in SCHEMES:
                slots = tags_for(err, cor, s)
                edits = [tag for slot in slots for tag in slot]
                if s == "literal":
                    worst = max((len(slot) for slot in slots), default=0)
                    stats["one_pass"] += worst <= 1
                    stats["max_tags_on_one_token"][min(worst, 4)] += 1
                    stats["edits"] += len(edits)
                    stats["edit_kinds"].update(kind(e) for e in edits)
                for k in KS:
                    inside = sum(e in vocab[s][k] for e in edits)
                    stats["edits_covered"][s][k] += inside
                    stats["covered"][s][k] += inside == len(edits)
        report["per_type"][t] = stats
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=dict), encoding="utf-8")
    print_table(json.loads(OUT.read_text(encoding="utf-8")))


def print_table(r, K="5000"):
    types = list(r["per_type"])
    print("train pairs sampled:", r["train_pairs_sampled"], " distinct tags:", r["distinct_tags"])
    print(f"\nPairs fully expressible with the top {K} tags (valid, {r['valid_pairs_per_type']} per type)")
    print(f"{'type':26} {'1 pass':>7} {'literal':>8} {'suffix':>8} {'substr':>8}   edit kinds")
    tot = {"one": 0, "n": 0, "literal": 0, "suffix": 0, "substr": 0}
    for t in types:
        s = r["per_type"][t]
        n = s["pairs"]
        tot["n"] += n
        tot["one"] += s["one_pass"]
        row = f"{t:26} {100 * s['one_pass'] / n:6.1f}%"
        for sc in ["literal", "suffix", "substr"]:
            c = s["covered"][sc][K]
            tot[sc] += c
            row += f" {100 * c / n:7.1f}%"
        kinds = sorted(s["edit_kinds"].items(), key=lambda kv: -kv[1])
        row += "   " + ", ".join(f"{k} {v}" for k, v in kinds)
        print(row)
    n = tot["n"]
    print(f"{'ALL (equal weight)':26} {100 * tot['one'] / n:6.1f}% {100 * tot['literal'] / n:7.1f}% {100 * tot['suffix'] / n:7.1f}% {100 * tot['substr'] / n:7.1f}%")

    print("\nAll types, substr scheme, by vocabulary size")
    for k in r["per_type"][types[0]]["covered"]["substr"]:
        c = sum(r["per_type"][t]["covered"]["substr"][k] for t in types)
        e = sum(r["per_type"][t]["edits_covered"]["substr"][k] for t in types)
        edits = sum(r["per_type"][t]["edits"] for t in types)
        print(f"  top {k:>6}: pairs {100 * c / n:5.1f}%   edits {100 * e / edits:5.1f}%")

    print("\nMost tags needed on one token (literal scheme)")
    for t in types:
        m = r["per_type"][t]["max_tags_on_one_token"]
        print(f"  {t:26}", {k: m[k] for k in sorted(m)})

    print("\nTop substr tags:", r["top_tags"]["substr"][:30])


if __name__ == "__main__":
    main()
