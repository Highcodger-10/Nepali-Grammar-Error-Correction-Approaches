import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import measure_passes as mp
from measure_passes import ROOT, TAGGER_ARTIFACTS, TOKENIZER_DIR, WORK_DIR, Corrector, encoder_text, pick_device, round_up, tagging

sys.path.insert(0, str(ROOT / "training"))
from summarize_results import BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, word_edits

SPLITS = ROOT / "data/processed/splits"
PASSES = 5
KEEP_BIASES = [round(0.1 * k, 1) for k in range(-2, 11)]
FIRST_THRESHOLDS = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
LATER_THRESHOLDS = [0.9, 0.95, 0.98, 0.99, 0.995, 0.999]


def configs():
    out = []
    for keep_bias in KEEP_BIASES:
        for first in FIRST_THRESHOLDS:
            for later in sorted({first} | {t for t in LATER_THRESHOLDS if t > first}):
                out.append((keep_bias, first, later))
    return out


def load_split(split, per_type):
    rows = []
    for folder in sorted(p for p in SPLITS.iterdir() if p.is_dir()):
        with open(folder / f"{split}.txt", encoding="utf-8") as f:
            n = 0
            while n < per_type:
                source, target = f.readline(), f.readline()
                if not target:
                    break
                rows.append((folder.name, source.rstrip("\n"), target.rstrip("\n")))
                n += 1
    return pd.DataFrame(rows, columns=["error_type", "source", "target"])


class Engine(Corrector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = {}

    @torch.no_grad()
    def fill(self, word_lists):
        todo = sorted({w for w in word_lists if w not in self.cache}, key=len)
        for start in range(0, len(todo), mp.BATCH_SIZE):
            chunk = todo[start:start + mp.BATCH_SIZE]
            self.ids_of(w for words in chunk for w in words)
            rows = []
            for words in chunk:
                pieces, positions = [self.cls], [0]
                for word in words:
                    positions.append(min(len(pieces), 510))
                    pieces.extend(self.word_ids[word])
                rows.append((pieces[:511] + [self.sep], positions))
            length = round_up(max(len(p) for p, _ in rows))
            n_words = round_up(max(len(s) for _, s in rows))
            input_ids = torch.full((len(rows), length), self.pad, dtype=torch.long)
            attention_mask = torch.zeros((len(rows), length), dtype=torch.long)
            word_starts = torch.zeros((len(rows), n_words), dtype=torch.long)
            word_mask = torch.zeros((len(rows), n_words), dtype=torch.bool)
            for row, (pieces, positions) in enumerate(rows):
                input_ids[row, :len(pieces)] = torch.tensor(pieces)
                attention_mask[row, :len(pieces)] = 1
                word_starts[row, :len(positions)] = torch.tensor(positions)
                word_mask[row, :len(positions)] = True
            tag_logits, detect_logits = self.model(*(t.to(self.device) for t in (input_ids, attention_mask, word_starts)))
            probs = tag_logits.float().softmax(-1)
            keep = probs[..., self.keep_id].clone()
            probs[..., self.keep_id] = -1.0
            other_prob, other_id = probs.max(-1)
            error = detect_logits.float().softmax(-1)[..., 1].masked_fill(~word_mask.to(self.device), 0.0).max(-1).values
            keep, other_prob, other_id, error = (t.cpu().numpy() for t in (keep, other_prob, other_id, error))
            for row, words in enumerate(chunk):
                n = len(words) + 1
                self.cache[words] = (keep[row, :n], other_id[row, :n], other_prob[row, :n], float(error[row]))

    def step(self, words, keep_bias, threshold):
        keep, other_id, other_prob, error = self.cache[words]
        if error < threshold:
            return None
        edit = np.nonzero(keep + keep_bias < other_prob)[0]
        if not len(edit):
            return None
        tags = [tagging.KEEP] * len(keep)
        for j in edit:
            tags[j] = self.labels[other_id[j]]
        after = tuple(tagging.apply_tags(list(words), tags))
        return after if after != words else None


def run_grid(engine, sources, grid):
    start_words = [tuple(tagging.tokenize(s)) for s in sources]
    n = len(sources)
    current = [list(start_words) for _ in grid]
    changed = [np.zeros(n, dtype=bool) for _ in grid]
    active = [list(range(n)) for _ in grid]
    interned = [{} for _ in range(n)]
    strings = [[s] for s in sources]
    out = np.zeros((len(grid), PASSES, n), dtype=np.int32)
    for p in range(PASSES):
        started = time.time()
        engine.fill([current[c][i] for c in range(len(grid)) for i in active[c]])
        for c, (keep_bias, first, later) in enumerate(grid):
            threshold = first if p == 0 else later
            still = []
            for i in active[c]:
                after = engine.step(current[c][i], keep_bias, threshold)
                if after is not None:
                    current[c][i] = after
                    changed[c][i] = True
                    still.append(i)
            active[c] = still
            for i in np.nonzero(changed[c])[0]:
                words = current[c][i]
                key = interned[i].get(words)
                if key is None:
                    text = tagging.detokenize(list(words))
                    key = 0 if text == sources[i] else len(strings[i])
                    if key:
                        strings[i].append(text)
                    interned[i][words] = key
                out[c, p, i] = key
        print(f"  pass {p + 1}: {time.time() - started:.0f} s, model cache {len(engine.cache):,}, still active {sum(map(len, active)):,}", flush=True)
    return out, strings


def count_table(df, strings):
    offsets, rows = [0], []
    for source, target, options in zip(df.source, df.target, strings):
        needed = word_edits(source, target)
        for output in options:
            made = word_edits(source, output)
            rows.append((len(needed & made), len(made - needed), len(needed - made), output == target))
        offsets.append(len(rows))
    return np.array(rows, dtype=np.int64), np.array(offsets[:-1])


def per_sentence(table, offsets, ids):
    return table[offsets + ids]


def f_score(tp, fp, fn):
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    return np.where(precision + recall > 0, 1.25 * precision * recall / np.maximum(0.25 * precision + recall, 1e-12), 0.0)


def summary(counts, df):
    tp, fp, fn, correct = counts.sum(axis=0)
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "exact_match": correct / len(df),
        "precision": precision,
        "recall": recall,
        "f0_5": float(f_score(np.array(tp), np.array(fp), np.array(fn))),
        "no_error_changed": float((df.output != df.source)[df.error_type == "no_error"].mean()) if "output" in df else math.nan,
    }


def grid_scores(table, offsets, out, base=None, gate_counts=None):
    results = np.zeros(out.shape[:2] + (5,))
    for c in range(out.shape[0]):
        for p in range(out.shape[1]):
            counts = per_sentence(table, offsets, out[c, p])
            if gate_counts is not None:
                counts = np.where((out[c, p] != 0)[:, None], gate_counts, base)
            tp, fp, fn, correct = counts.sum(axis=0)
            results[c, p] = (correct, tp, fp, fn, f_score(np.array(tp), np.array(fp), np.array(fn)))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["grid", "final"])
    parser.add_argument("--artifacts", type=Path, default=TAGGER_ARTIFACTS)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_DIR)
    parser.add_argument("--work", type=Path, default=WORK_DIR)
    parser.add_argument("--c10-valid", type=Path)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.c10_valid = args.c10_valid or args.work / "c10_valid_outputs.csv"
    device = pick_device()
    grid = configs()

    if args.stage == "grid":
        engine = Engine(args.artifacts, args.tokenizer, device)
        valid = load_split("valid", 1_000)
        print(f"validation: {len(valid):,} pairs, {len(grid)} settings x {PASSES} passes", flush=True)
        out, strings = run_grid(engine, valid.source.tolist(), grid)
        with open(args.work / "valid_grid.pkl", "wb") as f:
            pickle.dump({"grid": grid, "out": out, "strings": strings}, f)
        print("saved the validation grid", flush=True)
        return

    valid = load_split("valid", 1_000)
    saved = pickle.loads((args.work / "valid_grid.pkl").read_bytes())
    out, strings = saved["out"], saved["strings"]
    table, offsets = count_table(valid, strings)
    base = per_sentence(table, offsets, np.zeros(len(valid), dtype=np.int64))
    c10_valid = pd.read_csv(args.c10_valid, keep_default_na=False)
    assert c10_valid.source.equals(valid.source)
    c10_table, c10_offsets = count_table(valid, [[o] for o in c10_valid.output])
    c10_counts = per_sentence(c10_table, c10_offsets, np.zeros(len(valid), dtype=np.int64))
    alone = grid_scores(table, offsets, out)
    gated = grid_scores(table, offsets, out, base=base, gate_counts=c10_counts)

    rows = []
    for name, scores in [("tagger", alone), ("gated", gated)]:
        for c, (keep_bias, first, later) in enumerate(grid):
            for p in range(PASSES):
                correct, tp, fp, fn, f = scores[c, p]
                rows.append({"system": name, "keep_bias": keep_bias, "min_error_prob": first, "later_min_error_prob": later,
                             "passes": p + 1, "exact_match": correct / len(valid), "f0_5": f,
                             "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)})
    tuning = pd.DataFrame(rows)
    tuning.to_csv(args.work / "valid_tuning_wide.csv", index=False)
    c10_valid_summary = summary(c10_counts, c10_valid)
    print(f"C10 on validation: exact match {c10_valid_summary['exact_match']:.2%}, F0.5 {c10_valid_summary['f0_5']:.2%}")
    picks = {}
    for name in ["tagger", "gated"]:
        for goal in ["f0_5", "exact_match"]:
            part = tuning[tuning.system == name]
            best = part.loc[part[goal].idxmax()]
            picks[f"{name}, best {goal}"] = best.to_dict()
            print(f"{name:7} best {goal:12}: keep_bias {best.keep_bias}, min_error_prob {best.min_error_prob}, later {best.later_min_error_prob}, passes {int(best.passes)}"
                  f" | valid exact match {best.exact_match:.2%}, F0.5 {best.f0_5:.2%}")
    edges = {"keep_bias": [KEEP_BIASES[0], KEEP_BIASES[-1]], "min_error_prob": [FIRST_THRESHOLDS[-1]], "later_min_error_prob": [LATER_THRESHOLDS[-1]]}
    for label, pick in picks.items():
        at_edge = [k for k, v in edges.items() if pick[k] in v]
        if at_edge:
            print(f"  note: '{label}' sits at the edge of the grid for {', '.join(at_edge)}")
    (args.work / "picks.json").write_text(json.dumps(picks, indent=2))

    engine = Engine(args.artifacts, args.tokenizer, device)
    test = pd.read_csv(args.artifacts / "test_predictions.csv", keep_default_na=False)[["error_type", "source", "target", "output"]].rename(columns={"output": "kaggle_output"})
    c10_test = pd.read_csv(ROOT / "training/transformer_base/ten_epochs/artifacts/test_predictions.csv", keep_default_na=False)
    assert c10_test.source.equals(test.source)
    chosen = sorted({(p["keep_bias"], p["min_error_prob"], p["later_min_error_prob"]) for p in picks.values()} | {(0.5, 0.7, 0.7)})
    print(f"\ntest: running {len(chosen)} settings", flush=True)
    test_out, test_strings = run_grid(engine, test.source.tolist(), chosen)
    reported = test_out[chosen.index((0.5, 0.7, 0.7)), PASSES - 1]
    reproduced = np.mean([test_strings[i][k] == test.kaggle_output[i] for i, k in enumerate(reported)])
    print(f"reported setting reproduced on test: {reproduced:.2%} identical to Kaggle", flush=True)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = [rng.integers(0, len(test), len(test)) for _ in range(BOOTSTRAP_SAMPLES)]

    def counts_of(outputs):
        t, o = count_table(test, [[x] for x in outputs])
        return per_sentence(t, o, np.zeros(len(test), dtype=np.int64))

    c10_counts_test = counts_of(c10_test.output)
    source_counts_test = counts_of(test.source)

    def resampled_f(counts):
        sums = np.stack([counts[s].sum(axis=0) for s in samples])
        return f_score(sums[:, 0].astype(float), sums[:, 1].astype(float), sums[:, 2].astype(float))

    c10_f = resampled_f(c10_counts_test)
    final_rows = []

    def add(label, outputs, counts):
        df = test.assign(output=outputs)
        s = summary(counts, df)
        f = resampled_f(counts)
        a, b = counts[:, 3].astype(bool), c10_counts_test[:, 3].astype(bool)
        only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
        z = (abs(only_a - only_b) - 1) / math.sqrt(only_a + only_b) if only_a + only_b else 0.0
        diff = f - c10_f
        final_rows.append({"system": label, **{k: round(v * 100, 2) for k, v in s.items()},
                           "exact_match_vs_C10": f"{(a.mean() - b.mean()) * 100:+.2f} (z {z:.1f})",
                           "f0_5_vs_C10": f"{(s['f0_5'] - summary(c10_counts_test, test.assign(output=c10_test.output))['f0_5']) * 100:+.2f} ({np.percentile(diff, 2.5) * 100:+.2f} to {np.percentile(diff, 97.5) * 100:+.2f})"})

    add("C10 alone", c10_test.output.tolist(), c10_counts_test)
    for label, pick in [("tagger, as reported (0.5, 0.7, 5 passes)", {"keep_bias": 0.5, "min_error_prob": 0.7, "later_min_error_prob": 0.7, "passes": 5})] + list(picks.items()):
        c = chosen.index((pick["keep_bias"], pick["min_error_prob"], pick["later_min_error_prob"]))
        ids = test_out[c, int(pick["passes"]) - 1]
        tagger_outputs = [test_strings[i][k] for i, k in enumerate(ids)]
        if label.startswith("gated"):
            outputs = [c10_test.output[i] if k else test.source[i] for i, k in enumerate(ids)]
            counts = np.where((ids != 0)[:, None], c10_counts_test, source_counts_test)
        else:
            outputs = tagger_outputs
            counts = counts_of(outputs)
        setting = f"keep_bias {pick['keep_bias']}, min_error_prob {pick['min_error_prob']}/{pick['later_min_error_prob']}, {int(pick['passes'])} passes"
        add(f"{label} [{setting}]", outputs, counts)
        pd.DataFrame({"source": test.source, "target": test.target, "output": outputs}).to_csv(args.work / f"test_{label.replace(', ', '_').replace(' ', '_')}.csv", index=False)
    final = pd.DataFrame(final_rows)
    final.to_csv(args.work / "test_final.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
