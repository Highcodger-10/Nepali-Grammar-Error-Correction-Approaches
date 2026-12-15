import difflib
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent

RUNS = [
    {"id": "A", "model": "Small", "hardware": "Apple M4", "folder": "transformer/artifacts", "prefix": ""},
    {"id": "A10", "model": "Small", "hardware": "Apple M4", "folder": "transformer/artifacts", "prefix": "continued_"},
    {"id": "B", "model": "Base", "hardware": "2× T4", "folder": "transformer_base_small_data/artifacts", "prefix": ""},
    {"id": "C", "model": "Base", "hardware": "2× T4", "folder": "transformer_base/artifacts", "prefix": ""},
    {"id": "C10", "model": "Base", "hardware": "2× T4", "folder": "transformer_base/ten_epochs/artifacts", "prefix": ""},
    {"id": "D", "model": "MuRIL tagger", "hardware": "2× T4", "folder": "tagger/artifacts", "prefix": ""},
    {"id": "E", "model": "NepBERTa tagger", "hardware": "2× T4", "folder": "tagger_nepberta/artifacts", "prefix": ""},
]
PAIRED_TESTS = [("B", "A"), ("C", "B"), ("A10", "A"), ("C10", "C"), ("E", "D"), ("C10", "D"), ("C10", "E")]
BOOTSTRAP_SAMPLES = 1_000
BOOTSTRAP_SEED = 42


def word_edits(source, target):
    a, b = source.split(), target.split()
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return {(i1, i2, tuple(b[j1:j2])) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal"}


def sentence_counts(df):
    rows = []
    for source, target, output in zip(df.source, df.target, df.output):
        needed, made = word_edits(source, target), word_edits(source, output)
        rows.append((len(needed & made), len(made - needed), len(needed - made), output == target))
    return np.array(rows, dtype=np.int64)


def f0_5(precision, recall):
    return 1.25 * precision * recall / (0.25 * precision + recall)


def edit_scores(counts):
    tp, fp, fn = (int(n) for n in counts[:, :3].sum(axis=0))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else math.nan
    return precision, recall, f0_5(precision, recall) if precision + recall else 0.0


def resampled_sums(counts):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(counts)
    return np.stack([counts[rng.integers(0, n, n)].sum(axis=0) for _ in range(BOOTSTRAP_SAMPLES)])


def resampled_scores(run):
    tp, fp, fn, correct = run["resampled"].T.astype(float)
    return correct / len(run["df"]), f0_5(tp / (tp + fp), tp / (tp + fn))


def interval(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return f"{percent(low)[:-1]}–{percent(high)}"


def points(value):
    return f"{value * 100:+.1f}"


def percent(numerator, denominator=1):
    value = Decimal(int(numerator) * 100) / Decimal(int(denominator)) if denominator != 1 else Decimal(numerator * 100)
    return f"{value.quantize(Decimal('0.1'), ROUND_HALF_UP)}%"


def share(mask):
    return percent(int(mask.sum()), len(mask))


def duration(hours):
    return f"{hours * 60:.0f} min" if hours < 1.5 else f"{hours:.1f} h"


def parameter_count(state_dict):
    seen, total = set(), 0
    for name, tensor in state_dict.items():
        if name.endswith("positions.table"):
            continue
        if tensor.data_ptr() not in seen:
            seen.add(tensor.data_ptr())
            total += tensor.numel()
    return total


def training_data(run_config):
    if "training_pairs" in run_config:
        return f"{run_config['training_pairs']:,}"
    return f"{run_config['training_examples']:,} examples"


def load_history(folder, prefix):
    history = {}
    for name in ["history.json", f"{prefix}history.json"]:
        path = folder / name
        if path.exists():
            for entry in json.loads(path.read_text()):
                history[entry["epoch"]] = entry
    return [history[epoch] for epoch in sorted(history)]


def load_run(run):
    folder = HERE / run["folder"]
    predictions = folder / f"{run['prefix']}test_predictions.csv"
    if not predictions.exists():
        return None
    df = pd.read_csv(predictions, keep_default_na=False)
    counts = sentence_counts(df)
    checkpoint = torch.load(folder / f"{run['prefix']}best.pt", map_location="cpu", weights_only=False)
    history = load_history(folder, run["prefix"])
    return {
        **run,
        "df": df,
        "correct": df.output == df.target,
        "counts": counts,
        "resampled": resampled_sums(counts),
        "parameters": parameter_count(checkpoint["model"]),
        "training_data": training_data(checkpoint["run_config"]),
        "epochs": history[-1]["epoch"],
        "hours": sum(entry["minutes"] for entry in history) / 60,
    }


def headline_table(runs):
    rows = []
    for run in runs:
        df, correct = run["df"], run["correct"]
        no_error = df.error_type == "no_error"
        precision, recall, f_score = edit_scores(run["counts"])
        rows.append({
            "Run": run["id"],
            "Model": f"{run['model']}, {run['parameters'] / 1e6:.1f}M",
            "Training pairs": run["training_data"],
            "Epochs": run["epochs"],
            "Exact match, all": share(correct),
            "Exact match, sentences with errors": share(correct[~no_error]),
            "Correct sentences changed": share((df.output != df.source)[no_error]),
            "Edit precision": percent(precision),
            "Edit recall": percent(recall),
            "Edit F0.5": percent(f_score),
            "Training time": f"{duration(run['hours'])} on {run['hardware']}",
        })
    return pd.DataFrame(rows)


def per_type_table(runs):
    table = pd.DataFrame({
        run["id"]: run["correct"].groupby(run["df"].error_type).apply(share) for run in runs
    })
    table.loc["ALL"] = [share(run["correct"]) for run in runs]
    return table.rename_axis("Error type").reset_index()


def detection_table(runs):
    rows = []
    for run in runs:
        df, correct = run["df"], run["correct"]
        needed, changed = df.source != df.target, df.output != df.source
        hits = int((needed & changed).sum())
        precision, recall = hits / int(changed.sum()), hits / int(needed.sum())
        rows.append({
            "Run": run["id"],
            "Detection precision": percent(hits, int(changed.sum())),
            "Detection recall": percent(hits, int(needed.sum())),
            "Detection F0.5": percent(f0_5(precision, recall)),
            "Corrected exactly": share(correct[needed]),
            "Changed, but wrong": share((changed & ~correct)[needed]),
            "Left unchanged": share(~changed[needed]),
        })
    return pd.DataFrame(rows)


def interval_table(runs):
    rows = []
    for run in runs:
        exact_match, f_score = resampled_scores(run)
        rows.append({
            "Run": run["id"],
            "Exact match, all": f"{share(run['correct'])} ({interval(exact_match)})",
            "Edit F0.5": f"{percent(edit_scores(run['counts'])[2])} ({interval(f_score)})",
        })
    return pd.DataFrame(rows)


def paired_table(by_id):
    rows = []
    for first, second in PAIRED_TESTS:
        if first in by_id and second in by_id:
            a, b = by_id[first], by_id[second]
            only_first, only_second, z = mcnemar(a["correct"], b["correct"])
            f_a, f_b = resampled_scores(a)[1], resampled_scores(b)[1]
            f_difference = edit_scores(a["counts"])[2] - edit_scores(b["counts"])[2]
            rows.append({
                "Comparison": f"{first} vs {second}",
                "Only the first right": f"{only_first:,}",
                "Only the second right": f"{only_second:,}",
                "Exact match difference, points": points(a["correct"].mean() - b["correct"].mean()),
                "McNemar z": f"{z:.1f}",
                "Edit F0.5 difference, points (95% interval)": f"{points(f_difference)} ({points(np.percentile(f_a - f_b, 2.5))} to {points(np.percentile(f_a - f_b, 97.5))})",
            })
    return pd.DataFrame(rows)


def markdown(table):
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def mcnemar(first, second):
    only_first = int((first & ~second).sum())
    only_second = int((~first & second).sum())
    z = (abs(only_first - only_second) - 1) / math.sqrt(only_first + only_second)
    return only_first, only_second, z


def main():
    runs = [run for run in (load_run(run) for run in RUNS) if run is not None]
    reference = runs[0]["df"]
    for run in runs[1:]:
        if not (run["df"].source.equals(reference.source) and run["df"].target.equals(reference.target)):
            raise ValueError(f"Run {run['id']} was scored on a different test set")

    test = reference
    copy_baseline = share(test.source == test.target)
    print(f"Test pairs: {len(test):,}, {test.error_type.nunique()} categories")
    print(f"Copy baseline (output = input), exact match: {copy_baseline}\n")

    print(markdown(headline_table(runs)) + "\n")
    print(markdown(per_type_table(runs)) + "\n")
    print(markdown(detection_table(runs)) + "\n")
    print(f"95% intervals from {BOOTSTRAP_SAMPLES:,} bootstrap resamples of the test pairs, the same resamples for every run:\n")
    print(markdown(interval_table(runs)) + "\n")
    print(markdown(paired_table({run["id"]: run for run in runs})))


if __name__ == "__main__":
    main()
