import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import tune_tagger as tt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=tt.TAGGER_ARTIFACTS)
    parser.add_argument("--tokenizer", type=Path, default=tt.TOKENIZER_DIR)
    parser.add_argument("--work", type=Path, default=tt.WORK_DIR)
    args = parser.parse_args()
    picks = json.loads((args.work / "picks.json").read_text())
    engine = tt.Engine(args.artifacts, args.tokenizer, tt.pick_device())
    test = pd.read_csv(args.artifacts / "test_predictions.csv", keep_default_na=False)
    c10 = pd.read_csv(tt.ROOT / "training/transformer_base/ten_epochs/artifacts/test_predictions.csv", keep_default_na=False)
    assert (test.source == c10.source).all() and (test.target == c10.target).all()
    words = [tuple(tt.tagging.tokenize(s)) for s in test.source]
    engine.fill(words)
    needs = (test.source != test.target).to_numpy()
    c10_right = (c10.output == c10.target).to_numpy()
    c10_changed = (c10.output != c10.source).to_numpy()
    out = {"sentences": len(test), "with_errors": int(needs.sum()), "correct": int((~needs).sum()), "c10_changed_correct": int((c10_changed & ~needs).sum())}
    for name in ["exact_match", "f0_5"]:
        pick = picks[f"gated, best {name}"]
        kb, mep = pick["keep_bias"], pick["min_error_prob"]
        sent = np.array([engine.step(w, kb, mep) is not None for w in words])
        gated_right = np.where(sent, c10_right, ~needs)
        out[name] = {
            "keep_bias": kb, "min_error_prob": mep,
            "sent": int(sent.sum()),
            "sent_with_errors": int((sent & needs).sum()),
            "sent_correct": int((sent & ~needs).sum()),
            "held_back_with_errors": int((~sent & needs).sum()),
            "held_back_c10_would_fix": int((~sent & needs & c10_right).sum()),
            "sent_correct_c10_changed": int((sent & ~needs & c10_changed).sum()),
            "exact_match": float(gated_right.mean()),
            "sent_by_type": {t: float(sent[(test.error_type == t).to_numpy()].mean()) for t in sorted(test.error_type.unique())},
        }
    (args.work / "gate_stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
