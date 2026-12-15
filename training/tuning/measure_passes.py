import argparse
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
TAGGER_ARTIFACTS = ROOT / "training" / "tagger_nepberta" / "artifacts"
TOKENIZER_DIR = ROOT / "training" / "tagger_nepberta" / "nepberta_pytorch"
WORK_DIR = ROOT / "training" / "tuning" / "artifacts"
sys.path.insert(0, str(ROOT / "training" / "tagger"))
sys.path.insert(0, str(ROOT / "training"))
import tags as tagging
from summarize_results import edit_scores, sentence_counts

PAD_MULTIPLE = 8
BATCH_SIZE = 256
MAX_PASSES = 5


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Tagger(nn.Module):
    def __init__(self, encoder, n_tags, dropout):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.tag_head = nn.Linear(encoder.config.hidden_size, n_tags)
        self.detect_head = nn.Linear(encoder.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, word_starts):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        vectors = hidden.gather(1, word_starts.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
        vectors = self.dropout(vectors)
        return self.tag_head(vectors), self.detect_head(vectors)


def encoder_text(word):
    if len(word) > 2 and word.startswith("@@"):
        return word[2:] + "@@"
    if len(word) > 2 and word.endswith("@@"):
        return word[:-2] + "##"
    return word


def round_up(n):
    return int(math.ceil(n / PAD_MULTIPLE) * PAD_MULTIPLE)


class Corrector:
    def __init__(self, artifacts, tokenizer_dir, device, checkpoint="best.pt"):
        self.device = device
        state = torch.load(artifacts / checkpoint, map_location="cpu", weights_only=False)
        config = state["config"]
        self.labels = (artifacts / "labels.txt").read_text(encoding="utf-8").split("\n")
        self.labels = [label for label in self.labels if label]
        assert len(self.labels) == config["n_tags"]
        self.keep_id = self.labels.index(tagging.KEEP)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        tok = self.tokenizer
        kept = config["kept_pieces"] or list(range(len(tok)))
        self.old_to_new = [-1] * max(len(tok), max(kept) + 1)
        for new, old in enumerate(kept):
            self.old_to_new[old] = new
        self.cls, self.sep, self.pad, self.unk = (self.old_to_new[i] for i in (tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, tok.unk_token_id))
        encoder_config = AutoConfig.from_pretrained(tokenizer_dir)
        encoder_config.vocab_size = len(kept)
        encoder_config.pad_token_id = self.pad
        encoder = AutoModel.from_config(encoder_config, add_pooling_layer=False, attn_implementation="eager")
        self.model = Tagger(encoder, config["n_tags"], config["dropout"])
        missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
        missing = [k for k in missing if not k.endswith("position_ids")]
        assert not missing and not unexpected, (missing, unexpected)
        self.model.to(device).eval()
        self.word_ids = {}

    def ids_of(self, words):
        missing = sorted({w for w in words if w not in self.word_ids})
        if missing:
            encoded = self.tokenizer([encoder_text(w) for w in missing], add_special_tokens=False)["input_ids"]
            for word, ids in zip(missing, encoded):
                new = tuple(self.old_to_new[i] if self.old_to_new[i] >= 0 else self.unk for i in ids)
                self.word_ids[word] = new or (self.unk,)

    @torch.no_grad()
    def predict(self, word_lists, keep_bias):
        self.ids_of(w for words in word_lists for w in words)
        rows = []
        for words in word_lists:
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
        tensors = (t.to(self.device) for t in (input_ids, attention_mask, word_starts))
        tag_logits, detect_logits = self.model(*tensors)
        tag_probs = tag_logits.float().softmax(-1)
        tag_probs[..., self.keep_id] += keep_bias
        error_probs = detect_logits.float().softmax(-1)[..., 1].masked_fill(~word_mask.to(self.device), 0.0)
        return tag_probs.argmax(-1).tolist(), error_probs.max(-1).values.tolist()

    def correct_by_pass(self, sentences, keep_bias, min_error_prob):
        current = [tagging.tokenize(s) for s in sentences]
        changed = [False] * len(sentences)
        active = list(range(len(sentences)))
        after_pass, active_counts = [], []
        for _ in range(MAX_PASSES):
            active_counts.append(len(active))
            still_active = []
            order = sorted(active, key=lambda i: len(current[i]))
            for start in range(0, len(order), BATCH_SIZE):
                chunk = order[start:start + BATCH_SIZE]
                best, error = self.predict([current[i] for i in chunk], keep_bias)
                for i, tag_ids, error_prob in zip(chunk, best, error):
                    if error_prob < min_error_prob:
                        continue
                    after = tagging.apply_tags(current[i], [self.labels[t] for t in tag_ids[:len(current[i]) + 1]])
                    if after != current[i]:
                        current[i], changed[i] = after, True
                        still_active.append(i)
            after_pass.append([tagging.detokenize(w) if c else s for s, w, c in zip(sentences, current, changed)])
            active = still_active
        return after_pass, active_counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=TAGGER_ARTIFACTS)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_DIR)
    parser.add_argument("--out", type=Path, default=WORK_DIR / "nepberta_passes.csv")
    parser.add_argument("--checkpoint", default="best.pt")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    corrector = Corrector(args.artifacts, args.tokenizer, device, args.checkpoint)
    test = pd.read_csv(args.artifacts / "test_predictions.csv", keep_default_na=False)
    settings = json.loads((args.artifacts / "inference_settings.json").read_text())
    results, outputs = [], {}
    for name, keep_bias, min_error_prob in [("tuned", settings["keep_bias"], settings["min_error_prob"]), ("plain", 0.0, 0.0)]:
        started = time.time()
        after_pass, active_counts = corrector.correct_by_pass(test.source.tolist(), keep_bias, min_error_prob)
        kaggle = test.output if name == "tuned" else test.plain_output
        print(f"{name}: {time.time() - started:.0f} s, sentences entering each pass: {active_counts}", flush=True)
        print(f"  final output identical to Kaggle's: {(pd.Series(after_pass[-1]) == kaggle).mean():.2%}", flush=True)
        for number, out in enumerate(after_pass, start=1):
            df = test.assign(output=out)
            precision, recall, f_score = edit_scores(sentence_counts(df))
            correct = df.output == df.target
            row = {"setting": name, "passes": number, "entering_pass": active_counts[number - 1],
                   "exact_match": correct.mean(), "precision": precision, "recall": recall, "f0_5": f_score,
                   "no_error_changed": (df.output != df.source)[df.error_type == "no_error"].mean()}
            row.update({f"em_{t}": v for t, v in correct.groupby(df.error_type).mean().items()})
            results.append(row)
            outputs[f"{name}_pass_{number}"] = out
    pd.DataFrame(results).to_csv(args.out, index=False)
    test[["error_type", "source", "target"]].assign(**outputs).to_csv(args.out.with_name(args.out.stem + "_outputs.csv"), index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
