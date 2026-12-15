import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "training/transformer_base/ten_epochs/artifacts"
SPLITS = ROOT / "data/processed/splits"
MAX_TOKENS = 96
PAD_MULTIPLE = 8
BATCH_SIZE = 256


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("table", table)

    def forward(self, x):
        return x + self.table[:x.size(1)]


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, encoder_layers, decoder_layers, ff_dim, dropout, pad_id):
        super().__init__()
        self.pad_id = pad_id
        self.scale = math.sqrt(d_model)
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positions = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, activation="gelu", batch_first=True, norm_first=True),
            encoder_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, n_heads, ff_dim, dropout, activation="gelu", batch_first=True, norm_first=True),
            decoder_layers, norm=nn.LayerNorm(d_model),
        )
        self.output = nn.Linear(d_model, vocab_size, bias=False)
        self.output.weight = self.embedding.weight

    def embed(self, tokens):
        return self.dropout(self.positions(self.embedding(tokens) * self.scale))

    def encode(self, source):
        source_padding = source.eq(self.pad_id)
        return self.encoder(self.embed(source), src_key_padding_mask=source_padding), source_padding

    def decode(self, decoder_input, memory, source_padding):
        length = decoder_input.size(1)
        causal = torch.triu(torch.ones(length, length, device=decoder_input.device), diagonal=1).bool()
        return self.decoder(self.embed(decoder_input), memory, tgt_mask=causal,
                            tgt_key_padding_mask=decoder_input.eq(self.pad_id), memory_key_padding_mask=source_padding)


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "training" / "tuning" / "artifacts" / "c10_valid_outputs.csv")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    sp = spm.SentencePieceProcessor(model_file=str(ARTIFACTS / "nepali_sp.model"))
    pad_id, unk_id, bos_id, eos_id = sp.pad_id(), sp.unk_id(), sp.bos_id(), sp.eos_id()
    state = torch.load(ARTIFACTS / "best.pt", map_location="cpu", weights_only=False)
    model = Seq2SeqTransformer(**state["config"])
    model.load_state_dict(state["model"])
    model.to(device).eval()

    def round_up(n):
        return math.ceil(n / PAD_MULTIPLE) * PAD_MULTIPLE

    def pad(sequences):
        batch = np.full((len(sequences), round_up(max(len(s) for s in sequences))), pad_id, dtype=np.int64)
        for row, sequence in enumerate(sequences):
            batch[row, :len(sequence)] = sequence
        return torch.from_numpy(batch)

    @torch.no_grad()
    def correct_batch(sentences):
        encoded = [ids[:MAX_TOKENS - 1] + [eos_id] for ids in sp.encode(list(sentences))]
        source = pad(encoded).to(device)
        memory, source_padding = model.encode(source)
        output = torch.full((len(encoded), 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(len(encoded), dtype=torch.bool, device=device)
        for _ in range(MAX_TOKENS):
            logits = model.output(model.decode(output, memory, source_padding)[:, -1])
            logits[:, [pad_id, unk_id, bos_id]] = -math.inf
            next_token = logits.argmax(dim=-1).masked_fill(finished, pad_id)
            output = torch.cat([output, next_token.unsqueeze(1)], dim=1)
            finished = finished | next_token.eq(eos_id)
            if finished.all():
                break
        corrected = []
        for ids in output[:, 1:].tolist():
            if eos_id in ids:
                ids = ids[:ids.index(eos_id)]
            corrected.append(sp.decode([i for i in ids if i != pad_id]))
        return corrected

    def correct_all(sentences):
        order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
        corrected = [None] * len(sentences)
        for start in range(0, len(order), BATCH_SIZE):
            chunk = order[start:start + BATCH_SIZE]
            for i, sentence in zip(chunk, correct_batch([sentences[i] for i in chunk])):
                corrected[i] = sentence
        return corrected

    saved = pd.read_csv(ARTIFACTS / "test_predictions.csv", keep_default_na=False)
    check = saved.groupby("error_type").head(100)
    started = time.time()
    check_out = correct_all(check.source.tolist())
    same = (pd.Series(check_out, index=check.index) == check.output).mean()
    print(f"test check: {len(check):,} sentences in {time.time() - started:.0f} s, identical to the Kaggle outputs: {same:.2%}", flush=True)

    valid = load_split("valid", 1_000)
    started = time.time()
    valid["output"] = correct_all(valid.source.tolist())
    print(f"validation: {len(valid):,} sentences in {time.time() - started:.0f} s, exact match {(valid.output == valid.target).mean():.2%}", flush=True)
    valid.to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
