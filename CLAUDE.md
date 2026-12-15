# Notes for coding agents

- Run everything from the repository root with `.venv/bin/python`; the notebooks resolve their paths from their own folders.
- The corpus cannot be downloaded without the person's IEEE login. Ask them to put `compiled.txt` in `data/raw/`, then check its SHA-256 as in step 3 of How to run in `README.md`. Without it, only the unit tests run.
- Never commit anything under `data/` or any `artifacts/` folder: they are large and generated. The corpus licence allows non-commercial research only and the articles belong to their publishers, so never upload or share the corpus or anything built from it.
- Step 4 of How to run in `README.md` rebuilds `data/processed/` from the corpus. The counts of each step are in `data/processed/augmented/stats.json` and `data/processed/splits/stats.json`.
- Full training takes 36 minutes to over 10 hours of GPU time per run. Use `--limit` and `TRAIN_PAIRS_PER_TYPE = 2_000` for checks, and ask before starting a full run.
- The numbers in `README.md` come from the saved test predictions. Don't edit them by hand.
