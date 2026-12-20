# honey-vault-cryptography

IEEE technical report and evaluation scripts for **Plausibly Deniable Local Password Vaults Using Quantized Distribution-Transforming Encoders and Honey Encryption**, written for IF4020 Kriptografi (Sem I 2026/2027) at Institut Teknologi Bandung.

Implementation repository: https://github.com/grwna/password-manager/tree/feat/crypto-paper

## Summary

Conventional local password managers use authenticated encryption (such as XChaCha20-Poly1305), where the authentication tag works as an offline password-verification oracle. Under coercion or device seizure, any wrong master password fails immediately.

This project designs and evaluates a lightweight local Windows password manager with a system tray popup built around Honey Encryption. The vault uses unauthenticated XChaCha20, Argon2id key derivation (64 MiB, `t=3`, `p=1`), and a constant-size 8,256-byte binary format backed by exact 64-bit unsigned integer quantized CDF tables. It compares two Rust encoders. The Entry-Level DTE (7,688-byte seed) encodes each account independently, while the Vault-Level DTE (8,192-byte seed) models cross-entry username personas and password reuse tiers.

Evaluations use a strictly held-out 80/20 split of Tranco Top 10k and RockYou, with 1,000 real vs. 1,000 decoy vaults per encoder under 10-fold stratified cross-validation. On this split, the Vault-Level DTE drops distinguisher accuracy from 99.20% (ROC-AUC 0.9997) to 88.10–89.10% (ROC-AUC 0.9438–0.9566) by removing username and password reuse leaks. Remaining distinguishability comes mainly from uniform-random out-of-vocabulary domain fallbacks. DTE encode/decode adds less than 0.01% overhead to Argon2id, with 186.3 ms real and 186.6 ms decoy unlock latency.

## Repository Layout

- `dataset/` — source corpora (`tranco_top10k.csv`, `rockyou_75.txt`).
- `tests/build_tables.py` — deduplicates, splits 80/20 (`SEED = 20261220`), and exports quantized `u64` CDF tables (`dte_tables.bin`).
- `tests/heldout_split/` — held-out domains, held-out passwords, and split metadata.
- `tests/evaluate_distinguishers.py` — runs `honey_eval`, trains Logistic Regression, Random Forest, and Gradient Boosted Trees, saves `eval_metrics.json`, and generates plots in `report/figures/`.
- `tests/bench_results.json` — systems benchmark output from the Rust implementation.
- `report/` — `IEEEtran` LaTeX source (`main.tex`, `sections/`, `bib/`, `figures/`).
- `Makefile` — builds `out/main.pdf` and copies it to `main.pdf`.

## Build and Reproduce

Build the PDF:

```sh
make report
```

Rebuild quantized CDF tables and held-out split:

```sh
python3 tests/build_tables.py
```

Re-run ML distinguisher evaluation and regenerate figures. The script resolves `honey_eval` at `password-manager/target/release/honey_eval` relative to the repository root (the `HONEY_EVAL` constant in `tests/evaluate_distinguishers.py`, two levels above `paper/tests/`). No CLI flag or environment variable overrides this path, so the implementation repository must be checked out as a sibling of `paper/`:

```sh
python3 tests/evaluate_distinguishers.py
```

## Author

M. Rayhan Farrukh (13523035)  
Program Studi Teknik Informatika, STEI  
Institut Teknologi Bandung
