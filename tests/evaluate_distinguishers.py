#!/usr/bin/env python3
"""Evaluate ML distinguishers on Entry-Level vs. Vault-Level Honey Encryption DTEs.

Generates balanced real/decoy vault datasets via `honey_eval`, extracts vault-level
statistical features, runs 10-fold stratified cross-validation across Logistic
Regression, Random Forest, and Gradient Boosted Trees, exports metrics to
`paper/tests/eval_metrics.json`, and renders IEEE-formatted figures into
`paper/report/figures/`.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261220
COUNT_PER_CLASS = 1000
N_FOLDS = 10
KDF_MODE = "fast"

REPO_ROOT = Path(__file__).resolve().parents[2]
HONEY_EVAL = REPO_ROOT / "password-manager" / "target" / "release" / "honey_eval"
DOMAINS_HELDOUT = REPO_ROOT / "paper" / "tests" / "heldout_split" / "domains_heldout.csv"
PASSWORDS_HELDOUT = REPO_ROOT / "paper" / "tests" / "heldout_split" / "passwords_heldout.txt"
TRANCO_CSV = REPO_ROOT / "paper" / "dataset" / "tranco_top10k.csv"
BENCH_JSON = REPO_ROOT / "paper" / "tests" / "bench_results.json"
EVAL_DATA_DIR = Path("/tmp/honey_eval_data")
METRICS_OUT = REPO_ROOT / "paper" / "tests" / "eval_metrics.json"
FIGURES_DIR = REPO_ROOT / "paper" / "report" / "figures"

FEATURE_NAMES = [
    "entry_count",
    "username_reuse_rate",
    "max_username_share",
    "unique_username_count",
    "email_ratio",
    "password_reuse_rate",
    "mean_password_len",
    "std_password_len",
    "mean_password_entropy",
    "std_password_entropy",
    "mean_digit_ratio",
    "mean_upper_ratio",
    "mean_lower_ratio",
    "mean_symbol_ratio",
    "domain_reuse_rate",
    "mean_domain_log_rank",
    "in_tranco_ratio",
    "mean_domain_len",
    "mean_username_len",
]

FEATURE_LABELS = {
    "entry_count": "Entry Count",
    "username_reuse_rate": "Username Reuse Rate",
    "max_username_share": "Max Username Share",
    "unique_username_count": "Unique Username Count",
    "email_ratio": "Email Username Ratio",
    "password_reuse_rate": "Password Reuse Rate",
    "mean_password_len": "Mean Password Length",
    "std_password_len": "Std Password Length",
    "mean_password_entropy": "Mean Password Entropy",
    "std_password_entropy": "Std Password Entropy",
    "mean_digit_ratio": "Mean Digit Ratio",
    "mean_upper_ratio": "Mean Uppercase Ratio",
    "mean_lower_ratio": "Mean Lowercase Ratio",
    "mean_symbol_ratio": "Mean Symbol Ratio",
    "domain_reuse_rate": "Domain Reuse Rate",
    "mean_domain_log_rank": "Mean Domain Log-Rank",
    "in_tranco_ratio": "In-Tranco Domain Ratio",
    "mean_domain_len": "Mean Domain Length",
    "mean_username_len": "Mean Username Length",
}

MODEL_DISPLAY = {
    "LogisticRegression": "Logistic Regression",
    "RandomForest": "Random Forest",
    "GradientBoostedTrees": "Gradient Boosted Trees",
}


def load_tranco_ranks(path: Path) -> dict[str, int]:
    ranks: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 2:
                continue
            try:
                rank = int(row[0].strip())
            except ValueError:
                continue
            domain = row[1].strip().lower()
            if domain:
                ranks[domain] = rank
    return ranks


def generate_dataset(dte: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(HONEY_EVAL),
        "generate",
        "--dte",
        dte,
        "--domains",
        str(DOMAINS_HELDOUT),
        "--passwords",
        str(PASSWORDS_HELDOUT),
        "--count",
        str(COUNT_PER_CLASS),
        "--seed",
        str(SEED),
        "--out",
        str(out_path),
        "--kdf",
        KDF_MODE,
    ]
    print(f"[generate] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return out_path


def shannon_entropy_bits_per_char(text: str) -> float:
    length = len(text)
    if length == 0:
        return 0.0
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        prob = count / length
        entropy -= prob * math.log2(prob)
    return entropy


def extract_vault_features(entries: list[dict[str, str]], tranco_ranks: dict[str, int]) -> list[float]:
    n = len(entries)
    if n == 0:
        return [0.0] * len(FEATURE_NAMES)

    domains = [e.get("domain", "") for e in entries]
    usernames = [e.get("username", "") for e in entries]
    passwords = [e.get("password", "") for e in entries]

    username_counts = Counter(usernames)
    unique_usernames = len(username_counts)
    username_reuse_rate = 1.0 - (unique_usernames / n)
    max_username_share = max(username_counts.values()) / n
    email_ratio = sum(1 for u in usernames if "@" in u) / n

    unique_passwords = len(set(passwords))
    password_reuse_rate = 1.0 - (unique_passwords / n)

    pw_lens = np.array([len(p) for p in passwords], dtype=np.float64)
    pw_entropies = np.array([shannon_entropy_bits_per_char(p) for p in passwords], dtype=np.float64)

    digit_ratios = []
    upper_ratios = []
    lower_ratios = []
    symbol_ratios = []
    for pw in passwords:
        plen = len(pw)
        if plen == 0:
            digit_ratios.append(0.0)
            upper_ratios.append(0.0)
            lower_ratios.append(0.0)
            symbol_ratios.append(0.0)
        else:
            digit_ratios.append(sum(ch.isdigit() for ch in pw) / plen)
            upper_ratios.append(sum(ch.isupper() for ch in pw) / plen)
            lower_ratios.append(sum(ch.islower() for ch in pw) / plen)
            symbol_ratios.append(sum(not ch.isalnum() for ch in pw) / plen)

    unique_domains = len(set(domains))
    domain_reuse_rate = 1.0 - (unique_domains / n)

    oov_log_rank = math.log10(10001.0)
    domain_log_ranks = []
    in_tranco_count = 0
    for dom in domains:
        key = dom.strip().lower()
        rank = tranco_ranks.get(key)
        if rank is not None:
            domain_log_ranks.append(math.log10(float(rank)))
            in_tranco_count += 1
        else:
            domain_log_ranks.append(oov_log_rank)

    in_tranco_ratio = in_tranco_count / n
    mean_domain_len = float(np.mean([len(d) for d in domains]))
    mean_username_len = float(np.mean([len(u) for u in usernames]))

    return [
        float(n),
        float(username_reuse_rate),
        float(max_username_share),
        float(unique_usernames),
        float(email_ratio),
        float(password_reuse_rate),
        float(np.mean(pw_lens)),
        float(np.std(pw_lens, ddof=0)),
        float(np.mean(pw_entropies)),
        float(np.std(pw_entropies, ddof=0)),
        float(np.mean(digit_ratios)),
        float(np.mean(upper_ratios)),
        float(np.mean(lower_ratios)),
        float(np.mean(symbol_ratios)),
        float(domain_reuse_rate),
        float(np.mean(domain_log_ranks)),
        float(in_tranco_ratio),
        mean_domain_len,
        mean_username_len,
    ]


def build_feature_matrix(dataset_path: Path, tranco_ranks: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    with dataset_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    vaults = payload["vaults"]
    features = [extract_vault_features(v["entries"], tranco_ranks) for v in vaults]
    labels = [int(v["label"]) for v in vaults]
    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if not np.all(np.isfinite(X)):
        raise ValueError(f"Non-finite values detected in feature matrix for {dataset_path}")
    return X, y


def make_models() -> dict[str, Any]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=SEED,
            n_jobs=-1,
        ),
        "GradientBoostedTrees": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            random_state=SEED,
        ),
    }


def summarize_metric(values: list[float], t_crit: float) -> tuple[float, float, list[float]]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    half_width = t_crit * std / math.sqrt(len(arr))
    return mean, std, [mean - half_width, mean + half_width]


def evaluate_dte(X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fpr_grid = np.linspace(0.0, 1.0, 201)
    t_crit = float(stats.t.ppf(0.975, df=N_FOLDS - 1))

    dte_results: dict[str, Any] = {}
    for model_name in ("LogisticRegression", "RandomForest", "GradientBoostedTrees"):
        acc_folds: list[float] = []
        auc_folds: list[float] = []
        tpr_folds: list[np.ndarray] = []
        imp_folds: list[np.ndarray] = []

        for train_idx, test_idx in skf.split(X, y):
            model = make_models()[model_name]
            model.fit(X[train_idx], y[train_idx])

            y_pred = model.predict(X[test_idx])
            y_prob = model.predict_proba(X[test_idx])[:, 1]

            acc_folds.append(float(accuracy_score(y[test_idx], y_pred)))
            auc_folds.append(float(roc_auc_score(y[test_idx], y_prob)))

            fpr, tpr, _ = roc_curve(y[test_idx], y_prob)
            interp_tpr = np.interp(fpr_grid, fpr, tpr)
            interp_tpr[0] = 0.0
            interp_tpr[-1] = 1.0
            tpr_folds.append(interp_tpr)

            if model_name == "LogisticRegression":
                coefs = np.abs(model.named_steps["clf"].coef_[0])
                total = float(np.sum(coefs))
                imp = coefs / total if total > 0.0 else np.zeros_like(coefs)
            else:
                imp = np.asarray(model.feature_importances_, dtype=np.float64)
            imp_folds.append(imp)

        acc_mean, acc_std, acc_ci95 = summarize_metric(acc_folds, t_crit)
        auc_mean, auc_std, auc_ci95 = summarize_metric(auc_folds, t_crit)

        tpr_mat = np.vstack(tpr_folds)
        mean_tpr = np.mean(tpr_mat, axis=0)
        std_tpr = np.std(tpr_mat, axis=0, ddof=1)

        imp_mat = np.vstack(imp_folds)
        imp_mean = np.mean(imp_mat, axis=0)
        imp_std = np.std(imp_mat, axis=0, ddof=1)

        feature_importances = {
            fname: {
                "mean": float(imp_mean[idx]),
                "std": float(imp_std[idx]),
            }
            for idx, fname in enumerate(FEATURE_NAMES)
        }

        dte_results[model_name] = {
            "accuracy_mean": acc_mean,
            "accuracy_std": acc_std,
            "accuracy_ci95": acc_ci95,
            "accuracy_folds": acc_folds,
            "roc_auc_mean": auc_mean,
            "roc_auc_std": auc_std,
            "roc_auc_ci95": auc_ci95,
            "roc_auc_folds": auc_folds,
            "roc_curve": {
                "fpr": [float(v) for v in fpr_grid],
                "mean_tpr": [float(v) for v in mean_tpr],
                "std_tpr": [float(v) for v in std_tpr],
            },
            "feature_importances": feature_importances,
        }
    return dte_results


def configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = FIGURES_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_comparison(results: dict[str, Any]) -> None:
    configure_ieee_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.15), sharey=True)

    colors = {
        "LogisticRegression": "#0072B2",
        "RandomForest": "#D55E00",
        "GradientBoostedTrees": "#009E73",
    }
    linestyles = {
        "LogisticRegression": "-",
        "RandomForest": "--",
        "GradientBoostedTrees": "-.",
    }
    panels = [
        ("entry", "(a) Entry-Level DTE (Independent Entries)"),
        ("vault", "(b) Vault-Level DTE (Correlated Vault)"),
    ]

    for ax, (dte_key, title) in zip(axes, panels):
        dte_res = results[dte_key]
        for model_name in ("LogisticRegression", "RandomForest", "GradientBoostedTrees"):
            m = dte_res[model_name]
            fpr = np.asarray(m["roc_curve"]["fpr"])
            mean_tpr = np.asarray(m["roc_curve"]["mean_tpr"])
            std_tpr = np.asarray(m["roc_curve"]["std_tpr"])
            lower = np.clip(mean_tpr - std_tpr, 0.0, 1.0)
            upper = np.clip(mean_tpr + std_tpr, 0.0, 1.0)

            label = (
                f"{MODEL_DISPLAY[model_name]} "
                f"(AUC = {m['roc_auc_mean']:.3f} $\\pm$ {m['roc_auc_std']:.3f})"
            )
            ax.plot(
                fpr,
                mean_tpr,
                color=colors[model_name],
                linestyle=linestyles[model_name],
                linewidth=1.5,
                label=label,
            )
            ax.fill_between(fpr, lower, upper, color=colors[model_name], alpha=0.16)

        ax.plot([0, 1], [0, 1], linestyle=":", color="#555555", linewidth=1.1, label="Random Guess (AUC = 0.500)")
        ax.set_title(title, pad=6)
        ax.set_xlabel("False Positive Rate")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    axes[0].set_ylabel("True Positive Rate")
    fig.tight_layout(w_pad=1.6)
    save_figure(fig, "fig_roc_comparison")


def plot_feature_importance(results: dict[str, Any]) -> None:
    configure_ieee_style()
    entry_imp = results["entry"]["RandomForest"]["feature_importances"]
    vault_imp = results["vault"]["RandomForest"]["feature_importances"]

    ranked = sorted(
        FEATURE_NAMES,
        key=lambda f: max(entry_imp[f]["mean"], vault_imp[f]["mean"]),
        reverse=True,
    )[:10]

    ranked_plot = list(reversed(ranked))
    labels = [FEATURE_LABELS[f] for f in ranked_plot]
    entry_means = [entry_imp[f]["mean"] for f in ranked_plot]
    entry_stds = [entry_imp[f]["std"] for f in ranked_plot]
    vault_means = [vault_imp[f]["mean"] for f in ranked_plot]
    vault_stds = [vault_imp[f]["std"] for f in ranked_plot]

    y_pos = np.arange(len(ranked_plot))
    bar_h = 0.36

    fig, ax = plt.subplots(figsize=(7.16, 3.7))
    ax.barh(
        y_pos + bar_h / 2,
        entry_means,
        height=bar_h,
        xerr=entry_stds,
        capsize=2.2,
        color="#D55E00",
        alpha=0.88,
        label="Entry-Level DTE (RF)",
        error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
    )
    ax.barh(
        y_pos - bar_h / 2,
        vault_means,
        height=bar_h,
        xerr=vault_stds,
        capsize=2.2,
        color="#0072B2",
        alpha=0.88,
        label="Vault-Level DTE (RF)",
        error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Random Forest Feature Importance (Mean $\\pm$ 1 SD across 10 Folds)")
    ax.set_title("Top-10 Distinguishing Vault Features: Entry-Level vs. Vault-Level DTE", pad=7)
    ax.grid(True, axis="x", linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    fig.tight_layout()
    save_figure(fig, "fig_feature_importance")


def plot_systems_bench(bench_path: Path) -> None:
    configure_ieee_style()
    with bench_path.open("r", encoding="utf-8") as handle:
        bench = json.load(handle)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.1))

    # Panel (a): DTE encode, DTE decode, XChaCha20 XOR in microseconds
    ops = ["DTE Encode", "DTE Decode", "XChaCha20 XOR"]
    entry_medians = [
        bench["entry_dte"]["encode"]["median_us"],
        bench["entry_dte"]["decode"]["median_us"],
        bench["xchacha20_xor"]["entry_seed_bytes"]["median_us"],
    ]
    entry_means = [
        bench["entry_dte"]["encode"]["mean_us"],
        bench["entry_dte"]["decode"]["mean_us"],
        bench["xchacha20_xor"]["entry_seed_bytes"]["mean_us"],
    ]
    vault_medians = [
        bench["vault_dte"]["encode"]["median_us"],
        bench["vault_dte"]["decode"]["median_us"],
        bench["xchacha20_xor"]["vault_seed_bytes"]["median_us"],
    ]
    vault_means = [
        bench["vault_dte"]["encode"]["mean_us"],
        bench["vault_dte"]["decode"]["mean_us"],
        bench["xchacha20_xor"]["vault_seed_bytes"]["mean_us"],
    ]

    x = np.arange(len(ops))
    width = 0.34
    bars_entry = ax1.bar(
        x - width / 2,
        entry_medians,
        width=width,
        color="#D55E00",
        alpha=0.86,
        label="Entry-Level DTE (Median)",
    )
    bars_vault = ax1.bar(
        x + width / 2,
        vault_medians,
        width=width,
        color="#0072B2",
        alpha=0.86,
        label="Vault-Level DTE (Median)",
    )
    ax1.scatter(
        x - width / 2,
        entry_means,
        color="#222222",
        marker="D",
        s=18,
        zorder=5,
        label="Mean",
    )
    ax1.scatter(
        x + width / 2,
        vault_means,
        color="#222222",
        marker="D",
        s=18,
        zorder=5,
    )

    for bar, mean_val in zip(bars_entry, entry_means):
        top = max(bar.get_height(), mean_val)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.5,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )
    for bar, mean_val in zip(bars_vault, vault_means):
        top = max(bar.get_height(), mean_val)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.5,
            f"{bar.get_height():.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(ops)
    ax1.set_ylabel("Latency ($\\mu$s)")
    ax1.set_title("(a) DTE & Stream-Cipher Primitives", pad=6)
    ax1.set_ylim(0, max(entry_means + vault_means) * 1.28)
    ax1.grid(True, axis="y", linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

    # Panel (b): Full unlock latency (Real vs. Decoy) in milliseconds
    unlock_labels = ["Real Key\n(Vault-Level DTE)", "Decoy Key\n(Vault-Level DTE)"]
    unlock_means = [
        bench["full_unlock"]["real"]["mean_ms"],
        bench["full_unlock"]["decoy"]["mean_ms"],
    ]
    unlock_stds = [
        bench["full_unlock"]["real"]["std_dev_ms"],
        bench["full_unlock"]["decoy"]["std_dev_ms"],
    ]
    x2 = np.arange(len(unlock_labels))
    bars_u = ax2.bar(
        x2,
        unlock_means,
        yerr=unlock_stds,
        width=0.45,
        capsize=4,
        color=["#009E73", "#56B4E9"],
        alpha=0.88,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
    )
    for bar, mean_val, std_val in zip(bars_u, unlock_means, unlock_stds):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            mean_val + std_val + 4.0,
            f"{mean_val:.1f} $\\pm$ {std_val:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    vault_size = bench["sizes_bytes"]["vault_file_bytes"]
    kdf_m_mib = bench["workload"]["kdf_params"]["m_kib"] // 1024
    kdf_t = bench["workload"]["kdf_params"]["t"]
    kdf_p = bench["workload"]["kdf_params"]["p"]
    ax2.text(
        0.5,
        0.16,
        f"Argon2id ({kdf_m_mib} MiB, t={kdf_t}, p={kdf_p}) dominates (>99.99%)\n"
        f"Constant Vault Size: {vault_size:,} B",
        transform=ax2.transAxes,
        ha="center",
        va="center",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#BBBBBB"},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(unlock_labels)
    ax2.set_ylabel("Full Unlock Latency (ms)")
    ax2.set_title("(b) End-to-End Vault Unlock Latency", pad=6)
    ax2.set_ylim(0, max(unlock_means) * 1.28)
    ax2.grid(True, axis="y", linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    save_figure(fig, "fig_systems_bench")


def print_summary(results: dict[str, Any]) -> None:
    print("\n=== ML Distinguisher Evaluation Summary (10-fold Stratified CV) ===")
    header = (
        f"{'DTE':<8} {'Classifier':<22} "
        f"{'Accuracy (Mean ± SD)':<24} {'Acc 95% CI':<20} "
        f"{'ROC-AUC (Mean ± SD)':<24} {'AUC 95% CI':<20}"
    )
    print(header)
    print("-" * len(header))
    for dte_key in ("entry", "vault"):
        for model_name in ("LogisticRegression", "RandomForest", "GradientBoostedTrees"):
            m = results[dte_key][model_name]
            acc_str = f"{m['accuracy_mean']:.4f} ± {m['accuracy_std']:.4f}"
            acc_ci = f"[{m['accuracy_ci95'][0]:.4f}, {m['accuracy_ci95'][1]:.4f}]"
            auc_str = f"{m['roc_auc_mean']:.4f} ± {m['roc_auc_std']:.4f}"
            auc_ci = f"[{m['roc_auc_ci95'][0]:.4f}, {m['roc_auc_ci95'][1]:.4f}]"
            print(f"{dte_key:<8} {model_name:<22} {acc_str:<24} {acc_ci:<20} {auc_str:<24} {auc_ci:<20}")

    print("\n=== Top-5 Random Forest Distinguishing Features ===")
    for dte_key in ("entry", "vault"):
        imp = results[dte_key]["RandomForest"]["feature_importances"]
        top5 = sorted(imp.items(), key=lambda kv: kv[1]["mean"], reverse=True)[:5]
        print(f"\n[{dte_key} DTE]")
        for fname, vals in top5:
            print(f"  - {fname:<24} {vals['mean']:.4f} ± {vals['std']:.4f}")


def main() -> None:
    tranco_ranks = load_tranco_ranks(TRANCO_CSV)
    print(f"[init] Loaded {len(tranco_ranks)} Tranco domains from {TRANCO_CSV}")

    entry_json = generate_dataset("entry", EVAL_DATA_DIR / "entry_vaults.json")
    vault_json = generate_dataset("vault", EVAL_DATA_DIR / "vault_vaults.json")

    print("[features] Extracting vault-level statistical features...")
    X_entry, y_entry = build_feature_matrix(entry_json, tranco_ranks)
    X_vault, y_vault = build_feature_matrix(vault_json, tranco_ranks)
    print(f"[features] entry={X_entry.shape}, vault={X_vault.shape}")

    print("[eval] Running 10-fold stratified cross-validation...")
    results = {
        "entry": evaluate_dte(X_entry, y_entry),
        "vault": evaluate_dte(X_vault, y_vault),
    }

    t_crit = float(stats.t.ppf(0.975, df=N_FOLDS - 1))
    payload = {
        "metadata": {
            "seed": SEED,
            "count_per_class": COUNT_PER_CLASS,
            "total_vaults_per_dte": COUNT_PER_CLASS * 2,
            "n_folds": N_FOLDS,
            "kdf": KDF_MODE,
            "t_crit_95": t_crit,
            "feature_names": FEATURE_NAMES,
        },
        "results": results,
    }

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_OUT.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"[output] Saved metrics -> {METRICS_OUT}")

    print("[figures] Generating IEEE figures...")
    plot_roc_comparison(results)
    plot_feature_importance(results)
    plot_systems_bench(BENCH_JSON)
    print(f"[figures] Saved figures -> {FIGURES_DIR}")

    print_summary(results)


if __name__ == "__main__":
    main()
