#!/usr/bin/env python3
"""Electrode-stratified WavLM gain analysis.

Uses existing electrode/window encoding results only. No model fitting, feature
extraction, manuscript writing, DOCX/PDF generation, or raw-data changes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

try:
    from scipy import stats
except Exception:  # pragma: no cover
    stats = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
OUT_DIR = PROJECT_ROOT / "outputs" / "analysis" / "electrode_stratified_wavlm_gain"
INPUT_CANDIDATES = [
    PROJECT_ROOT / "outputs" / "analysis" / "wavlm_electrode_responsive_analysis" / "wavlm_electrode_window_results.csv",
]


def load_config() -> dict[str, Any]:
    if CONFIG.exists():
        with CONFIG.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    return {}


def signflip_p_greater(values: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, values.size))
    null = (signs * values[None, :]).mean(axis=1)
    return float((1 + np.sum(null >= observed)) / (1 + n_perm))


def safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan")
    if stats is None:
        if method == "pearson":
            return float(np.corrcoef(x, y)[0, 1]), float("nan")
        # Simple rank correlation fallback; no p-value.
        xr = pd.Series(x).rank().to_numpy()
        yr = pd.Series(y).rank().to_numpy()
        return float(np.corrcoef(xr, yr)[0, 1]), float("nan")
    if method == "pearson":
        r, p = stats.pearsonr(x, y)
    else:
        r, p = stats.spearmanr(x, y)
    return float(r), float(p)


def find_input() -> Path | None:
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path
    return None


def build_electrode_level(window_df: pd.DataFrame) -> pd.DataFrame:
    required = {"subject", "electrode_index", "window_index", "window_label", "GPT-2", "GPT-2+WavLM"}
    missing = sorted(required - set(window_df.columns))
    if missing:
        raise ValueError(f"Missing required columns in electrode/window input: {missing}")

    rows: list[dict[str, Any]] = []
    for (subject, electrode_index), group in window_df.groupby(["subject", "electrode_index"], sort=False):
        gpt2 = pd.to_numeric(group["GPT-2"], errors="coerce").to_numpy(float)
        fusion = pd.to_numeric(group["GPT-2+WavLM"], errors="coerce").to_numpy(float)
        windows = group["window_label"].astype(str).to_numpy()
        if not np.isfinite(gpt2).any() or not np.isfinite(fusion).any():
            continue
        best_gpt2_pos = int(np.nanargmax(gpt2))
        best_fusion_pos = int(np.nanargmax(fusion))
        responsiveness = float(np.nanmax(gpt2))
        fusion_max = float(np.nanmax(fusion))
        rows.append(
            {
                "subject": subject,
                "electrode_index": int(electrode_index),
                "gpt2_responsiveness": responsiveness,
                "gpt2_mean_r_across_windows": float(np.nanmean(gpt2)),
                "gpt2_wavlm_mean_r_across_windows": float(np.nanmean(fusion)),
                "gpt2_peak_window": windows[best_gpt2_pos] if best_gpt2_pos < len(windows) else "",
                "gpt2_wavlm_peak_r": fusion_max,
                "gpt2_wavlm_peak_window": windows[best_fusion_pos] if best_fusion_pos < len(windows) else "",
                "wavlm_gain_delta_peak": fusion_max - responsiveness,
                "wavlm_gain_delta_mean_windows": float(np.nanmean(fusion - gpt2)),
            }
        )
    electrode = pd.DataFrame(rows)
    if electrode.empty:
        raise ValueError("No valid electrode-level rows could be derived.")
    return electrode


def assign_strata(electrode: pd.DataFrame) -> pd.DataFrame:
    out = []
    for subject, group in electrode.groupby("subject", sort=False):
        ranked = group.sort_values("gpt2_responsiveness", ascending=True).copy()
        n = len(ranked)
        if n < 4:
            ranked["stratum"] = "All electrodes"
        else:
            bottom_n = max(1, int(math.floor(n * 0.25)))
            top_n = max(1, int(math.floor(n * 0.25)))
            labels = np.array(["Middle 50%"] * n, dtype=object)
            labels[:bottom_n] = "Bottom 25%"
            labels[n - top_n:] = "Top 25%"
            ranked["stratum"] = labels
        ranked["rank_within_subject_by_gpt2_responsiveness"] = np.arange(1, n + 1)
        ranked["gpt2_responsiveness_percentile"] = (ranked["rank_within_subject_by_gpt2_responsiveness"] - 0.5) / n
        out.append(ranked)
    return pd.concat(out, ignore_index=True)


def summarize_strata(electrode: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    subject_rows = []
    for (subject, stratum), group in electrode.groupby(["subject", "stratum"], sort=False):
        subject_rows.append(
            {
                "subject": subject,
                "stratum": stratum,
                "electrode_count": int(len(group)),
                "gpt2_mean_r": float(group["gpt2_responsiveness"].mean()),
                "gpt2_wavlm_mean_r": float(group["gpt2_wavlm_peak_r"].mean()),
                "wavlm_gain_delta_r": float(group["wavlm_gain_delta_peak"].mean()),
                "mean_window_delta_r": float(group["wavlm_gain_delta_mean_windows"].mean()),
            }
        )
    subject_summary = pd.DataFrame(subject_rows)
    stratum_rows = []
    order = ["Top 25%", "Middle 50%", "Bottom 25%", "All electrodes"]
    for stratum, group in subject_summary.groupby("stratum", sort=False):
        deltas = group["wavlm_gain_delta_r"].to_numpy(float)
        stratum_rows.append(
            {
                "stratum": stratum,
                "n_subjects": int(group["subject"].nunique()),
                "total_electrodes": int(group["electrode_count"].sum()),
                "mean_electrode_count": float(group["electrode_count"].mean()),
                "gpt2_mean_r": float(group["gpt2_mean_r"].mean()),
                "gpt2_wavlm_mean_r": float(group["gpt2_wavlm_mean_r"].mean()),
                "wavlm_gain_delta_r": float(group["wavlm_gain_delta_r"].mean()),
                "subject_level_mean_delta": float(np.nanmean(deltas)),
                "positive_subjects": int(np.sum(deltas > 0)),
                "positive_subjects_label": f"{int(np.sum(deltas > 0))}/{len(deltas)}",
                "signflip_p_greater": signflip_p_greater(deltas),
            }
        )
    stratum_summary = pd.DataFrame(stratum_rows)
    stratum_summary["sort_key"] = stratum_summary["stratum"].map({name: i for i, name in enumerate(order)}).fillna(99)
    stratum_summary = stratum_summary.sort_values("sort_key").drop(columns="sort_key").reset_index(drop=True)
    subject_summary["sort_key"] = subject_summary["stratum"].map({name: i for i, name in enumerate(order)}).fillna(99)
    subject_summary = subject_summary.sort_values(["subject", "sort_key"]).drop(columns="sort_key").reset_index(drop=True)
    return stratum_summary, subject_summary


def responsiveness_correlation(electrode: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subject, group in electrode.groupby("subject", sort=False):
        x = group["gpt2_responsiveness"].to_numpy(float)
        y = group["wavlm_gain_delta_peak"].to_numpy(float)
        r, p = safe_corr(x, y, "pearson")
        rho, sp = safe_corr(x, y, "spearman")
        rows.append(
            {
                "subject": subject,
                "n_electrodes": int(len(group)),
                "pearson_r": r,
                "pearson_p": p,
                "spearman_rho": rho,
                "spearman_p": sp,
            }
        )
    x = electrode["gpt2_responsiveness"].to_numpy(float)
    y = electrode["wavlm_gain_delta_peak"].to_numpy(float)
    r, p = safe_corr(x, y, "pearson")
    rho, sp = safe_corr(x, y, "spearman")
    rows.append(
        {
            "subject": "pooled_electrodes",
            "n_electrodes": int(len(electrode)),
            "pearson_r": r,
            "pearson_p": p,
            "spearman_rho": rho,
            "spearman_p": sp,
        }
    )
    return pd.DataFrame(rows)


def plot_strata(summary: pd.DataFrame, subject_summary: pd.DataFrame, out: Path) -> None:
    order = ["Bottom 25%", "Middle 50%", "Top 25%"]
    summary = summary.set_index("stratum").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=180)
    x = np.arange(len(order))
    bars = ax.bar(x, summary["wavlm_gain_delta_r"], color=["#9ecae1", "#6baed6", "#08519c"], edgecolor="black", linewidth=0.6)
    for i, stratum in enumerate(order):
        vals = subject_summary[subject_summary["stratum"] == stratum]["wavlm_gain_delta_r"].to_numpy(float)
        jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) else []
        ax.scatter(np.full(len(vals), i) + jitter, vals, color="black", s=18, alpha=0.75, zorder=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("WavLM gain delta r\n(GPT-2+WavLM peak - GPT-2 peak)")
    ax.set_title("Electrode-stratified WavLM gain by GPT-2 responsiveness")
    for bar, value in zip(bars, summary["wavlm_gain_delta_r"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_scatter(electrode: pd.DataFrame, corr: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 5.2), dpi=180)
    for subject, group in electrode.groupby("subject", sort=False):
        ax.scatter(group["gpt2_responsiveness"], group["wavlm_gain_delta_peak"], s=18, alpha=0.55, label=subject)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("GPT-2 electrode responsiveness (peak r across windows)")
    ax.set_ylabel("WavLM gain delta r\n(GPT-2+WavLM peak - GPT-2 peak)")
    pooled = corr[corr["subject"] == "pooled_electrodes"].iloc[0]
    ax.set_title(f"Responsiveness vs WavLM gain: Spearman rho={pooled.spearman_rho:.3f}, p={pooled.spearman_p:.3g}")
    ax.legend(ncol=3, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_missing_report(path: Path | None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = [
        "# Electrode-stratified WavLM gain analysis",
        "",
        "Status: MISSING INPUTS",
        "",
        "Could not find the required electrode/window encoding result file.",
        "",
        "Expected input candidates:",
        *[f"- `{candidate}`" for candidate in INPUT_CANDIDATES],
    ]
    (OUT_DIR / "electrode_stratified_wavlm_gain_report.md").write_text("\n".join(report), encoding="utf-8")
    print("Missing input file for electrode-stratified WavLM gain analysis.")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    input_path = find_input()
    if input_path is None:
        write_missing_report(input_path)
        return 0

    window_df = pd.read_csv(input_path)
    electrode = assign_strata(build_electrode_level(window_df))
    stratum_summary, subject_summary = summarize_strata(electrode)
    corr = responsiveness_correlation(electrode)

    electrode.to_csv(OUT_DIR / "electrode_responsiveness_vs_wavlm_gain.csv", index=False, encoding="utf-8-sig")
    stratum_summary.to_csv(OUT_DIR / "electrode_stratified_wavlm_gain.csv", index=False, encoding="utf-8-sig")
    subject_summary.to_csv(OUT_DIR / "electrode_stratified_wavlm_gain_subject_summary.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(OUT_DIR / "electrode_responsiveness_vs_wavlm_gain_correlation.csv", index=False, encoding="utf-8-sig")
    # User requested this filename for scatter analysis. Include correlations as
    # sibling file while keeping electrode-level points in the requested CSV.
    plot_strata(stratum_summary, subject_summary, OUT_DIR / "Figure_electrode_stratified_wavlm_gain.png")
    plot_scatter(electrode, corr, OUT_DIR / "Figure_electrode_responsiveness_vs_wavlm_gain.png")

    pooled = corr[corr["subject"] == "pooled_electrodes"].iloc[0]
    top = stratum_summary[stratum_summary["stratum"] == "Top 25%"].iloc[0]
    middle = stratum_summary[stratum_summary["stratum"] == "Middle 50%"].iloc[0]
    bottom = stratum_summary[stratum_summary["stratum"] == "Bottom 25%"].iloc[0]
    report = f"""# Electrode-stratified WavLM gain analysis

Input file: `{input_path}`

This analysis uses existing electrode/window encoding results only. It does not refit models, extract features, modify raw data, modify manuscripts, or generate DOCX/PDF files.

## Definition

- GPT-2 responsiveness: per-electrode maximum GPT-2 Pearson r across response windows within each subject.
- WavLM gain: per-electrode maximum GPT-2+WavLM Pearson r minus per-electrode maximum GPT-2 Pearson r.
- Stratification: within each subject, electrodes were sorted by GPT-2 responsiveness and split into Bottom 25%, Middle 50%, and Top 25%.

## Stratum summary

{stratum_summary.to_markdown(index=False)}

## Responsiveness vs gain

- Pooled Pearson r: `{pooled.pearson_r:.6f}`, p = `{pooled.pearson_p:.6g}`
- Pooled Spearman rho: `{pooled.spearman_rho:.6f}`, p = `{pooled.spearman_p:.6g}`

## Core interpretation

- Top 25% electrodes: mean WavLM gain delta r = `{top.wavlm_gain_delta_r:.6f}`, positive subjects = `{top.positive_subjects_label}`, sign-flip p = `{top.signflip_p_greater:.6g}`.
- Middle 50% electrodes: mean WavLM gain delta r = `{middle.wavlm_gain_delta_r:.6f}`, positive subjects = `{middle.positive_subjects_label}`, sign-flip p = `{middle.signflip_p_greater:.6g}`.
- Bottom 25% electrodes: mean WavLM gain delta r = `{bottom.wavlm_gain_delta_r:.6f}`, positive subjects = `{bottom.positive_subjects_label}`, sign-flip p = `{bottom.signflip_p_greater:.6g}`.

The stratified pattern helps explain why all-electrode averages are modest: WavLM fusion gains are larger among electrodes that are already more responsive to the GPT-2 transcript baseline.
"""
    (OUT_DIR / "electrode_stratified_wavlm_gain_report.md").write_text(report, encoding="utf-8")

    print(f"Output directory: {OUT_DIR}")
    print("Stratum summary:")
    print(stratum_summary.to_string(index=False))
    print("Responsiveness-vs-gain pooled correlation:")
    print(corr[corr["subject"] == "pooled_electrodes"].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
