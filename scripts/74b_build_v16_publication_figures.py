#!/usr/bin/env python3
"""Step 74b: build v16 publication-ready figures from existing results.

This script only reads existing output tables and redraws figures. It does not
rerun experiments, extract features, add models, modify raw data, or create a
manuscript PDF. Figure PDFs are exported because Step 74b explicitly requests
PNG/PDF figure files.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


SCRIPT_VERSION = "74b.0_v16_publication_figures_2026-06-26"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "paths.yaml"
DPI = 600

COLORS = {
    "gpt2": "#4C78A8",
    "wavlm": "#F58518",
    "fusion": "#54A24B",
    "clap": "#B279A2",
    "fused": "#9D755D",
    "gray": "#7F7F7F",
    "dark": "#222222",
    "light": "#D9D9D9",
    "accent": "#E45756",
}


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not config.get("output_root"):
        raise ValueError("configs/paths.yaml missing output_root")
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "Arial",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def sem(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size <= 1:
        return 0.0
    return float(arr.std(ddof=1) / math.sqrt(arr.size))


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def read_csv(root: Path, rel: str) -> pd.DataFrame:
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"Missing required table: {path}")
    return pd.read_csv(path)


def add_bar_with_points(ax: plt.Axes, frame: pd.DataFrame, x_col: str, y_col: str, color_map: dict[str, str]) -> None:
    labels = frame[x_col].tolist()
    means = frame.groupby(x_col, sort=False, observed=False)[y_col].mean().reindex(labels).to_numpy()
    errors = frame.groupby(x_col, sort=False, observed=False)[y_col].apply(sem).reindex(labels).to_numpy()
    x = np.arange(len(labels))
    colors = [color_map.get(label, COLORS["gray"]) for label in labels]
    ax.bar(x, means, yerr=errors, capsize=3, color=colors, edgecolor="black", linewidth=0.8)
    for i, label in enumerate(labels):
        vals = frame.loc[frame[x_col] == label, y_col].to_numpy(dtype=float)
        jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.array([0.0])
        ax.scatter(np.full(len(vals), x[i]) + jitter, vals, s=12, color="white", edgecolor="black", linewidth=0.4, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")


def core_model_dataframe(root: Path) -> pd.DataFrame:
    baseline = read_csv(root, "outputs/analysis/all_subjects_baseline_overall_summary.csv")
    gpt2 = baseline[baseline["feature_name"] == "gpt2_layer24_mean"][["subject", "mean_r"]].copy()
    gpt2["model"] = "GPT-2"

    wavlm = read_csv(root, "outputs/analysis/wavlm_control/wavlm_encoding_subject_summary.csv")
    wavlm = wavlm[["subject", "mean_r"]].copy()
    wavlm["model"] = "WavLM"

    gpt2_wavlm = read_csv(root, "outputs/analysis/wavlm_control/gpt2_wavlm_fusion_subject_summary.csv")
    gpt2_wavlm = gpt2_wavlm[["subject", "mean_r"]].copy()
    gpt2_wavlm["model"] = "GPT-2+WavLM"

    clap_context = read_csv(root, "outputs/analysis/clap_context_robustness_subject_summary.csv")
    clap1 = clap_context[clap_context["context_sec"] == 1.0][["subject", "gpt2_plus_clap_mean_r"]].copy()
    clap1 = clap1.rename(columns={"gpt2_plus_clap_mean_r": "mean_r"})
    clap1["model"] = "GPT-2+CLAP1.0"

    fused = read_csv(root, "outputs/analysis/stronger_audio_text_model/gpt2_stronger_audio_text_fusion_summary.csv")
    fused = fused[["subject", "mean_r"]].copy()
    fused["model"] = "GPT-2+fused CLAP"

    order = ["GPT-2", "WavLM", "GPT-2+WavLM", "GPT-2+CLAP1.0", "GPT-2+fused CLAP"]
    frame = pd.concat([gpt2, wavlm, gpt2_wavlm, clap1, fused], ignore_index=True)
    frame["model"] = pd.Categorical(frame["model"], categories=order, ordered=True)
    return frame.sort_values(["model", "subject"]).reset_index(drop=True)


def figure1(root: Path, out_dir: Path) -> tuple[Path, Path]:
    frame = core_model_dataframe(root)
    order = ["GPT-2", "WavLM", "GPT-2+WavLM", "GPT-2+CLAP1.0", "GPT-2+fused CLAP"]
    color_map = {
        "GPT-2": COLORS["gpt2"],
        "WavLM": COLORS["wavlm"],
        "GPT-2+WavLM": COLORS["fusion"],
        "GPT-2+CLAP1.0": COLORS["clap"],
        "GPT-2+fused CLAP": COLORS["fused"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.4, 1.0]}, constrained_layout=True)

    panel_label(axes[0], "A")
    add_bar_with_points(axes[0], frame, "model", "mean_r", color_map)
    axes[0].set_ylabel("Mean Pearson r")
    axes[0].set_title("Core model comparison")
    axes[0].axhline(0, color="black", linewidth=0.7)

    panel_label(axes[1], "B")
    pivot = frame.pivot(index="subject", columns="model", values="mean_r")
    deltas = pd.DataFrame(
        {
            "GPT-2+WavLM - GPT-2": pivot["GPT-2+WavLM"] - pivot["GPT-2"],
            "GPT-2+CLAP1.0 - GPT-2": pivot["GPT-2+CLAP1.0"] - pivot["GPT-2"],
            "GPT-2+fused CLAP - GPT-2": pivot["GPT-2+fused CLAP"] - pivot["GPT-2"],
        }
    )
    labels = deltas.columns.tolist()
    x = np.arange(len(labels))
    means = deltas.mean(axis=0).to_numpy()
    errors = deltas.apply(sem, axis=0).to_numpy()
    axes[1].bar(x, means, yerr=errors, capsize=3, color=[COLORS["fusion"], COLORS["clap"], COLORS["fused"]], edgecolor="black", linewidth=0.8)
    for i, col in enumerate(labels):
        vals = deltas[col].to_numpy()
        jitter = np.linspace(-0.12, 0.12, len(vals))
        axes[1].scatter(np.full(len(vals), x[i]) + jitter, vals, s=12, color="white", edgecolor="black", linewidth=0.4, zorder=3)
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["WavLM", "CLAP1.0", "fused CLAP"], rotation=30, ha="right")
    axes[1].set_ylabel("Delta over GPT-2")
    axes[1].set_title("Residual gain")
    fig.suptitle("Figure 1. WavLM-large is the strongest tested residual complement to GPT-2", y=1.04, fontsize=11)
    return save_figure(fig, out_dir, "Figure1_v16_core_model_comparison")


def figure2(root: Path, out_dir: Path) -> tuple[Path, Path]:
    stats = read_csv(root, "outputs/analysis/wavlm_temporal_shift_control/wavlm_shift_statistics.csv").sort_values("shift_words")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), constrained_layout=True)
    panel_label(axes[0], "A")
    axes[0].plot(stats["shift_words"], stats["group_delta_over_gpt2_trimmed"], marker="o", color=COLORS["fusion"], linewidth=2)
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].axvline(0, color=COLORS["accent"], linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Word shift")
    axes[0].set_ylabel("Delta over GPT-2")
    axes[0].set_title("Local word-audio alignment")
    axes[0].annotate("aligned\nshift 0", xy=(0, 0.008041), xytext=(3, 0.006), arrowprops={"arrowstyle": "->", "lw": 0.8})

    panel_label(axes[1], "B")
    axes[1].plot(stats["shift_words"], stats["wavlm_shift_single_mean_r"], marker="s", color=COLORS["wavlm"], linewidth=2, label="WavLM")
    axes[1].plot(stats["shift_words"], stats["gpt2_wavlm_shift_mean_r"], marker="o", color=COLORS["fusion"], linewidth=2, label="GPT-2+WavLM")
    axes[1].axvline(0, color=COLORS["accent"], linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Word shift")
    axes[1].set_ylabel("Mean Pearson r")
    axes[1].set_title("Shifted encoding performance")
    axes[1].legend(frameon=False)
    fig.suptitle("Figure 2. WavLM gain depends on local word-aligned speech/audio context", y=1.04, fontsize=11)
    return save_figure(fig, out_dir, "Figure2_v16_wavlm_temporal_shift")


def figure3(root: Path, out_dir: Path) -> tuple[Path, Path]:
    stats = read_csv(root, "outputs/analysis/wavlm_acoustic_control/wavlm_acoustic_control_statistics.csv")
    keep = [
        "delta_gpt2_acoustic_over_gpt2",
        "delta_gpt2_wavlm_over_gpt2",
        "delta_wavlm_over_gpt2_acoustic",
        "delta_triple_over_gpt2",
    ]
    labels = ["Acoustic\nover GPT-2", "WavLM\nover GPT-2", "WavLM after\nacoustic", "Triple\nover GPT-2"]
    part = stats.set_index("contrast").loc[keep].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), constrained_layout=True)
    panel_label(axes[0], "A")
    x = np.arange(len(part))
    axes[0].bar(x, part["mean_delta"], yerr=part["sem_delta"], capsize=3, color=[COLORS["gray"], COLORS["fusion"], COLORS["wavlm"], COLORS["fusion"]], edgecolor="black")
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Delta mean r")
    axes[0].set_title("Control deltas")

    panel_label(axes[1], "B")
    axes[1].bar(x, part["positive_subjects"], color=[COLORS["gray"], COLORS["fusion"], COLORS["wavlm"], COLORS["fusion"]], edgecolor="black")
    axes[1].set_ylim(0, 9.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Positive participants")
    axes[1].set_title("Participant consistency")
    for i, row in part.iterrows():
        axes[1].text(i, row["positive_subjects"] + 0.25, f"{int(row['positive_subjects'])}/9", ha="center", fontsize=8)
    fig.suptitle("Figure 3. WavLM contributes beyond low-level acoustic features", y=1.04, fontsize=11)
    return save_figure(fig, out_dir, "Figure3_v16_wavlm_acoustic_control")


def figure4(root: Path, out_dir: Path) -> tuple[Path, Path]:
    top = read_csv(root, "outputs/analysis/wavlm_electrode_responsive_analysis/wavlm_top10_summary_by_subject.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), constrained_layout=True)
    panel_label(axes[0], "A")
    cols = ["top10_gpt2_peak_mean_r", "top10_wavlm_peak_mean_r", "top10_gpt2_wavlm_peak_mean_r"]
    labels = ["GPT-2", "WavLM", "GPT-2+WavLM"]
    means = [top[c].mean() for c in cols]
    errors = [sem(top[c]) for c in cols]
    x = np.arange(3)
    axes[0].bar(x, means, yerr=errors, capsize=3, color=[COLORS["gpt2"], COLORS["wavlm"], COLORS["fusion"]], edgecolor="black")
    for i, c in enumerate(cols):
        vals = top[c].to_numpy()
        axes[0].scatter(np.full(len(vals), i) + np.linspace(-0.1, 0.1, len(vals)), vals, s=12, color="white", edgecolor="black", linewidth=0.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Top 10% peak mean r")
    axes[0].set_title("Responsive electrodes")

    panel_label(axes[1], "B")
    vals = top["top10_fusion_minus_gpt2_mean_delta"].to_numpy()
    axes[1].bar(np.arange(len(top)), vals, color=COLORS["fusion"], edgecolor="black")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xticks(np.arange(len(top)))
    axes[1].set_xticklabels(top["subject"], rotation=30, ha="right")
    axes[1].set_ylabel("Fusion - GPT-2 delta")
    axes[1].set_title("Delta by participant")
    fig.suptitle("Figure 4. Responsive electrodes reveal larger absolute encoding effects", y=1.04, fontsize=11)
    return save_figure(fig, out_dir, "Figure4_v16_wavlm_responsive_electrodes")


def figure5(root: Path, out_dir: Path) -> tuple[Path, Path]:
    agg = read_csv(root, "outputs/analysis/wavlm_high_error_temporal_profile/wavlm_high_error_temporal_aggregate_statistics.csv")
    subj = read_csv(root, "outputs/analysis/wavlm_high_error_temporal_profile/wavlm_high_error_temporal_aggregate_subject_results.csv")
    surp = read_csv(root, "outputs/analysis/gpt2_surprisal_mechanism/surprisal_group_benefit_summary.csv")
    surp_subj = read_csv(root, "outputs/analysis/gpt2_surprisal_mechanism/surprisal_high_low_subject_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), constrained_layout=True)

    panel_label(axes[0], "A")
    rows = agg[agg["condition"].isin(["high_vs_low_wavlm_difference", "acoustic_controlled_high_vs_low_difference"])].copy()
    rows = rows.set_index("condition").loc[["high_vs_low_wavlm_difference", "acoustic_controlled_high_vs_low_difference"]].reset_index()
    labels = ["High - low", "After acoustic\ncontrol"]
    axes[0].bar([0, 1], rows["mean_delta"], yerr=rows["sem_delta"], capsize=3, color=[COLORS["fusion"], COLORS["wavlm"]], edgecolor="black")
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Relative MSE improvement difference")
    axes[0].set_title("Exploratory high-error contrast")

    panel_label(axes[1], "B")
    subject_rows = subj[subj["condition"] == "high_vs_low_wavlm_difference"].copy()
    axes[1].bar(np.arange(len(subject_rows)), subject_rows["mean_across_windows_delta"], color=COLORS["fusion"], edgecolor="black")
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xticks(np.arange(len(subject_rows)))
    axes[1].set_xticklabels(subject_rows["subject"], rotation=30, ha="right")
    axes[1].set_ylabel("High - low difference")
    axes[1].set_title("Participant-level pattern")

    panel_label(axes[2], "C")
    surp_labels = ["surprisal\nsum", "surprisal\nmean"]
    axes[2].bar([0, 1], surp["high_minus_low_mean"], yerr=surp["sem"], capsize=3, color=[COLORS["clap"], COLORS["fused"]], edgecolor="black")
    for i, metric in enumerate(surp["surprisal_metric"]):
        vals = surp_subj[surp_subj["surprisal_metric"] == metric]["high_minus_low"].to_numpy()
        axes[2].scatter(np.full(len(vals), i) + np.linspace(-0.1, 0.1, len(vals)), vals, s=12, color="white", edgecolor="black", linewidth=0.4)
    axes[2].axhline(0, color="black", linewidth=0.7)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(surp_labels)
    axes[2].set_ylabel("Benefit high - low")
    axes[2].set_title("Surprisal context")
    fig.suptitle("Figure 5. Exploratory mechanism evidence (not high-error-alone significance)", y=1.04, fontsize=11)
    return save_figure(fig, out_dir, "Figure5_v16_exploratory_high_error_surprisal")


def figure_s1(root: Path, out_dir: Path) -> tuple[Path, Path]:
    summary = read_csv(root, "outputs/analysis/llama31_layer4_wavlm_fusion_check/llama31_layer4_wavlm_model_summary.csv")
    delta = read_csv(root, "outputs/analysis/llama31_layer4_wavlm_fusion_check/llama31_layer4_wavlm_delta_results.csv")
    order = ["Llama4", "Llama4+WavLM", "GPT2", "GPT2+WavLM", "WavLM"]
    summary = summary.set_index("model").loc[order].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    panel_label(axes[0], "A")
    colors = [COLORS["gpt2"], COLORS["fusion"], COLORS["gpt2"], COLORS["fusion"], COLORS["wavlm"]]
    x = np.arange(len(summary))
    axes[0].bar(x, summary["group_mean_r"], yerr=summary["group_sem"], capsize=3, color=colors, edgecolor="black")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Llama4", "Llama4\n+WavLM", "GPT-2", "GPT-2\n+WavLM", "WavLM"], rotation=20, ha="right")
    axes[0].set_ylabel("Mean Pearson r")
    axes[0].set_title("Boundary model comparison")

    panel_label(axes[1], "B")
    plot = delta[delta["comparison"].isin(["Llama4+WavLM_minus_Llama4", "GPT2+WavLM_minus_GPT2"])].copy()
    piv = plot.pivot(index="subject", columns="comparison", values="delta_r")
    labels = ["Llama4+WavLM\n- Llama4", "GPT-2+WavLM\n- GPT-2"]
    cols = ["Llama4+WavLM_minus_Llama4", "GPT2+WavLM_minus_GPT2"]
    means = [piv[c].mean() for c in cols]
    errors = [sem(piv[c]) for c in cols]
    axes[1].bar([0, 1], means, yerr=errors, capsize=3, color=[COLORS["fusion"], COLORS["fusion"]], edgecolor="black")
    for i, c in enumerate(cols):
        vals = piv[c].to_numpy()
        axes[1].scatter(np.full(len(vals), i) + np.linspace(-0.1, 0.1, len(vals)), vals, s=12, color="white", edgecolor="black", linewidth=0.4)
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Delta mean r")
    axes[1].set_title("Residual WavLM gain")
    fig.suptitle("Figure S1. Llama3.1 layer4 is a supplementary boundary check only", y=1.04, fontsize=11)
    return save_figure(fig, out_dir, "FigureS1_llama31_boundary_check")


def write_caption_file(out_dir: Path) -> Path:
    path = out_dir / "v16_publication_figure_caption_draft.md"
    lines = [
        "# v16 Publication Figure Caption Draft",
        "",
        "## Figure 1. Core model comparison",
        "WavLM-large provided the strongest tested residual gain beyond GPT-2. Bars show participant-level mean Pearson r (mean +/- SEM; points indicate participants). GPT-2+WavLM exceeded GPT-2 (delta = 0.008186, 8/9 participants, FDR p = 0.008279), while CLAP-family audio-text models showed smaller reliable complementarity.",
        "",
        "## Figure 2. WavLM temporal shift control",
        "Encoding gain was strongest for the locally aligned word-audio representation and weakened under shifts, supporting local word-aligned speech/audio context rather than strict pre-onset causal context.",
        "",
        "## Figure 3. WavLM acoustic control",
        "WavLM retained residual predictive value after controlling for GPT-2 plus low-level acoustic features (after-acoustic delta = 0.007643, 8/9 participants, FDR p = 0.01333).",
        "",
        "## Figure 4. WavLM responsive-electrode summary",
        "Top GPT-2-responsive electrodes showed larger absolute encoding correlations than conservative all-electrode averages (GPT-2+WavLM peak mean r = 0.290707; top10 delta = 0.052479, 9/9 participants, p = 0.0022).",
        "",
        "## Figure 5. Exploratory high-error / surprisal mechanism evidence",
        "Exploratory analyses showed larger WavLM benefit for GPT-2 high-error than low-error responses. High-error improvement alone was not significant and should not be described as such.",
        "",
        "## Figure S1. Llama3.1 layer4 + WavLM boundary check",
        "WavLM also improved an alternative Llama3.1 layer4 transcript representation (delta = 0.010289, 8/9 participants, p = 0.003100), but Llama3.1 layer4 remained below GPT-2 and did not replace the v16 mainline.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    config = load_config()
    output_root = resolve_path(config["output_root"])
    root = PROJECT_ROOT
    out_dir = output_root / "paper_ready" / "v16_publication_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    set_style()

    builders = [
        ("Figure1", "Figure1_v16_core_model_comparison", figure1),
        ("Figure2", "Figure2_v16_wavlm_temporal_shift", figure2),
        ("Figure3", "Figure3_v16_wavlm_acoustic_control", figure3),
        ("Figure4", "Figure4_v16_wavlm_responsive_electrodes", figure4),
        ("Figure5", "Figure5_v16_exploratory_high_error_surprisal", figure5),
        ("FigureS1", "FigureS1_llama31_boundary_check", figure_s1),
    ]
    manifest_rows = []
    audit_rows = []
    generated = 0
    missing = 0
    manual_redraw = 0
    for figure_id, stem, builder in builders:
        try:
            png, pdf = builder(root, out_dir)
            generated += 1
            manifest_rows.append(
                {
                    "figure_id": figure_id,
                    "png_path": str(png),
                    "pdf_path": str(pdf),
                    "dpi": DPI,
                    "status": "generated",
                }
            )
            audit_rows.append(
                {
                    "figure_id": figure_id,
                    "png_exists": png.exists(),
                    "pdf_exists": pdf.exists(),
                    "png_size_bytes": png.stat().st_size if png.exists() else 0,
                    "pdf_size_bytes": pdf.stat().st_size if pdf.exists() else 0,
                    "quality_status": "publication_candidate",
                    "manual_redraw_needed": False,
                    "note": "Generated from existing result tables; visually inspect before final submission.",
                }
            )
        except Exception as error:
            missing += 1
            manual_redraw += 1
            manifest_rows.append(
                {
                    "figure_id": figure_id,
                    "png_path": str(out_dir / f"{stem}.png"),
                    "pdf_path": str(out_dir / f"{stem}.pdf"),
                    "dpi": DPI,
                    "status": f"failed: {type(error).__name__}: {error}",
                }
            )
            audit_rows.append(
                {
                    "figure_id": figure_id,
                    "png_exists": False,
                    "pdf_exists": False,
                    "png_size_bytes": 0,
                    "pdf_size_bytes": 0,
                    "quality_status": "missing_or_failed",
                    "manual_redraw_needed": True,
                    "note": f"{type(error).__name__}: {error}",
                }
            )

    manifest = pd.DataFrame(manifest_rows)
    audit = pd.DataFrame(audit_rows)
    manifest_path = out_dir / "v16_publication_figure_manifest.csv"
    audit_path = out_dir / "v16_publication_figure_quality_audit.csv"
    manifest.to_csv(manifest_path, index=False)
    audit.to_csv(audit_path, index=False)
    caption_path = write_caption_file(out_dir)

    figure5_recommendation = "Supplementary preferred; main text only if a short exploratory mechanism figure is desired."
    can_step75 = missing == 0
    decision_path = out_dir / "v16_step74b_decision.md"
    decision_lines = [
        "# v16 Step 74b Decision",
        "",
        f"- Generated figure bases: `{generated}`.",
        f"- Missing figure bases: `{missing}`.",
        f"- Manual redraw required: `{manual_redraw}`.",
        "- All figures were redrawn from existing output tables; no experiments were rerun.",
        "- Figure PDFs are figure files only; no manuscript PDF was generated.",
        f"- Figure 5 recommendation: **{figure5_recommendation}**",
        f"- Can proceed to Step 75 manuscript rewrite? **{'YES' if can_step75 else 'NO'}**.",
        "",
        "## Wording constraints",
        "",
        "- WavLM must be described as local word-aligned speech/audio context.",
        "- Do not write strict pre-onset causal context.",
        "- Do not write high-error alone significant.",
        "- Llama3.1 remains Supplementary only.",
    ]
    decision_path.write_text("\n".join(decision_lines), encoding="utf-8")

    print("=== Step 74b complete ===")
    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Output directory: {out_dir}")
    print(f"Generated figure bases: {generated}")
    print(f"Generated files: {generated * 2} figure files (PNG+PDF)")
    print(f"Missing figure bases: {missing}")
    print(f"Need manual redraw count: {manual_redraw}")
    print(f"Figure 5 recommendation: {figure5_recommendation}")
    print(f"Can proceed to Step 75 manuscript rewrite: {'YES' if can_step75 else 'NO'}")
    print(f"Manifest: {manifest_path}")
    print(f"Caption draft: {caption_path}")
    print(f"Quality audit: {audit_path}")
    print(f"Decision: {decision_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
