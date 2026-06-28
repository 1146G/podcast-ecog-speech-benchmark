#!/usr/bin/env python3
"""Decoupled normalized high-error effects across ECoG response windows."""

from __future__ import annotations

import argparse
import importlib.util
import math
import traceback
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
except ImportError:
    stats = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
SCRIPT26 = PROJECT_ROOT / "scripts" / "26_decoupled_high_error_validation.py"
SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 10))
SEED = 20260617


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DECOUPLED = load_module("window_decoupled_shared", SCRIPT26)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def mse_window(y: np.ndarray, pred: np.ndarray, window: int, channels: np.ndarray) -> np.ndarray:
    residual = np.asarray(y[:, window, channels] - pred[:, window, channels], dtype=np.float32)
    return np.mean(residual**2, axis=1, dtype=np.float64)


def relative_benefit(y: np.ndarray, base: np.ndarray, model: np.ndarray, window: int, channels: np.ndarray) -> np.ndarray:
    base_error = mse_window(y, base, window, channels)
    model_error = mse_window(y, model, window, channels)
    scale_eps = max(float(np.median(base_error)) * 1e-6, np.finfo(np.float64).tiny)
    return (base_error - model_error) / np.maximum(base_error, scale_eps)


def signflip(values: np.ndarray, n_perm: int) -> float:
    rng = np.random.default_rng(SEED)
    observed = abs(float(values.mean()))
    signs = rng.choice((-1., 1.), size=(n_perm, len(values)))
    perm = np.abs((signs * values[None, :]).mean(axis=1))
    return float((1 + (perm >= observed).sum()) / (1 + n_perm))


def fdr_bh(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def main() -> int:
    args = parse_args()
    output_root = resolve(load_config(resolve(args.config))["output_root"])
    analysis = output_root / "analysis" / "high_error_temporal_window"
    figures = output_root / "figures" / "high_error_temporal_window"
    paper = output_root / "paper_ready" / "tables"
    for path in (analysis, figures, paper):
        path.mkdir(parents=True, exist_ok=True)
    electrode = pd.read_csv(output_root / "analysis" / "electrode_level_gpt2_clap_delta.csv")
    warnings_list, subject_rows = [], []
    for subject in SUBJECTS:
        context_path = output_root / "predictions" / f"{subject}_oof_predictions_clap_context1.0.npz"
        dim_path = output_root / "predictions" / f"{subject}_oof_predictions_dimension_controls_context1.npz"
        if not context_path.is_file():
            warnings_list.append(f"missing required: {context_path}")
            continue
        with np.load(context_path, allow_pickle=False) as data:
            y = np.asarray(data["Y_true"], dtype=np.float32)
            gpt2 = np.asarray(data["Y_pred_gpt2"], dtype=np.float32)
            clap = np.asarray(data["Y_pred_gpt2_clap_context"], dtype=np.float32)
            gpt2_acoustic = np.asarray(data["Y_pred_gpt2_acoustic"], dtype=np.float32)
            triple = np.asarray(data["Y_pred_gpt2_acoustic_clap_context"], dtype=np.float32)
            window_names = np.asarray(data["window_names"], dtype=str)
        shuffled = None
        if dim_path.is_file():
            with np.load(dim_path, allow_pickle=False) as data:
                if "Y_pred_gpt2_shuffled_clap1" in data:
                    shuffled = np.asarray(data["Y_pred_gpt2_shuffled_clap1"], dtype=np.float32)
        else:
            warnings_list.append(f"missing optional shuffled OOF: {dim_path}")
        pool, strategy = DECOUPLED.select_pool(electrode[electrode.subject.eq(subject)], y.shape[2], 0.20)
        selection, test = DECOUPLED.split_pool(pool, DECOUPLED.subject_seed(SEED, subject, 20))
        for window, window_label in enumerate(window_names):
            selection_error = mse_window(y, gpt2, window, selection)
            high, low, _, _ = DECOUPLED.high_low_masks(selection_error)
            clap_benefit = relative_benefit(y, gpt2, clap, window, test)
            acoustic_benefit = relative_benefit(y, gpt2_acoustic, triple, window, test)
            entries = [
                ("high_error_clap_benefit", "GPT-2+CLAP1.0", "GPT-2", clap_benefit[high].mean()),
                ("low_error_clap_benefit", "GPT-2+CLAP1.0", "GPT-2", clap_benefit[low].mean()),
                ("high_vs_low_clap_difference", "High-error CLAP benefit", "Low-error CLAP benefit", clap_benefit[high].mean() - clap_benefit[low].mean()),
                ("acoustic_controlled_high_error", "GPT-2+Acoustic+CLAP1.0", "GPT-2+Acoustic", acoustic_benefit[high].mean()),
            ]
            if shuffled is not None:
                shuffled_benefit = relative_benefit(y, gpt2, shuffled, window, test)
                entries.append(("aligned_minus_shuffled_high_error", "GPT-2+CLAP1.0", "GPT-2+ShuffledCLAP1.0", clap_benefit[high].mean() - shuffled_benefit[high].mean()))
            for condition, model_a, model_b, value in entries:
                subject_rows.append({"subject": subject, "window_id": window, "window_label": window_label, "condition": condition, "model_a": model_a, "model_b": model_b, "delta": float(value), "n_high": int(high.sum()), "n_low": int(low.sum()), "selection_electrodes": len(selection), "test_electrodes": len(test), "strategy": strategy})
    subjects = pd.DataFrame(subject_rows)
    subjects.to_csv(analysis / "high_error_temporal_window_subject_results.csv", index=False)
    if subjects.empty:
        warning = "No subject results. Required context1 OOF files are missing."
        (analysis / "high_error_temporal_window_report.md").write_text(warning + "\n" + "\n".join(warnings_list), encoding="utf-8")
        raise RuntimeError(warning)
    rows = []
    for (window, label, condition, model_a, model_b), group in subjects.groupby(["window_id", "window_label", "condition", "model_a", "model_b"]):
        values = group.delta.to_numpy(dtype=float)
        t_p = wilcoxon_p = np.nan
        if stats is not None:
            t_p = float(stats.ttest_1samp(values, 0).pvalue)
            try:
                wilcoxon_p = float(stats.wilcoxon(values).pvalue)
            except ValueError:
                pass
        rows.append({"window_id": window, "window_label": label, "condition": condition, "model_a": model_a, "model_b": model_b, "mean_delta": values.mean(), "sem_delta": values.std(ddof=1) / math.sqrt(len(values)), "positive_subjects": int((values > 0).sum()), "n_subjects": len(values), "paired_t_p": t_p, "wilcoxon_p": wilcoxon_p, "signflip_permutation_p": signflip(values, args.n_perm)})
    summary = pd.DataFrame(rows)
    summary["fdr_p"] = fdr_bh(summary.signflip_permutation_p.to_numpy())
    summary.to_csv(analysis / "high_error_temporal_window_statistics.csv", index=False)
    summary.to_csv(paper / "SuppTable_high_error_temporal_window.csv", index=False)
    high = summary[summary.condition.eq("high_error_clap_benefit")]
    high_low = summary[summary.condition.eq("high_vs_low_clap_difference")]
    controlled = summary[summary.condition.eq("acoustic_controlled_high_error")]
    best = high_low.loc[high_low.mean_delta.idxmax()]
    early = high_low[high_low.window_id < 4].mean_delta.mean()
    late = float(high_low[high_low.window_id.eq(4)].mean_delta.mean())
    report = analysis / "high_error_temporal_window_report.md"
    report.write_text("\n".join([
        "# High-error temporal-window analysis", "",
        "Primary metric: relative MSE improvement on held-out test electrodes; high/low words are selected using disjoint GPT-2 selection electrodes within each response window.", "",
        f"- Strongest high-minus-low CLAP window: `{best.window_label}` (delta `{best.mean_delta:.6f}`, FDR p `{best.fdr_p:.4g}`).",
        f"- Mean high-minus-low effect across 0-0.8s: `{early:.6f}`; 0.8-1.0s: `{late:.6f}`.",
        f"- Acoustic-controlled FDR-supported windows: `{controlled[controlled.fdr_p < .05].window_label.tolist()}`.",
        "- A stronger 0-0.8s profile supports early-to-middle auditory-temporal complementarity. Detailed window tests should remain supplementary; a concise timing summary can enter the main Results if FDR-supported.",
        "", "## Statistics", "", summary.to_markdown(index=False), "", "## Warnings", "", *(warnings_list or ["No missing inputs."]), "",
    ]), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for condition, label, marker in [("high_error_clap_benefit", "High-error CLAP benefit", "o"), ("low_error_clap_benefit", "Low-error CLAP benefit", "s"), ("acoustic_controlled_high_error", "Acoustic-controlled high-error", "^")]:
        frame = summary[summary.condition.eq(condition)].sort_values("window_id")
        ax.errorbar(frame.window_label, frame.mean_delta, yerr=frame.sem_delta, marker=marker, capsize=3, label=label)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_ylabel("Relative MSE improvement")
    ax.set_xlabel("Response window")
    ax.legend()
    fig.savefig(figures / "FigS_high_error_temporal_window.png", dpi=180)
    plt.close(fig)
    print(summary.to_string(index=False))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise SystemExit(1)
