#!/usr/bin/env python3
"""Step 68: WavLM high-error temporal profile for v16 PodcastECoG.

This script tests whether the WavLM residual gain beyond GPT-2 is larger for
neural responses that GPT-2 predicts poorly, and how that effect varies across
post-word response windows.

The script reuses cached GPT-2, WavLM, acoustic features, and word-level ECoG
responses. It does not re-extract features, modify raw data, modify manuscripts,
or add any new model family.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Iterable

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

SCRIPT_VERSION = "68.0_wavlm_high_error_temporal_profile_2026-06-23"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
SCRIPT06 = PROJECT_ROOT / "scripts" / "06_run_acoustic_encoding.py"
SCRIPT26 = PROJECT_ROOT / "scripts" / "26_decoupled_high_error_validation.py"
SUBJECTS = tuple(f"sub-{idx:02d}" for idx in range(1, 10))
SEED = 20260623

FROZEN = {
    "gpt2_mean_r": 0.033781,
    "gpt2_wavlm_mean_r": 0.041967,
    "gpt2_wavlm_delta": 0.008186,
    "wavlm_after_acoustic_delta": 0.007643,
}

PRED_KEYS = {
    "gpt2": "Y_pred_gpt2",
    "gpt2_wavlm": "Y_pred_gpt2_wavlm",
    "gpt2_acoustic": "Y_pred_gpt2_acoustic",
    "gpt2_acoustic_wavlm": "Y_pred_gpt2_acoustic_wavlm",
}

CONDITION_LABELS = {
    "high_error_wavlm_benefit": "High-error WavLM benefit",
    "low_error_wavlm_benefit": "Low-error WavLM benefit",
    "high_vs_low_wavlm_difference": "High - low WavLM benefit",
    "acoustic_controlled_high_error_wavlm_benefit": "Acoustic-controlled high-error WavLM benefit",
    "acoustic_controlled_low_error_wavlm_benefit": "Acoustic-controlled low-error WavLM benefit",
    "acoustic_controlled_high_vs_low_difference": "Acoustic-controlled high - low WavLM benefit",
    "raw_high_error_wavlm_improvement": "Raw high-error WavLM MSE improvement",
    "raw_low_error_wavlm_improvement": "Raw low-error WavLM MSE improvement",
    "raw_high_vs_low_wavlm_difference": "Raw high - low WavLM MSE improvement",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 68 WavLM high-error temporal profile.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument(
        "--skip-existing-predictions",
        action="store_true",
        help="Reuse existing subject OOF prediction files if all expected keys exist.",
    )
    parser.add_argument(
        "--pool-fraction",
        type=float,
        default=0.20,
        help="Fraction of GPT-2-responsive electrodes used for decoupled high-error selection/test pool.",
    )
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    path = resolve_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if "output_root" not in cfg:
        raise KeyError("paths.yaml must contain output_root")
    return cfg


def load_module(name: str, path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required shared script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENCODING = load_module("step68_encoding_shared", SCRIPT06)
DECOUPLED = load_module("step68_decoupled_shared", SCRIPT26)


def safe_pearson_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = np.full(y.shape[1:], np.nan, dtype=np.float64)
    for window_idx in range(y.shape[1]):
        for channel_idx in range(y.shape[2]):
            out[window_idx, channel_idx], _ = ENCODING.safe_pearson(
                y[:, window_idx, channel_idx], pred[:, window_idx, channel_idx]
            )
    return out


def read_feature_matrix(path: Path, valid_indices: np.ndarray, label: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{label} feature file not found: {path}")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError(f"{label} features must be 2D, got {arr.shape} from {path}")
    if arr.shape[0] == len(valid_indices):
        print(f"[{label}] feature rows match valid words directly: {arr.shape}", flush=True)
        return np.asarray(arr, dtype=np.float64)
    if int(valid_indices.max()) >= arr.shape[0]:
        raise ValueError(
            f"{label} features have {arr.shape[0]} rows but valid index max is {int(valid_indices.max())}: {path}"
        )
    print(f"[{label}] selecting valid indices from all-word features: {arr.shape} -> {len(valid_indices)}", flush=True)
    return np.asarray(arr[valid_indices], dtype=np.float64)


def find_wavlm_feature_path(output_root: Path) -> Path:
    primary = output_root / "features" / "wavlm" / "wavlm_word_features.npy"
    if primary.is_file():
        return primary
    candidates = sorted((output_root / "features").glob("**/*wavlm*.npy")) if (output_root / "features").exists() else []
    if not candidates:
        raise FileNotFoundError(
            "Could not find WavLM features. Expected outputs/features/wavlm/wavlm_word_features.npy"
        )
    ranked = sorted(candidates, key=lambda p: ("word" not in p.name.lower(), "feature" not in p.name.lower(), len(str(p))))
    return ranked[0]


def signflip_p(values: Iterable[float], n_perm: int, seed: int = SEED) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    observed = abs(float(arr.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_perm), arr.size))
    perm = np.abs((signs * arr[None, :]).mean(axis=1))
    return float((1 + np.count_nonzero(perm >= observed)) / (1 + int(n_perm)))


def fdr_bh(p_values: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(p_values), dtype=np.float64)
    out = np.full_like(p, np.nan, dtype=np.float64)
    finite = np.isfinite(p)
    if not finite.any():
        return out
    pv = p[finite]
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1])[::-1]
    adjusted = np.minimum(adjusted, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    out[finite] = restored
    return out


def stat_row(name: str, values: Iterable[float], n_perm: int) -> dict[str, Any]:
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_p = np.nan
    wilcoxon_p = np.nan
    if arr.size and stats is not None:
        try:
            t_p = float(stats.ttest_1samp(arr, 0.0).pvalue)
        except Exception:
            t_p = np.nan
        try:
            wilcoxon_p = float(stats.wilcoxon(arr).pvalue)
        except Exception:
            wilcoxon_p = np.nan
    return {
        "condition": name,
        "condition_label": CONDITION_LABELS.get(name, name),
        "mean_delta": float(arr.mean()) if arr.size else np.nan,
        "median_delta": float(np.median(arr)) if arr.size else np.nan,
        "sem_delta": float(arr.std(ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else np.nan,
        "positive_subjects": int((arr > 0).sum()) if arr.size else 0,
        "n_subjects": int(arr.size),
        "paired_t_p": t_p,
        "wilcoxon_p": wilcoxon_p,
        "signflip_permutation_p": signflip_p(arr, n_perm, seed=SEED + len(name)),
    }


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "_(empty)_"
    show = df.copy()
    if max_rows is not None:
        show = show.head(max_rows)
    cols = list(show.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in show.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                vals.append("" if not np.isfinite(val) else f"{val:.6g}")
            else:
                vals.append(str(val).replace("|", "/"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def subject_seed(subject: str, offset: int = 0) -> int:
    number = int(subject.split("-")[-1])
    return SEED + number * 1009 + offset


def mse_word_window(y: np.ndarray, pred: np.ndarray, window: int, channels: np.ndarray) -> np.ndarray:
    residual = np.asarray(y[:, window, channels] - pred[:, window, channels], dtype=np.float32)
    np.square(residual, out=residual)
    return residual.mean(axis=1, dtype=np.float64)


def relative_benefit_word_window(
    y: np.ndarray,
    base_pred: np.ndarray,
    improved_pred: np.ndarray,
    window: int,
    channels: np.ndarray,
) -> np.ndarray:
    base_error = mse_word_window(y, base_pred, window, channels)
    improved_error = mse_word_window(y, improved_pred, window, channels)
    scale_eps = max(float(np.nanmedian(base_error)) * 1e-6, np.finfo(np.float64).tiny)
    return (base_error - improved_error) / np.maximum(base_error, scale_eps)


def raw_improvement_word_window(
    y: np.ndarray,
    base_pred: np.ndarray,
    improved_pred: np.ndarray,
    window: int,
    channels: np.ndarray,
) -> np.ndarray:
    return mse_word_window(y, base_pred, window, channels) - mse_word_window(y, improved_pred, window, channels)


def select_pool_for_subject(
    subject: str,
    n_channels: int,
    electrode_df: pd.DataFrame | None,
    fallback_gpt2_corr: np.ndarray | None,
    fraction: float,
) -> tuple[np.ndarray, str]:
    if electrode_df is not None and not electrode_df.empty and {"subject", "channel_index", "gpt2_channel_max_r"}.issubset(electrode_df.columns):
        frame = electrode_df[electrode_df["subject"].astype(str).eq(subject)].copy()
        if not frame.empty:
            try:
                return DECOUPLED.select_pool(frame, n_channels, fraction)
            except Exception:
                pass
    if fallback_gpt2_corr is not None and fallback_gpt2_corr.size:
        channel_max = np.nanmax(fallback_gpt2_corr, axis=0)
        finite = np.isfinite(channel_max)
        ranked = np.argsort(np.where(finite, channel_max, -np.inf))[::-1]
        n_target = max(4, int(math.ceil(n_channels * fraction)))
        selected = ranked[: min(n_target, n_channels)]
        if selected.size >= 2:
            return np.sort(selected.astype(np.int64)), "fallback_gpt2_corr_top_pool"
    return np.arange(n_channels, dtype=np.int64), "fallback_all_electrodes"


def predictions_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            required = ["Y_true", "window_names", *PRED_KEYS.values()]
            return all(key in data.files for key in required)
    except Exception:
        return False


def run_joint_encoding(x: np.ndarray, y_joint: np.ndarray, model: str) -> np.ndarray:
    print(f"[{model}] X={x.shape} Y={y_joint.shape}", flush=True)
    pred, _, _, _, _, warnings_list, library_warnings = ENCODING.run_encoding(x, y_joint)
    print(f"[{model}] encoding warnings={len(warnings_list)} library_warnings={library_warnings}", flush=True)
    return np.asarray(pred, dtype=np.float32)


def compute_and_save_predictions(
    prediction_dir: Path,
    features: dict[str, np.ndarray],
    y_joint: np.ndarray,
    subject_y: dict[str, np.ndarray],
    window_names_by_subject: dict[str, np.ndarray],
    skip_existing: bool,
) -> dict[str, Path]:
    prediction_dir.mkdir(parents=True, exist_ok=True)
    subject_paths = {subject: prediction_dir / f"{subject}_oof_predictions_wavlm_high_error_temporal.npz" for subject in SUBJECTS}
    if skip_existing and all(predictions_complete(path) for path in subject_paths.values()):
        print("[predictions] reusing existing complete Step 68 prediction files", flush=True)
        return subject_paths

    model_preds = {model: run_joint_encoding(x, y_joint, model) for model, x in features.items()}

    cursor = 0
    for subject in SUBJECTS:
        y = subject_y[subject]
        n_channels = y.shape[2]
        payload: dict[str, Any] = {
            "Y_true": y.astype(np.float32),
            "window_names": np.asarray(window_names_by_subject[subject], dtype=str),
        }
        for model, pred in model_preds.items():
            payload[PRED_KEYS[model]] = pred[:, :, cursor : cursor + n_channels].astype(np.float32)
        cursor += n_channels
        np.savez_compressed(subject_paths[subject], **payload)
    if cursor != y_joint.shape[2]:
        raise RuntimeError(f"Subject-channel cursor mismatch: cursor={cursor}, joint_channels={y_joint.shape[2]}")
    return subject_paths


def summarize_prediction_model_means(subject_prediction_paths: dict[str, Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subject, path in subject_prediction_paths.items():
        with np.load(path, allow_pickle=False) as data:
            y = np.asarray(data["Y_true"], dtype=np.float32)
            window_names = np.asarray(data["window_names"], dtype=str)
            for model, key in PRED_KEYS.items():
                pred = np.asarray(data[key], dtype=np.float32)
                corr = safe_pearson_matrix(y, pred)
                finite = corr[np.isfinite(corr)]
                rows.append(
                    {
                        "subject": subject,
                        "model": model,
                        "mean_r": float(finite.mean()) if finite.size else np.nan,
                        "median_r": float(np.median(finite)) if finite.size else np.nan,
                        "max_r": float(finite.max()) if finite.size else np.nan,
                        "n_windows": int(len(window_names)),
                        "n_channels": int(y.shape[2]),
                    }
                )
    return pd.DataFrame(rows)


def high_error_temporal_analysis(
    subject_prediction_paths: dict[str, Path],
    output_root: Path,
    pool_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    electrode_path = output_root / "analysis" / "electrode_level_gpt2_clap_delta.csv"
    electrode_df = pd.read_csv(electrode_path) if electrode_path.is_file() else None
    rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for subject, path in subject_prediction_paths.items():
        with np.load(path, allow_pickle=False) as data:
            y = np.asarray(data["Y_true"], dtype=np.float32)
            gpt2 = np.asarray(data["Y_pred_gpt2"], dtype=np.float32)
            gpt2_wavlm = np.asarray(data["Y_pred_gpt2_wavlm"], dtype=np.float32)
            gpt2_acoustic = np.asarray(data["Y_pred_gpt2_acoustic"], dtype=np.float32)
            triple = np.asarray(data["Y_pred_gpt2_acoustic_wavlm"], dtype=np.float32)
            window_names = np.asarray(data["window_names"], dtype=str)
        gpt2_corr = safe_pearson_matrix(y, gpt2)
        pool, strategy = select_pool_for_subject(subject, y.shape[2], electrode_df, gpt2_corr, pool_fraction)
        selection, test = DECOUPLED.split_pool(pool, subject_seed(subject, 68))
        audit_rows.append(
            {
                "subject": subject,
                "n_channels": int(y.shape[2]),
                "pool_size": int(len(pool)),
                "selection_electrodes": int(len(selection)),
                "test_electrodes": int(len(test)),
                "pool_strategy": strategy,
                "prediction_file": str(path),
            }
        )
        for window_idx, window_label in enumerate(window_names):
            selection_error = mse_word_window(y, gpt2, window_idx, selection)
            high, low, q25, q75 = DECOUPLED.high_low_masks(selection_error)

            rel_benefit = relative_benefit_word_window(y, gpt2, gpt2_wavlm, window_idx, test)
            rel_acoustic = relative_benefit_word_window(y, gpt2_acoustic, triple, window_idx, test)
            raw_benefit = raw_improvement_word_window(y, gpt2, gpt2_wavlm, window_idx, test)

            entries = [
                ("high_error_wavlm_benefit", float(rel_benefit[high].mean()), "relative_mse_improvement"),
                ("low_error_wavlm_benefit", float(rel_benefit[low].mean()), "relative_mse_improvement"),
                (
                    "high_vs_low_wavlm_difference",
                    float(rel_benefit[high].mean() - rel_benefit[low].mean()),
                    "relative_mse_improvement_difference",
                ),
                (
                    "acoustic_controlled_high_error_wavlm_benefit",
                    float(rel_acoustic[high].mean()),
                    "relative_mse_improvement",
                ),
                (
                    "acoustic_controlled_low_error_wavlm_benefit",
                    float(rel_acoustic[low].mean()),
                    "relative_mse_improvement",
                ),
                (
                    "acoustic_controlled_high_vs_low_difference",
                    float(rel_acoustic[high].mean() - rel_acoustic[low].mean()),
                    "relative_mse_improvement_difference",
                ),
                ("raw_high_error_wavlm_improvement", float(raw_benefit[high].mean()), "raw_mse_improvement"),
                ("raw_low_error_wavlm_improvement", float(raw_benefit[low].mean()), "raw_mse_improvement"),
                (
                    "raw_high_vs_low_wavlm_difference",
                    float(raw_benefit[high].mean() - raw_benefit[low].mean()),
                    "raw_mse_improvement_difference",
                ),
            ]
            for condition, value, metric in entries:
                rows.append(
                    {
                        "subject": subject,
                        "window_id": int(window_idx),
                        "window_label": str(window_label),
                        "condition": condition,
                        "condition_label": CONDITION_LABELS.get(condition, condition),
                        "metric": metric,
                        "delta": value,
                        "n_high_words": int(high.sum()),
                        "n_low_words": int(low.sum()),
                        "selection_error_q25": float(q25),
                        "selection_error_q75": float(q75),
                        "selection_electrodes": int(len(selection)),
                        "test_electrodes": int(len(test)),
                        "pool_strategy": strategy,
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(audit_rows)


def summarize_window_statistics(subjects: pd.DataFrame, n_perm: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_cols = ["window_id", "window_label", "condition", "condition_label", "metric"]
    for keys, group in subjects.groupby(group_cols, sort=True):
        window_id, window_label, condition, condition_label, metric = keys
        row = stat_row(condition, group["delta"].to_numpy(dtype=float), n_perm)
        row.update(
            {
                "window_id": int(window_id),
                "window_label": str(window_label),
                "condition_label": str(condition_label),
                "metric": str(metric),
            }
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p_across_window_conditions"] = fdr_bh(out["signflip_permutation_p"].to_numpy(dtype=float))
    return out


def summarize_aggregate_statistics(subjects: pd.DataFrame, n_perm: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    aggregate = (
        subjects.groupby(["subject", "condition", "condition_label", "metric"], sort=True)["delta"]
        .mean()
        .reset_index()
        .rename(columns={"delta": "mean_across_windows_delta"})
    )
    rows: list[dict[str, Any]] = []
    for (condition, condition_label, metric), group in aggregate.groupby(["condition", "condition_label", "metric"], sort=True):
        row = stat_row(str(condition), group["mean_across_windows_delta"].to_numpy(dtype=float), n_perm)
        row.update({"condition_label": str(condition_label), "metric": str(metric)})
        rows.append(row)
    stats_df = pd.DataFrame(rows)
    if not stats_df.empty:
        stats_df["fdr_p_across_aggregate_conditions"] = fdr_bh(stats_df["signflip_permutation_p"].to_numpy(dtype=float))
    return aggregate, stats_df


def make_figures(figures: Path, summary: pd.DataFrame, aggregate: pd.DataFrame) -> list[Path]:
    figures.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig1, ax1 = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    for condition, label, marker in [
        ("high_error_wavlm_benefit", "High-error WavLM benefit", "o"),
        ("low_error_wavlm_benefit", "Low-error WavLM benefit", "s"),
        ("acoustic_controlled_high_error_wavlm_benefit", "Acoustic-controlled high-error", "^"),
    ]:
        frame = summary[summary["condition"].eq(condition)].sort_values("window_id")
        if frame.empty:
            continue
        ax1.errorbar(frame["window_label"], frame["mean_delta"], yerr=frame["sem_delta"], marker=marker, capsize=3, label=label)
    ax1.axhline(0, linewidth=0.8)
    ax1.set_ylabel("Relative MSE improvement")
    ax1.set_xlabel("Response window")
    ax1.set_title("Step 68 WavLM high-error temporal profile")
    ax1.tick_params(axis="x", rotation=20)
    ax1.legend(fontsize=8)
    path1 = figures / "FigS_wavlm_high_error_temporal_profile.png"
    fig1.savefig(path1, dpi=180)
    plt.close(fig1)
    paths.append(path1)

    fig2, ax2 = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    for condition, label, marker in [
        ("high_vs_low_wavlm_difference", "High - low WavLM benefit", "o"),
        ("acoustic_controlled_high_vs_low_difference", "Acoustic-controlled high - low", "s"),
    ]:
        frame = summary[summary["condition"].eq(condition)].sort_values("window_id")
        if frame.empty:
            continue
        ax2.errorbar(frame["window_label"], frame["mean_delta"], yerr=frame["sem_delta"], marker=marker, capsize=3, label=label)
    ax2.axhline(0, linewidth=0.8)
    ax2.set_ylabel("High - low relative benefit")
    ax2.set_xlabel("Response window")
    ax2.set_title("Step 68 WavLM high-minus-low temporal selectivity")
    ax2.tick_params(axis="x", rotation=20)
    ax2.legend(fontsize=8)
    path2 = figures / "FigS_wavlm_high_error_high_minus_low.png"
    fig2.savefig(path2, dpi=180)
    plt.close(fig2)
    paths.append(path2)

    fig3, ax3 = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    core = aggregate[aggregate["condition"].isin([
        "high_error_wavlm_benefit",
        "low_error_wavlm_benefit",
        "high_vs_low_wavlm_difference",
        "acoustic_controlled_high_error_wavlm_benefit",
    ])].copy()
    if not core.empty:
        labels = [CONDITION_LABELS.get(c, c) for c in core["condition"]]
        ax3.bar(labels, core["mean_delta"].astype(float))
        ax3.tick_params(axis="x", rotation=25)
    ax3.axhline(0, linewidth=0.8)
    ax3.set_ylabel("Mean delta across windows")
    ax3.set_title("Step 68 aggregate WavLM high-error effects")
    path3 = figures / "FigS_wavlm_high_error_aggregate.png"
    fig3.savefig(path3, dpi=180)
    plt.close(fig3)
    paths.append(path3)
    return paths


def decide(summary: pd.DataFrame, aggregate_stats: pd.DataFrame) -> dict[str, Any]:
    def get_agg(condition: str) -> pd.Series | None:
        frame = aggregate_stats[aggregate_stats["condition"].eq(condition)]
        return None if frame.empty else frame.iloc[0]

    def get_window(condition: str) -> pd.DataFrame:
        return summary[summary["condition"].eq(condition)].copy()

    high = get_agg("high_error_wavlm_benefit")
    high_low = get_agg("high_vs_low_wavlm_difference")
    ac_high = get_agg("acoustic_controlled_high_error_wavlm_benefit")
    high_low_windows = get_window("high_vs_low_wavlm_difference")
    if not high_low_windows.empty:
        best = high_low_windows.loc[high_low_windows["mean_delta"].astype(float).idxmax()]
    else:
        best = pd.Series(dtype=object)

    high_mean = float(high["mean_delta"]) if high is not None and np.isfinite(float(high["mean_delta"])) else np.nan
    high_pos = int(high["positive_subjects"]) if high is not None and pd.notna(high.get("positive_subjects")) else 0
    high_p = float(high["signflip_permutation_p"]) if high is not None and pd.notna(high.get("signflip_permutation_p")) else np.nan

    hl_mean = float(high_low["mean_delta"]) if high_low is not None and np.isfinite(float(high_low["mean_delta"])) else np.nan
    hl_pos = int(high_low["positive_subjects"]) if high_low is not None and pd.notna(high_low.get("positive_subjects")) else 0
    hl_p = float(high_low["signflip_permutation_p"]) if high_low is not None and pd.notna(high_low.get("signflip_permutation_p")) else np.nan

    ac_mean = float(ac_high["mean_delta"]) if ac_high is not None and np.isfinite(float(ac_high["mean_delta"])) else np.nan
    ac_pos = int(ac_high["positive_subjects"]) if ac_high is not None and pd.notna(ac_high.get("positive_subjects")) else 0
    ac_p = float(ac_high["signflip_permutation_p"]) if ac_high is not None and pd.notna(ac_high.get("signflip_permutation_p")) else np.nan

    fdr_supported_windows = []
    if not high_low_windows.empty and "fdr_p_across_window_conditions" in high_low_windows.columns:
        fdr_supported_windows = high_low_windows[high_low_windows["fdr_p_across_window_conditions"].astype(float) < 0.05]["window_label"].astype(str).tolist()

    if high_mean > 0 and high_pos >= 7 and np.isfinite(high_p) and high_p < 0.05:
        if hl_mean > 0 and hl_pos >= 7 and np.isfinite(hl_p) and hl_p < 0.05:
            status = "PASS_HIGH_ERROR_AND_HIGH_MINUS_LOW_SUPPORTED"
            recommendation = "PROCEED_WAVLM_HIGH_ERROR_TEMPORAL_SUPPORTED"
        else:
            status = "PASS_HIGH_ERROR_BENEFIT_ONLY_HIGH_MINUS_LOW_WEAKER"
            recommendation = "PROCEED_WITH_CAUTION_HIGH_ERROR_BENEFIT_SUPPORTED_BUT_SELECTIVITY_WEAKER"
    elif high_mean > 0 and high_pos >= 6:
        status = "PARTIAL_POSITIVE_BUT_NOT_STRONGLY_SIGNIFICANT"
        recommendation = "PROCEED_WITH_CAUTION_REPORT_AS_EXPLORATORY"
    else:
        status = "FAIL_OR_WEAK_HIGH_ERROR_PROFILE"
        recommendation = "DO_NOT_USE_HIGH_ERROR_TEMPORAL_AS_CORE_WAVLM_MECHANISM"

    return {
        "high_error_temporal_status": status,
        "aggregate_high_error_delta": high_mean,
        "aggregate_high_error_positive_subjects": high_pos,
        "aggregate_high_error_signflip_p": high_p,
        "aggregate_high_minus_low_delta": hl_mean,
        "aggregate_high_minus_low_positive_subjects": hl_pos,
        "aggregate_high_minus_low_signflip_p": hl_p,
        "aggregate_acoustic_controlled_high_error_delta": ac_mean,
        "aggregate_acoustic_controlled_high_error_positive_subjects": ac_pos,
        "aggregate_acoustic_controlled_high_error_signflip_p": ac_p,
        "strongest_high_minus_low_window": str(best.get("window_label", "NA")),
        "strongest_high_minus_low_window_delta": float(best.get("mean_delta", np.nan)) if not best.empty else np.nan,
        "fdr_supported_high_minus_low_windows": ";".join(fdr_supported_windows) if fdr_supported_windows else "none",
        "final_recommendation": recommendation,
    }


def write_reports(
    analysis: Path,
    figures: Path,
    paper_tables: Path,
    input_info: dict[str, Any],
    prediction_means: pd.DataFrame,
    audit: pd.DataFrame,
    subjects: pd.DataFrame,
    summary: pd.DataFrame,
    aggregate_subjects: pd.DataFrame,
    aggregate_stats: pd.DataFrame,
    decision: dict[str, Any],
    fig_paths: list[Path],
) -> None:
    audit_md = [
        "# Step 68 WavLM high-error temporal input audit",
        "",
        f"- Script version: `{SCRIPT_VERSION}`",
        f"- Project root: `{PROJECT_ROOT}`",
        f"- Output root: `{input_info['output_root']}`",
        f"- GPT-2 features: `{input_info['gpt2_path']}`",
        f"- WavLM features: `{input_info['wavlm_path']}`",
        f"- n valid words: `{input_info['n_valid_words']}`",
        f"- acoustic shape: `{input_info['acoustic_shape']}`",
        f"- GPT-2 shape: `{input_info['gpt2_shape']}`",
        f"- WavLM shape: `{input_info['wavlm_shape']}`",
        f"- joint ECoG shape: `{input_info['y_joint_shape']}`",
        "",
        "## Electrode-pool audit",
        "",
        markdown_table(audit),
        "",
        "## Prediction model means",
        "",
        markdown_table(prediction_means.groupby('model', as_index=False)['mean_r'].mean().rename(columns={'mean_r': 'group_mean_r'})),
        "",
    ]
    (analysis / "wavlm_high_error_temporal_input_audit.md").write_text("\n".join(audit_md), encoding="utf-8")

    report = [
        "# Step 68 WavLM high-error temporal profile report",
        "",
        "This analysis tests whether the WavLM residual gain beyond GPT-2 is larger on responses that GPT-2 predicts poorly. High- and low-error words are defined from GPT-2 out-of-fold errors on a selection subset of GPT-2-responsive electrodes, and WavLM benefits are evaluated on disjoint test electrodes.",
        "",
        "## Final decision",
        "",
        f"- High-error temporal status: `{decision['high_error_temporal_status']}`",
        f"- Final recommendation: `{decision['final_recommendation']}`",
        f"- Aggregate high-error WavLM benefit: `{decision['aggregate_high_error_delta']:.6f}` ({decision['aggregate_high_error_positive_subjects']}/9 positive, p `{decision['aggregate_high_error_signflip_p']:.4g}`)",
        f"- Aggregate high-minus-low WavLM difference: `{decision['aggregate_high_minus_low_delta']:.6f}` ({decision['aggregate_high_minus_low_positive_subjects']}/9 positive, p `{decision['aggregate_high_minus_low_signflip_p']:.4g}`)",
        f"- Aggregate acoustic-controlled high-error WavLM benefit: `{decision['aggregate_acoustic_controlled_high_error_delta']:.6f}` ({decision['aggregate_acoustic_controlled_high_error_positive_subjects']}/9 positive, p `{decision['aggregate_acoustic_controlled_high_error_signflip_p']:.4g}`)",
        f"- Strongest high-minus-low window: `{decision['strongest_high_minus_low_window']}` (delta `{decision['strongest_high_minus_low_window_delta']:.6f}`)",
        f"- FDR-supported high-minus-low windows: `{decision['fdr_supported_high_minus_low_windows']}`",
        "",
        "## Window-level statistics",
        "",
        markdown_table(summary.sort_values(["condition", "window_id"])),
        "",
        "## Aggregate statistics across windows",
        "",
        markdown_table(aggregate_stats.sort_values("condition")),
        "",
        "## Figures",
        "",
        *[f"- `{p}`" for p in fig_paths],
        "",
        "## Interpretation guardrails",
        "",
        "- A positive high-error benefit supports the idea that WavLM explains GPT-2 residual responses.",
        "- A positive high-minus-low effect supports selectivity for GPT-2 difficult responses.",
        "- This analysis is still not a direct mechanism proof; it should be interpreted together with temporal shift and acoustic-control results.",
        "- WavLM features should continue to be described as local word-aligned speech/audio context, not strict pre-onset left context.",
        "",
    ]
    (analysis / "wavlm_high_error_temporal_report.md").write_text("\n".join(report), encoding="utf-8")

    decision_lines = [
        "# v16 Step 68 decision",
        "",
        f"- SCRIPT_VERSION: `{SCRIPT_VERSION}`",
        f"- High-error temporal status: `{decision['high_error_temporal_status']}`",
        f"- Aggregate high-error delta: `{decision['aggregate_high_error_delta']:.6f}`",
        f"- Aggregate high-error positive subjects: `{decision['aggregate_high_error_positive_subjects']}/9`",
        f"- Aggregate high-error signflip p: `{decision['aggregate_high_error_signflip_p']:.4g}`",
        f"- Aggregate high-minus-low delta: `{decision['aggregate_high_minus_low_delta']:.6f}`",
        f"- Aggregate high-minus-low positive subjects: `{decision['aggregate_high_minus_low_positive_subjects']}/9`",
        f"- Aggregate high-minus-low signflip p: `{decision['aggregate_high_minus_low_signflip_p']:.4g}`",
        f"- Acoustic-controlled high-error delta: `{decision['aggregate_acoustic_controlled_high_error_delta']:.6f}`",
        f"- Acoustic-controlled high-error positive subjects: `{decision['aggregate_acoustic_controlled_high_error_positive_subjects']}/9`",
        f"- Acoustic-controlled high-error signflip p: `{decision['aggregate_acoustic_controlled_high_error_signflip_p']:.4g}`",
        f"- Strongest high-minus-low window: `{decision['strongest_high_minus_low_window']}`",
        f"- FDR-supported high-minus-low windows: `{decision['fdr_supported_high_minus_low_windows']}`",
        f"- Final recommendation: `{decision['final_recommendation']}`",
        "",
        "## Manuscript implication",
        "",
    ]
    if str(decision["final_recommendation"]).startswith("PROCEED"):
        decision_lines.extend(
            [
                "WavLM high-error temporal evidence can be included in the v16 evidence package. Use cautious wording: WavLM preferentially improves responses that GPT-2 predicts poorly, without claiming a definitive speech-only mechanism.",
                "",
                "Proceed to Step 69 final v16 evidence integration.",
            ]
        )
    else:
        decision_lines.extend(
            [
                "Do not use WavLM high-error temporal evidence as a core mechanistic claim. Keep it as exploratory or omit from the main results.",
                "",
                "Proceed to Step 69 with this limitation explicitly noted.",
            ]
        )
    (analysis / "v16_step68_decision.md").write_text("\n".join(decision_lines), encoding="utf-8")

    summary.to_csv(paper_tables / "SuppTable_wavlm_high_error_temporal_profile.csv", index=False)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    output_root = resolve_path(cfg["output_root"])
    analysis = output_root / "analysis" / "wavlm_high_error_temporal_profile"
    figures = output_root / "figures" / "wavlm_high_error_temporal_profile"
    paper_tables = output_root / "paper_ready" / "tables"
    prediction_dir = output_root / "predictions" / "wavlm_high_error_temporal_profile"
    for path in (analysis, figures, paper_tables, prediction_dir):
        path.mkdir(parents=True, exist_ok=True)

    subject_y: dict[str, np.ndarray] = {}
    window_names: dict[str, np.ndarray] = {}
    valid_indices: np.ndarray | None = None
    acoustic_reference: np.ndarray | None = None
    y_parts: list[np.ndarray] = []
    for subject in SUBJECTS:
        npz_path = output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing word-level dataset for {subject}: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as data:
            required = ("X_acoustic", "Y_ecog", "valid_word_indices", "window_names")
            missing = [key for key in required if key not in data.files]
            if missing:
                raise KeyError(f"{npz_path} missing {missing}")
            x_acoustic = np.asarray(data["X_acoustic"], dtype=np.float64)
            y = np.asarray(data["Y_ecog"], dtype=np.float64)
            valid = np.asarray(data["valid_word_indices"], dtype=np.int64)
            names = np.asarray(data["window_names"])
        if valid_indices is None:
            valid_indices = valid
        elif not np.array_equal(valid_indices, valid):
            raise ValueError(f"valid_word_indices mismatch for {subject}")
        if acoustic_reference is None:
            acoustic_reference = x_acoustic
        elif not np.allclose(acoustic_reference, x_acoustic, equal_nan=True):
            raise ValueError(f"X_acoustic mismatch for {subject}; joint stimulus design would be invalid")
        subject_y[subject] = y
        window_names[subject] = names
        y_parts.append(y)
    if valid_indices is None or acoustic_reference is None:
        raise RuntimeError("No subject data loaded")
    y_joint = np.concatenate(y_parts, axis=2)

    gpt2_path = output_root / "features" / "gpt2_layer24_word_mean_all5136.npy"
    wavlm_path = find_wavlm_feature_path(output_root)
    gpt2 = read_feature_matrix(gpt2_path, valid_indices, "GPT-2")
    wavlm = read_feature_matrix(wavlm_path, valid_indices, "WavLM")
    acoustic = np.asarray(acoustic_reference, dtype=np.float64)
    if not (gpt2.shape[0] == wavlm.shape[0] == acoustic.shape[0] == y_joint.shape[0]):
        raise ValueError(
            f"Feature/Y row mismatch: GPT-2={gpt2.shape}, WavLM={wavlm.shape}, acoustic={acoustic.shape}, Y={y_joint.shape}"
        )
    if not (np.isfinite(gpt2).all() and np.isfinite(wavlm).all() and np.isfinite(acoustic).all()):
        raise ValueError("Non-finite feature values detected")

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output root: {output_root}")
    print(f"Output directory: {analysis}")
    print(f"n_valid_words: {gpt2.shape[0]}")
    print(f"feature shapes: acoustic={acoustic.shape}, gpt2={gpt2.shape}, wavlm={wavlm.shape}")
    print(f"WavLM feature path: {wavlm_path}")

    features: dict[str, np.ndarray] = {
        "gpt2": gpt2,
        "gpt2_wavlm": np.concatenate([gpt2, wavlm], axis=1),
        "gpt2_acoustic": np.concatenate([gpt2, acoustic], axis=1),
        "gpt2_acoustic_wavlm": np.concatenate([gpt2, acoustic, wavlm], axis=1),
    }
    subject_prediction_paths = compute_and_save_predictions(
        prediction_dir, features, y_joint, subject_y, window_names, args.skip_existing_predictions
    )

    prediction_means = summarize_prediction_model_means(subject_prediction_paths)
    prediction_means_path = analysis / "wavlm_high_error_temporal_prediction_model_means.csv"
    prediction_means.to_csv(prediction_means_path, index=False)

    subjects, audit = high_error_temporal_analysis(subject_prediction_paths, output_root, args.pool_fraction)
    subject_path = analysis / "wavlm_high_error_temporal_subject_results.csv"
    audit_path = analysis / "wavlm_high_error_temporal_pool_audit.csv"
    subjects.to_csv(subject_path, index=False)
    audit.to_csv(audit_path, index=False)

    summary = summarize_window_statistics(subjects, args.n_perm)
    summary_path = analysis / "wavlm_high_error_temporal_statistics.csv"
    summary.to_csv(summary_path, index=False)

    aggregate_subjects, aggregate_stats = summarize_aggregate_statistics(subjects, args.n_perm)
    aggregate_subjects_path = analysis / "wavlm_high_error_temporal_aggregate_subject_results.csv"
    aggregate_stats_path = analysis / "wavlm_high_error_temporal_aggregate_statistics.csv"
    aggregate_subjects.to_csv(aggregate_subjects_path, index=False)
    aggregate_stats.to_csv(aggregate_stats_path, index=False)

    fig_paths = make_figures(figures, summary, aggregate_stats)
    decision = decide(summary, aggregate_stats)
    input_info = {
        "output_root": output_root,
        "gpt2_path": gpt2_path,
        "wavlm_path": wavlm_path,
        "n_valid_words": gpt2.shape[0],
        "acoustic_shape": acoustic.shape,
        "gpt2_shape": gpt2.shape,
        "wavlm_shape": wavlm.shape,
        "y_joint_shape": y_joint.shape,
    }
    write_reports(
        analysis,
        figures,
        paper_tables,
        input_info,
        prediction_means,
        audit,
        subjects,
        summary,
        aggregate_subjects,
        aggregate_stats,
        decision,
        fig_paths,
    )

    generated = [
        prediction_means_path,
        subject_path,
        audit_path,
        summary_path,
        aggregate_subjects_path,
        aggregate_stats_path,
        analysis / "wavlm_high_error_temporal_input_audit.md",
        analysis / "wavlm_high_error_temporal_report.md",
        analysis / "v16_step68_decision.md",
        paper_tables / "SuppTable_wavlm_high_error_temporal_profile.csv",
        *fig_paths,
    ]

    print("Generated files:")
    for path in generated:
        print(f"- {path}")
    print(f"high-error temporal status: {decision['high_error_temporal_status']}")
    print(f"aggregate high-error delta: {decision['aggregate_high_error_delta']:.6f}")
    print(f"aggregate high-error positive subjects: {decision['aggregate_high_error_positive_subjects']}/9")
    print(f"aggregate high-error signflip p: {decision['aggregate_high_error_signflip_p']:.5f}")
    print(f"aggregate high-minus-low delta: {decision['aggregate_high_minus_low_delta']:.6f}")
    print(f"aggregate high-minus-low positive subjects: {decision['aggregate_high_minus_low_positive_subjects']}/9")
    print(f"aggregate high-minus-low signflip p: {decision['aggregate_high_minus_low_signflip_p']:.5f}")
    print(f"acoustic-controlled high-error delta: {decision['aggregate_acoustic_controlled_high_error_delta']:.6f}")
    print(f"acoustic-controlled high-error positive subjects: {decision['aggregate_acoustic_controlled_high_error_positive_subjects']}/9")
    print(f"acoustic-controlled high-error signflip p: {decision['aggregate_acoustic_controlled_high_error_signflip_p']:.5f}")
    print(f"strongest high-minus-low window: {decision['strongest_high_minus_low_window']}")
    print(f"FDR-supported high-minus-low windows: {decision['fdr_supported_high_minus_low_windows']}")
    print(f"final recommendation: {decision['final_recommendation']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)
