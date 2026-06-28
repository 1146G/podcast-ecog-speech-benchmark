#!/usr/bin/env python3
"""Step 67: GPT-2 + Acoustic + WavLM acoustic control for v16 PodcastECoG.

This script tests whether the WavLM residual gain beyond GPT-2 remains after
adding low-level acoustic features to the baseline. It reuses cached WavLM,
GPT-2, acoustic word-level features, and existing word-level ECoG responses.

It does NOT re-extract WavLM features, modify raw data, modify old manuscripts,
or add a new representation family.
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

SCRIPT_VERSION = "67.0_wavlm_acoustic_control_2026-06-23"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
SCRIPT06 = PROJECT_ROOT / "scripts" / "06_run_acoustic_encoding.py"
SUBJECTS = tuple(f"sub-{idx:02d}" for idx in range(1, 10))
SEED = 20260623

FROZEN = {
    "gpt2_mean_r": 0.033781,
    "gpt2_wavlm_mean_r": 0.041967,
    "gpt2_wavlm_delta": 0.008186,
}

MODEL_ORDER = (
    "acoustic",
    "wavlm",
    "gpt2",
    "gpt2_acoustic",
    "gpt2_wavlm",
    "gpt2_acoustic_wavlm",
)

MODEL_LABELS = {
    "acoustic": "Acoustic",
    "wavlm": "WavLM",
    "gpt2": "GPT-2",
    "gpt2_acoustic": "GPT-2+Acoustic",
    "gpt2_wavlm": "GPT-2+WavLM",
    "gpt2_acoustic_wavlm": "GPT-2+Acoustic+WavLM",
}

CORE_DELTAS = (
    "delta_gpt2_acoustic_over_gpt2",
    "delta_gpt2_wavlm_over_gpt2",
    "delta_wavlm_over_gpt2_acoustic",
    "delta_acoustic_over_gpt2_wavlm",
    "delta_triple_over_gpt2",
)

DELTA_LABELS = {
    "delta_gpt2_acoustic_over_gpt2": "GPT-2+Acoustic - GPT-2",
    "delta_gpt2_wavlm_over_gpt2": "GPT-2+WavLM - GPT-2",
    "delta_wavlm_over_gpt2_acoustic": "GPT-2+Acoustic+WavLM - GPT-2+Acoustic",
    "delta_acoustic_over_gpt2_wavlm": "GPT-2+Acoustic+WavLM - GPT-2+WavLM",
    "delta_triple_over_gpt2": "GPT-2+Acoustic+WavLM - GPT-2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Step 67 WavLM acoustic control.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse complete rows already present in wavlm_acoustic_control_subject_results.csv.",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Run only GPT-2, GPT-2+Acoustic, GPT-2+WavLM, and GPT-2+Acoustic+WavLM.",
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
        raise FileNotFoundError(f"Required shared encoding script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENCODING = load_module("step67_encoding_shared", SCRIPT06)


def safe_pearson_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = np.full(y.shape[1:], np.nan, dtype=np.float64)
    for window_idx in range(y.shape[1]):
        for channel_idx in range(y.shape[2]):
            out[window_idx, channel_idx], _ = ENCODING.safe_pearson(
                y[:, window_idx, channel_idx], pred[:, window_idx, channel_idx]
            )
    return out


def summarize_corr(subject: str, model: str, corr: np.ndarray, n_words: int) -> dict[str, Any]:
    values = corr[np.isfinite(corr)]
    if values.size == 0:
        mean_r = median_r = max_r = top10_mean_r = np.nan
    else:
        mean_r = float(values.mean())
        median_r = float(np.median(values))
        max_r = float(values.max())
        channel_max = np.nanmax(corr, axis=0)
        finite_channel_max = channel_max[np.isfinite(channel_max)]
        if finite_channel_max.size:
            n_top = max(1, int(math.ceil(finite_channel_max.size * 0.10)))
            top10_mean_r = float(np.sort(finite_channel_max)[-n_top:].mean())
        else:
            top10_mean_r = np.nan
    return {
        "subject": subject,
        "model": model,
        "model_label": MODEL_LABELS.get(model, model),
        "mean_r": mean_r,
        "median_r": median_r,
        "top10_mean_r": top10_mean_r,
        "max_r": max_r,
        "n_valid_words": int(n_words),
    }


def summarize_window_corr(subject: str, model: str, corr: np.ndarray, window_names: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for window_idx in range(corr.shape[0]):
        values = corr[window_idx]
        finite = values[np.isfinite(values)]
        rows.append(
            {
                "subject": subject,
                "model": model,
                "model_label": MODEL_LABELS.get(model, model),
                "window_index": int(window_idx),
                "window_name": str(window_names[window_idx]) if window_idx < len(window_names) else str(window_idx),
                "mean_r": float(finite.mean()) if finite.size else np.nan,
                "median_r": float(np.median(finite)) if finite.size else np.nan,
                "n_channels": int(finite.size),
            }
        )
    return rows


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
        "contrast": name,
        "mean_delta": float(arr.mean()) if arr.size else np.nan,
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


def has_complete_rows(df: pd.DataFrame, model: str) -> bool:
    if df.empty:
        return False
    if not {"model", "subject"}.issubset(df.columns):
        return False
    subset = df[df["model"].astype(str) == model]
    return set(subset["subject"].astype(str)) >= set(SUBJECTS)


def run_joint_encoding(
    x: np.ndarray,
    y_joint: np.ndarray,
    subject_y: dict[str, np.ndarray],
    window_names_by_subject: dict[str, np.ndarray],
    model: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    print(f"[{model}] X={x.shape} Y={y_joint.shape}", flush=True)
    pred, _, _, _, _, warnings_list, library_warnings = ENCODING.run_encoding(x, y_joint)
    print(f"[{model}] encoding warnings={len(warnings_list)} library_warnings={library_warnings}", flush=True)
    subject_rows: list[dict[str, Any]] = []
    window_rows: list[dict[str, Any]] = []
    cursor = 0
    for subject in SUBJECTS:
        y = subject_y[subject]
        n_channels = y.shape[2]
        subject_pred = pred[:, :, cursor : cursor + n_channels]
        corr = safe_pearson_matrix(y, subject_pred)
        subject_rows.append(summarize_corr(subject, model, corr, len(x)))
        window_rows.extend(summarize_window_corr(subject, model, corr, window_names_by_subject[subject]))
        cursor += n_channels
    if cursor != y_joint.shape[2]:
        raise RuntimeError(f"Subject-channel cursor mismatch: cursor={cursor}, joint_channels={y_joint.shape[2]}")
    return subject_rows, window_rows


def make_delta_tables(subject_results: pd.DataFrame, window_results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    subj_pivot = subject_results.pivot(index="subject", columns="model", values="mean_r").reset_index()
    for model in MODEL_ORDER:
        if model not in subj_pivot.columns:
            subj_pivot[model] = np.nan
    subj_pivot["delta_gpt2_acoustic_over_gpt2"] = subj_pivot["gpt2_acoustic"] - subj_pivot["gpt2"]
    subj_pivot["delta_gpt2_wavlm_over_gpt2"] = subj_pivot["gpt2_wavlm"] - subj_pivot["gpt2"]
    subj_pivot["delta_wavlm_over_gpt2_acoustic"] = subj_pivot["gpt2_acoustic_wavlm"] - subj_pivot["gpt2_acoustic"]
    subj_pivot["delta_acoustic_over_gpt2_wavlm"] = subj_pivot["gpt2_acoustic_wavlm"] - subj_pivot["gpt2_wavlm"]
    subj_pivot["delta_triple_over_gpt2"] = subj_pivot["gpt2_acoustic_wavlm"] - subj_pivot["gpt2"]

    win_pivot = window_results.pivot_table(
        index=["subject", "window_index", "window_name"], columns="model", values="mean_r", aggfunc="mean"
    ).reset_index()
    for model in MODEL_ORDER:
        if model not in win_pivot.columns:
            win_pivot[model] = np.nan
    win_pivot["delta_gpt2_acoustic_over_gpt2"] = win_pivot["gpt2_acoustic"] - win_pivot["gpt2"]
    win_pivot["delta_gpt2_wavlm_over_gpt2"] = win_pivot["gpt2_wavlm"] - win_pivot["gpt2"]
    win_pivot["delta_wavlm_over_gpt2_acoustic"] = win_pivot["gpt2_acoustic_wavlm"] - win_pivot["gpt2_acoustic"]
    win_pivot["delta_acoustic_over_gpt2_wavlm"] = win_pivot["gpt2_acoustic_wavlm"] - win_pivot["gpt2_wavlm"]
    win_pivot["delta_triple_over_gpt2"] = win_pivot["gpt2_acoustic_wavlm"] - win_pivot["gpt2"]
    return subj_pivot, win_pivot


def summarize_window_group(window_delta: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (idx, name), group in window_delta.groupby(["window_index", "window_name"], sort=True):
        row: dict[str, Any] = {"window_index": int(idx), "window_name": name}
        for model in MODEL_ORDER:
            row[f"{model}_mean_r"] = float(group[model].astype(float).mean())
        for delta_name in CORE_DELTAS:
            values = group[delta_name].astype(float).to_numpy()
            row[delta_name] = float(np.nanmean(values))
            row[f"{delta_name}_positive_subjects"] = int(np.nansum(values > 0))
        rows.append(row)
    return pd.DataFrame(rows)


def save_figures(figures_dir: Path, subject_delta: pd.DataFrame, stats_df: pd.DataFrame, window_group: pd.DataFrame) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_means = [float(subject_delta[m].astype(float).mean()) for m in MODEL_ORDER]
    fig1, ax1 = plt.subplots(figsize=(10.5, 5.5), constrained_layout=True)
    ax1.bar([MODEL_LABELS[m] for m in MODEL_ORDER], model_means)
    ax1.tick_params(axis="x", rotation=22)
    ax1.set_ylabel("Group mean Pearson r")
    ax1.set_title("Step 67 WavLM acoustic control: model means")
    for index, value in enumerate(model_means):
        ax1.text(index, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    fig1_path = figures_dir / "FigS_wavlm_acoustic_control_model_means.png"
    fig1.savefig(fig1_path, dpi=180)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    core = stats_df[stats_df["contrast"].isin(CORE_DELTAS)].copy()
    ax2.bar([DELTA_LABELS.get(c, c) for c in core["contrast"]], core["mean_delta"].astype(float))
    ax2.axhline(0, linewidth=0.8)
    ax2.tick_params(axis="x", rotation=25)
    ax2.set_ylabel("Mean delta r")
    ax2.set_title("Step 67 WavLM acoustic control: subject-level deltas")
    fig2_path = figures_dir / "FigS_wavlm_acoustic_control_deltas.png"
    fig2.savefig(fig2_path, dpi=180)
    plt.close(fig2)

    fig3, ax3 = plt.subplots(figsize=(9.0, 5.2), constrained_layout=True)
    ax3.plot(window_group["window_index"], window_group["delta_gpt2_wavlm_over_gpt2"], marker="o", label="GPT-2+WavLM - GPT-2")
    ax3.plot(window_group["window_index"], window_group["delta_wavlm_over_gpt2_acoustic"], marker="o", label="Triple - GPT-2+Acoustic")
    ax3.axhline(0, linewidth=0.8)
    ax3.set_xticks(window_group["window_index"], window_group["window_name"], rotation=20, ha="right")
    ax3.set_ylabel("Group mean delta r")
    ax3.set_title("Step 67 WavLM acoustic control by response window")
    ax3.legend(fontsize=8)
    fig3_path = figures_dir / "FigS_wavlm_acoustic_control_window_profile.png"
    fig3.savefig(fig3_path, dpi=180)
    plt.close(fig3)
    return [fig1_path, fig2_path, fig3_path]


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    output_root = resolve_path(cfg["output_root"])
    analysis = output_root / "analysis" / "wavlm_acoustic_control"
    figures = output_root / "figures" / "wavlm_acoustic_control"
    paper_tables = output_root / "paper_ready" / "tables"
    for path in (analysis, figures, paper_tables):
        path.mkdir(parents=True, exist_ok=True)

    subject_results_path = analysis / "wavlm_acoustic_control_subject_results.csv"
    window_results_path = analysis / "wavlm_acoustic_control_window_results.csv"
    existing_subject = pd.read_csv(subject_results_path) if args.skip_existing and subject_results_path.is_file() else pd.DataFrame()
    existing_window = pd.read_csv(window_results_path) if args.skip_existing and window_results_path.is_file() else pd.DataFrame()
    subject_rows: list[dict[str, Any]] = existing_subject.to_dict("records") if not existing_subject.empty else []
    window_rows: list[dict[str, Any]] = existing_window.to_dict("records") if not existing_window.empty else []

    # Load ECoG responses and acoustic features. All subjects should share the same stimulus features.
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
        "acoustic": acoustic,
        "wavlm": wavlm,
        "gpt2": gpt2,
        "gpt2_acoustic": np.concatenate([gpt2, acoustic], axis=1),
        "gpt2_wavlm": np.concatenate([gpt2, wavlm], axis=1),
        "gpt2_acoustic_wavlm": np.concatenate([gpt2, acoustic, wavlm], axis=1),
    }
    run_models = list(MODEL_ORDER)
    if args.core_only:
        run_models = ["gpt2", "gpt2_acoustic", "gpt2_wavlm", "gpt2_acoustic_wavlm"]

    for model in run_models:
        if has_complete_rows(existing_subject, model):
            print(f"[{model}] reused existing complete rows", flush=True)
            continue
        subj_new, win_new = run_joint_encoding(features[model], y_joint, subject_y, window_names, model)
        subject_rows.extend(subj_new)
        window_rows.extend(win_new)
        pd.DataFrame(subject_rows).drop_duplicates(["subject", "model"], keep="last").to_csv(subject_results_path, index=False)
        pd.DataFrame(window_rows).drop_duplicates(["subject", "model", "window_index"], keep="last").to_csv(window_results_path, index=False)

    subject_results = pd.DataFrame(subject_rows).drop_duplicates(["subject", "model"], keep="last")
    window_results = pd.DataFrame(window_rows).drop_duplicates(["subject", "model", "window_index"], keep="last")
    subject_results.to_csv(subject_results_path, index=False)
    window_results.to_csv(window_results_path, index=False)

    subject_delta, window_delta = make_delta_tables(subject_results, window_results)
    subject_delta_path = analysis / "wavlm_acoustic_control_subject_deltas.csv"
    window_delta_path = analysis / "wavlm_acoustic_control_window_deltas.csv"
    subject_delta.to_csv(subject_delta_path, index=False)
    window_delta.to_csv(window_delta_path, index=False)

    stats_rows = [stat_row(name, subject_delta[name].to_numpy(dtype=float), args.n_perm) for name in CORE_DELTAS]
    stats_df = pd.DataFrame(stats_rows)
    stats_df["fdr_p_across_core_deltas"] = fdr_bh(stats_df["signflip_permutation_p"].to_numpy(dtype=float))
    stats_path = analysis / "wavlm_acoustic_control_statistics.csv"
    stats_df.to_csv(stats_path, index=False)

    window_group = summarize_window_group(window_delta)
    window_group_path = analysis / "wavlm_acoustic_control_window_group_summary.csv"
    window_group.to_csv(window_group_path, index=False)
    window_group.to_csv(paper_tables / "SuppTable_wavlm_acoustic_control.csv", index=False)

    fig_paths = save_figures(figures, subject_delta, stats_df, window_group)

    # Core decision values.
    means = {model: float(subject_delta[model].astype(float).mean()) for model in MODEL_ORDER if model in subject_delta.columns}
    core_row = stats_df[stats_df["contrast"].eq("delta_wavlm_over_gpt2_acoustic")].iloc[0]
    direct_row = stats_df[stats_df["contrast"].eq("delta_gpt2_wavlm_over_gpt2")].iloc[0]
    acoustic_row = stats_df[stats_df["contrast"].eq("delta_gpt2_acoustic_over_gpt2")].iloc[0]
    triple_row = stats_df[stats_df["contrast"].eq("delta_triple_over_gpt2")].iloc[0]
    core_delta = float(core_row["mean_delta"])
    core_pos = int(core_row["positive_subjects"])
    core_p = float(core_row["signflip_permutation_p"])
    core_fdr = float(core_row["fdr_p_across_core_deltas"])

    if core_delta > 0 and core_pos >= 7 and np.isfinite(core_fdr) and core_fdr < 0.05:
        acoustic_control_status = "PASS_WAVLM_REMAINS_AFTER_ACOUSTIC_CONTROL"
    elif core_delta > 0 and core_pos >= 6:
        acoustic_control_status = "PARTIAL_WAVLM_REMAINS_AFTER_ACOUSTIC_CONTROL"
    elif np.isfinite(core_delta):
        acoustic_control_status = "WEAK_OR_NO_WAVLM_AFTER_ACOUSTIC_CONTROL"
    else:
        acoustic_control_status = "UNCLEAR"

    if acoustic_control_status.startswith("PASS"):
        final_recommendation = "PROCEED_WAVLM_ACOUSTIC_CONTROL_SUPPORTED_PENDING_HIGH_ERROR_PROFILE"
    elif acoustic_control_status.startswith("PARTIAL"):
        final_recommendation = "PROCEED_WITH_CAUTION_ACOUSTIC_CONTROL_PARTIAL"
    else:
        final_recommendation = "DO_NOT_STRENGTHEN_WAVLM_CLAIM_UNTIL_ACOUSTIC_CONTROL_REVIEWED"

    input_audit = analysis / "wavlm_acoustic_control_input_audit.md"
    input_audit.write_text(
        "\n".join(
            [
                "# Step 67 input audit", "",
                f"- Script version: `{SCRIPT_VERSION}`.",
                f"- Output root: `{output_root}`.",
                f"- GPT-2 feature file: `{gpt2_path}`; valid-selected shape `{list(gpt2.shape)}`.",
                f"- WavLM feature file: `{wavlm_path}`; valid-selected shape `{list(wavlm.shape)}`.",
                f"- Acoustic features from word-level NPZ; shape `{list(acoustic.shape)}`.",
                f"- Joint ECoG shape: `{list(y_joint.shape)}`.",
                f"- Valid word count: `{gpt2.shape[0]}`.",
                "- This script reuses cached features only and does not modify raw data.",
                "- All tested concatenated models are run through the shared Step 06 RidgeCV pipeline.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    report = analysis / "wavlm_acoustic_control_report.md"
    report.write_text(
        "\n".join(
            [
                "# Step 67 WavLM acoustic control", "",
                "## Purpose", "",
                "This control tests whether the GPT-2+WavLM residual gain remains after adding low-level acoustic features to the baseline. The key contrast is GPT-2+Acoustic+WavLM minus GPT-2+Acoustic.", "",
                "## Key results", "",
                f"- Acoustic-control status: `{acoustic_control_status}`.",
                f"- GPT-2 group mean r: `{means.get('gpt2', np.nan):.6f}`.",
                f"- GPT-2+Acoustic group mean r: `{means.get('gpt2_acoustic', np.nan):.6f}`.",
                f"- GPT-2+WavLM group mean r: `{means.get('gpt2_wavlm', np.nan):.6f}`.",
                f"- GPT-2+Acoustic+WavLM group mean r: `{means.get('gpt2_acoustic_wavlm', np.nan):.6f}`.",
                f"- Direct WavLM fusion delta over GPT-2: `{float(direct_row['mean_delta']):.6f}`; positive `{int(direct_row['positive_subjects'])}/9`; sign-flip p `{float(direct_row['signflip_permutation_p']):.6g}`.",
                f"- Acoustic delta over GPT-2: `{float(acoustic_row['mean_delta']):.6f}`; positive `{int(acoustic_row['positive_subjects'])}/9`; sign-flip p `{float(acoustic_row['signflip_permutation_p']):.6g}`.",
                f"- Core WavLM-after-acoustic delta: `{core_delta:.6f}`; positive `{core_pos}/9`; sign-flip p `{core_p:.6g}`; FDR p `{core_fdr:.6g}`.",
                f"- Triple delta over GPT-2: `{float(triple_row['mean_delta']):.6f}`; positive `{int(triple_row['positive_subjects'])}/9`; sign-flip p `{float(triple_row['signflip_permutation_p']):.6g}`.",
                f"- Final recommendation: `{final_recommendation}`.",
                "", "## Subject-level statistics", "",
                markdown_table(stats_df), "",
                "## Window-level summary", "",
                markdown_table(window_group), "",
                "## Interpretation guardrails", "",
                "- A positive WavLM-after-acoustic delta supports WavLM information beyond the low-level acoustic feature set used here.",
                "- This does not prove a specific mechanism such as prosody, phonetics, or speech rate in isolation.",
                "- Step 64c still restricts wording to local word-aligned speech/audio context, not strict pre-onset causal context.",
                "- Step 68 high-error temporal profiling remains pending.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    decision = analysis / "v16_step67_decision.md"
    decision.write_text(
        "\n".join(
            [
                "# Step 67 decision", "",
                f"- Acoustic-control status: `{acoustic_control_status}`.",
                f"- Overall recommendation: `{final_recommendation}`.",
                "", "## Can WavLM remain v16 core evidence?", "",
                "YES, with cautious wording." if final_recommendation.startswith("PROCEED") else "NOT YET. Review the acoustic control pattern before strengthening WavLM-centered claims.",
                "", "## Does WavLM remain after low-level acoustic control?", "",
                f"Core contrast GPT-2+Acoustic+WavLM minus GPT-2+Acoustic: `{core_delta:.6f}`, positive `{core_pos}/9`, sign-flip p `{core_p:.6g}`, FDR p `{core_fdr:.6g}`.",
                "", "## What remains before final manuscript?", "",
                "- Step 68 WavLM high-error temporal profile.",
                "- Final v16 evidence integration after all WavLM controls are complete.",
                "- Manuscript wording must remain cautious: local word-aligned speech/audio context only.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    generated = [
        subject_results_path,
        window_results_path,
        subject_delta_path,
        window_delta_path,
        stats_path,
        window_group_path,
        input_audit,
        report,
        decision,
        paper_tables / "SuppTable_wavlm_acoustic_control.csv",
        *fig_paths,
    ]
    print("Generated files:")
    for path in generated:
        print(f"- {path}")
    print(f"acoustic control status: {acoustic_control_status}")
    print(f"GPT-2 mean r: {means.get('gpt2', np.nan):.6f}")
    print(f"GPT-2+Acoustic mean r: {means.get('gpt2_acoustic', np.nan):.6f}")
    print(f"GPT-2+WavLM mean r: {means.get('gpt2_wavlm', np.nan):.6f}")
    print(f"GPT-2+Acoustic+WavLM mean r: {means.get('gpt2_acoustic_wavlm', np.nan):.6f}")
    print(f"direct WavLM delta over GPT-2: {float(direct_row['mean_delta']):.6f}")
    print(f"direct WavLM positive subjects: {int(direct_row['positive_subjects'])}/9")
    print(f"direct WavLM signflip p: {float(direct_row['signflip_permutation_p']):.6g}")
    print(f"WavLM after acoustic delta: {core_delta:.6f}")
    print(f"WavLM after acoustic positive subjects: {core_pos}/9")
    print(f"WavLM after acoustic signflip p: {core_p:.6g}")
    print(f"WavLM after acoustic FDR p: {core_fdr:.6g}")
    print(f"final recommendation: {final_recommendation}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise
