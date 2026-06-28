#!/usr/bin/env python3
"""Step 66: WavLM temporal-shift control for the v16 PodcastECoG reframe.

This script reuses existing WavLM features and existing word-level ECoG arrays.
It does NOT re-extract WavLM features, train new neural/audio models, or touch the
raw dataset. It tests whether the GPT-2+WavLM residual gain depends on local
word-audio alignment by shifting WavLM feature rows relative to the transcript.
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
except Exception:  # pragma: no cover - scipy is expected but optional
    stats = None


SCRIPT_VERSION = "66.0_wavlm_temporal_shift_control_2026-06-23"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
SCRIPT06 = PROJECT_ROOT / "scripts" / "06_run_acoustic_encoding.py"
SUBJECTS = tuple(f"sub-{idx:02d}" for idx in range(1, 10))
DEFAULT_SHIFTS = (-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20)
SEED = 20260623


# Frozen anchors from the v16 reframe. These are used only for sanity text.
FROZEN = {
    "gpt2_mean_r_full_valid": 0.033781,
    "wavlm_mean_r_full_valid": 0.036511,
    "gpt2_wavlm_mean_r_full_valid": 0.041967,
    "gpt2_wavlm_delta_full_valid": 0.008186,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run WavLM temporal shift control using cached WavLM features."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--shifts", nargs="+", type=int, default=list(DEFAULT_SHIFTS))
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse rows already present in shift_subject_results.csv.",
    )
    parser.add_argument(
        "--fusion-only",
        action="store_true",
        help="Only run GPT-2 baseline and GPT-2+shifted-WavLM fusion, not WavLM-alone shifted models.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    path = resolve_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if "output_root" not in cfg:
        raise KeyError("paths.yaml must contain output_root")
    return cfg


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_module(name: str, path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required shared encoding script not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENCODING = load_module("step66_encoding_shared", SCRIPT06)


def trim_array(arr: np.ndarray, max_shift: int) -> np.ndarray:
    if max_shift == 0:
        return arr
    return arr[max_shift:-max_shift]


def safe_pearson_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Return window x channel Pearson r matrix."""
    out = np.full(y.shape[1:], np.nan, dtype=np.float64)
    for window_idx in range(y.shape[1]):
        for channel_idx in range(y.shape[2]):
            out[window_idx, channel_idx], _ = ENCODING.safe_pearson(
                y[:, window_idx, channel_idx], pred[:, window_idx, channel_idx]
            )
    return out


def summarize_corr(subject: str, shift: int, model: str, corr: np.ndarray, n_words: int) -> dict[str, Any]:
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
        "shift_words": int(shift),
        "model": model,
        "mean_r": mean_r,
        "median_r": median_r,
        "top10_mean_r": top10_mean_r,
        "max_r": max_r,
        "n_valid_words_after_trim": int(n_words),
    }


def run_joint_encoding(
    x: np.ndarray,
    y_joint: np.ndarray,
    subject_y: dict[str, np.ndarray],
    shift: int,
    model: str,
) -> list[dict[str, Any]]:
    print(f"[shift {shift:+d} {model}] X={x.shape} Y={y_joint.shape}", flush=True)
    pred, _, _, _, _, warnings_list, library_warnings = ENCODING.run_encoding(x, y_joint)
    print(
        f"[shift {shift:+d} {model}] encoding warnings={len(warnings_list)} library_warnings={library_warnings}",
        flush=True,
    )
    rows: list[dict[str, Any]] = []
    cursor = 0
    for subject in SUBJECTS:
        y = subject_y[subject]
        n_channels = y.shape[2]
        subject_pred = pred[:, :, cursor : cursor + n_channels]
        corr = safe_pearson_matrix(y, subject_pred)
        rows.append(summarize_corr(subject, shift, model, corr, len(x)))
        cursor += n_channels
    if cursor != y_joint.shape[2]:
        raise RuntimeError(f"Subject-channel cursor mismatch: cursor={cursor}, joint_channels={y_joint.shape[2]}")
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


def paired_test_rows(name: str, values: np.ndarray, n_perm: int) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "contrast": name,
            "mean_delta": np.nan,
            "positive_subjects": 0,
            "n_subjects": 0,
            "paired_t_p": np.nan,
            "wilcoxon_p": np.nan,
            "signflip_permutation_p": np.nan,
        }
    t_p = np.nan
    wilcoxon_p = np.nan
    if stats is not None:
        try:
            t_p = float(stats.ttest_1samp(values, 0.0).pvalue)
        except Exception:
            t_p = np.nan
        try:
            wilcoxon_p = float(stats.wilcoxon(values).pvalue)
        except Exception:
            wilcoxon_p = np.nan
    return {
        "contrast": name,
        "mean_delta": float(values.mean()),
        "positive_subjects": int((values > 0).sum()),
        "n_subjects": int(values.size),
        "paired_t_p": t_p,
        "wilcoxon_p": wilcoxon_p,
        "signflip_permutation_p": signflip_p(values, n_perm, seed=SEED + 17),
    }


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
    # Prefer files that look like word-level feature matrices.
    ranked = sorted(
        candidates,
        key=lambda p: ("word" not in p.name.lower(), "feature" not in p.name.lower(), len(str(p))),
    )
    return ranked[0]


def has_complete_rows(df: pd.DataFrame, model: str, shift: int) -> bool:
    if df.empty:
        return False
    subset = df[(df["model"].astype(str) == model) & (df["shift_words"].astype(int) == int(shift))]
    return set(subset["subject"].astype(str)) >= set(SUBJECTS)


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
                text = str(val).replace("|", "/")
                vals.append(text)
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    shifts = sorted(set(int(v) for v in args.shifts))
    if not shifts:
        raise ValueError("At least one shift is required")
    if 0 not in shifts:
        print("WARNING: shift 0 was not requested; alignment contrasts will be limited.", flush=True)
    max_shift = max(abs(v) for v in shifts)
    config = load_config(args.config)
    output_root = resolve_path(config["output_root"])

    analysis = output_root / "analysis" / "wavlm_temporal_shift_control"
    figures = output_root / "figures" / "wavlm_temporal_shift_control"
    paper_tables = output_root / "paper_ready" / "tables"
    for path in (analysis, figures, paper_tables):
        path.mkdir(parents=True, exist_ok=True)

    result_path = analysis / "wavlm_shift_subject_results.csv"
    existing = pd.read_csv(result_path) if args.skip_existing and result_path.is_file() else pd.DataFrame()
    rows: list[dict[str, Any]] = existing.to_dict("records") if not existing.empty else []

    # Load ECoG responses and validate that all subjects use the same valid word index sequence.
    subject_y: dict[str, np.ndarray] = {}
    valid_indices: np.ndarray | None = None
    word_counts = []
    for subject in SUBJECTS:
        npz_path = output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing word-level dataset for {subject}: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as data:
            y = np.asarray(data["Y_ecog"], dtype=np.float64)
            valid = np.asarray(data["valid_word_indices"], dtype=np.int64)
        if valid_indices is None:
            valid_indices = valid
        elif not np.array_equal(valid_indices, valid):
            raise ValueError(f"valid_word_indices mismatch for {subject}")
        y_trim = trim_array(y, max_shift)
        subject_y[subject] = y_trim
        word_counts.append(y_trim.shape[0])
    if valid_indices is None:
        raise RuntimeError("No subjects loaded")
    if len(set(word_counts)) != 1:
        raise RuntimeError(f"Trimmed word counts differ across subjects: {word_counts}")
    n_words_trimmed = int(word_counts[0])
    y_joint = np.concatenate([subject_y[s] for s in SUBJECTS], axis=2)

    # Load cached features. No feature extraction is performed here.
    gpt2_path = output_root / "features" / "gpt2_layer24_word_mean_all5136.npy"
    wavlm_path = find_wavlm_feature_path(output_root)
    gpt2_valid = read_feature_matrix(gpt2_path, valid_indices, "GPT-2")
    wavlm_valid = read_feature_matrix(wavlm_path, valid_indices, "WavLM")
    if gpt2_valid.shape[0] != wavlm_valid.shape[0]:
        raise ValueError(f"GPT-2/WavLM valid row mismatch: {gpt2_valid.shape} vs {wavlm_valid.shape}")
    if wavlm_valid.shape[0] <= 2 * max_shift:
        raise ValueError(f"Not enough valid words ({wavlm_valid.shape[0]}) for max_shift={max_shift}")

    center_indices = np.arange(max_shift, wavlm_valid.shape[0] - max_shift) if max_shift else np.arange(wavlm_valid.shape[0])
    gpt2_trim = wavlm_valid_trim = None  # names set below only to make shape checks explicit
    gpt2_trim = gpt2_valid[center_indices]
    wavlm_valid_trim = wavlm_valid[center_indices]
    if gpt2_trim.shape[0] != n_words_trimmed or wavlm_valid_trim.shape[0] != n_words_trimmed:
        raise RuntimeError(
            f"Trimmed feature/Y mismatch: GPT-2={gpt2_trim.shape}, WavLM={wavlm_valid_trim.shape}, Y={n_words_trimmed}"
        )

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Output root: {output_root}")
    print(f"Output directory: {analysis}")
    print(f"Shifts: {shifts}; max_shift={max_shift}; n_words_after_trim={n_words_trimmed}")
    print(f"WavLM feature path: {wavlm_path}")

    if not has_complete_rows(existing, "gpt2_baseline_trimmed", 0):
        rows.extend(run_joint_encoding(gpt2_trim, y_joint, subject_y, 0, "gpt2_baseline_trimmed"))
        pd.DataFrame(rows).to_csv(result_path, index=False)
    else:
        print("[gpt2_baseline_trimmed] reused existing rows", flush=True)

    for shift in shifts:
        shifted_wavlm = wavlm_valid[center_indices + shift]
        model_jobs: list[tuple[str, np.ndarray]] = []
        if not args.fusion_only:
            model_jobs.append(("wavlm_shift", shifted_wavlm))
        model_jobs.append(("gpt2_wavlm_shift", np.concatenate([gpt2_trim, shifted_wavlm], axis=1)))
        for model, x in model_jobs:
            if has_complete_rows(existing, model, shift):
                print(f"[shift {shift:+d} {model}] reused existing rows", flush=True)
                continue
            rows.extend(run_joint_encoding(x, y_joint, subject_y, shift, model))
            pd.DataFrame(rows).to_csv(result_path, index=False)

    results = pd.DataFrame(rows).drop_duplicates(["subject", "shift_words", "model"], keep="last")
    results.to_csv(result_path, index=False)

    # Delta over the trimmed GPT-2 baseline.
    baseline = (
        results[results["model"].eq("gpt2_baseline_trimmed")]
        .set_index("subject")["mean_r"]
        .astype(float)
    )
    fusion = results[results["model"].eq("gpt2_wavlm_shift")].copy()
    delta_rows = []
    for _, row in fusion.iterrows():
        subj = str(row["subject"])
        delta_rows.append(
            {
                "subject": subj,
                "shift_words": int(row["shift_words"]),
                "gpt2_trimmed_mean_r": float(baseline.loc[subj]),
                "gpt2_wavlm_shift_mean_r": float(row["mean_r"]),
                "delta_over_gpt2_trimmed": float(row["mean_r"] - baseline.loc[subj]),
            }
        )
    delta = pd.DataFrame(delta_rows).sort_values(["shift_words", "subject"])
    delta_path = analysis / "wavlm_shift_delta_results.csv"
    delta.to_csv(delta_path, index=False)

    # Per-shift statistics.
    stat_rows = []
    for shift, group in delta.groupby("shift_words"):
        values = group["delta_over_gpt2_trimmed"].to_numpy(dtype=float)
        single_mean = np.nan
        if not args.fusion_only:
            single = results[(results["model"] == "wavlm_shift") & (results["shift_words"].astype(int) == int(shift))]
            single_mean = float(single["mean_r"].astype(float).mean()) if not single.empty else np.nan
        t_p = np.nan
        wilcoxon_p = np.nan
        if stats is not None:
            try:
                t_p = float(stats.ttest_1samp(values, 0.0).pvalue)
            except Exception:
                t_p = np.nan
            try:
                wilcoxon_p = float(stats.wilcoxon(values).pvalue)
            except Exception:
                wilcoxon_p = np.nan
        stat_rows.append(
            {
                "shift_words": int(shift),
                "wavlm_shift_single_mean_r": single_mean,
                "gpt2_wavlm_shift_mean_r": float(group["gpt2_wavlm_shift_mean_r"].astype(float).mean()),
                "group_delta_over_gpt2_trimmed": float(values.mean()),
                "positive_subjects": int((values > 0).sum()),
                "n_subjects": int(values.size),
                "n_valid_words_after_trim": n_words_trimmed,
                "paired_t_p": t_p,
                "wilcoxon_p": wilcoxon_p,
                "signflip_permutation_p": signflip_p(values, args.n_perm, seed=SEED + int(shift) + 5000),
            }
        )
    stats_df = pd.DataFrame(stat_rows).sort_values("shift_words")
    stats_df["fdr_p_across_shifts"] = fdr_bh(stats_df["signflip_permutation_p"].to_numpy(dtype=float))
    stats_path = analysis / "wavlm_shift_statistics.csv"
    stats_df.to_csv(stats_path, index=False)
    stats_df.to_csv(paper_tables / "SuppTable_wavlm_temporal_shift_control.csv", index=False)

    # Alignment contrasts.
    contrast_rows = []
    pivot = delta.pivot(index="subject", columns="shift_words", values="delta_over_gpt2_trimmed")
    if 0 in pivot.columns:
        shift0 = pivot[0].astype(float)
        far_cols = [c for c in pivot.columns if abs(int(c)) in (10, 20)]
        near_cols = [c for c in pivot.columns if abs(int(c)) in (1, 2)]
        if far_cols:
            far_mean = pivot[far_cols].astype(float).mean(axis=1)
            contrast_rows.append(paired_test_rows("shift0_minus_far_mean_abs10_abs20", (shift0 - far_mean).to_numpy(), args.n_perm))
        if near_cols:
            near_mean = pivot[near_cols].astype(float).mean(axis=1)
            contrast_rows.append(paired_test_rows("shift0_minus_near_mean_abs1_abs2", (shift0 - near_mean).to_numpy(), args.n_perm))
        # Is shift 0 each participant's best tested shift?
        best_shift_per_subject = pivot.astype(float).idxmax(axis=1)
        contrast_rows.append(
            {
                "contrast": "shift0_is_subject_best_shift_count",
                "mean_delta": float((best_shift_per_subject == 0).mean()),
                "positive_subjects": int((best_shift_per_subject == 0).sum()),
                "n_subjects": int(best_shift_per_subject.size),
                "paired_t_p": np.nan,
                "wilcoxon_p": np.nan,
                "signflip_permutation_p": np.nan,
            }
        )
    contrasts_df = pd.DataFrame(contrast_rows)
    contrasts_path = analysis / "wavlm_shift_contrasts.csv"
    contrasts_df.to_csv(contrasts_path, index=False)

    # Decision logic.
    aligned_row = stats_df[stats_df["shift_words"].eq(0)]
    if not aligned_row.empty:
        aligned_delta = float(aligned_row.iloc[0]["group_delta_over_gpt2_trimmed"])
        aligned_pos = int(aligned_row.iloc[0]["positive_subjects"])
        aligned_p = float(aligned_row.iloc[0]["signflip_permutation_p"])
    else:
        aligned_delta, aligned_pos, aligned_p = np.nan, 0, np.nan
    strongest_row = stats_df.loc[stats_df["group_delta_over_gpt2_trimmed"].astype(float).idxmax()]
    strongest_shift = int(strongest_row["shift_words"])
    strongest_delta = float(strongest_row["group_delta_over_gpt2_trimmed"])
    far_contrast = contrasts_df[contrasts_df["contrast"].eq("shift0_minus_far_mean_abs10_abs20")]
    if not far_contrast.empty:
        zero_minus_far = float(far_contrast.iloc[0]["mean_delta"])
        zero_minus_far_p = float(far_contrast.iloc[0]["signflip_permutation_p"])
        zero_minus_far_pos = int(far_contrast.iloc[0]["positive_subjects"])
    else:
        zero_minus_far, zero_minus_far_p, zero_minus_far_pos = np.nan, np.nan, 0

    if np.isfinite(aligned_delta) and aligned_delta > 0 and aligned_pos >= 7 and np.isfinite(zero_minus_far) and zero_minus_far > 0 and zero_minus_far_pos >= 7:
        alignment_status = "PASS_ALIGNMENT_SUPPORT"
    elif np.isfinite(aligned_delta) and aligned_delta > 0 and aligned_pos >= 6:
        alignment_status = "PARTIAL_ALIGNMENT_SUPPORT"
    elif np.isfinite(aligned_delta):
        alignment_status = "WEAK_OR_NO_ALIGNMENT_SUPPORT"
    else:
        alignment_status = "UNCLEAR_NO_SHIFT0"

    if strongest_shift == 0:
        peak_status = "SHIFT0_IS_GROUP_MAX"
    elif abs(strongest_shift) <= 2:
        peak_status = "NEAR_ZERO_GROUP_MAX"
    else:
        peak_status = "FAR_SHIFT_GROUP_MAX_WARNING"

    if alignment_status == "PASS_ALIGNMENT_SUPPORT" and peak_status in {"SHIFT0_IS_GROUP_MAX", "NEAR_ZERO_GROUP_MAX"}:
        final_recommendation = "PROCEED_WAVLM_ALIGNMENT_SUPPORTED_PENDING_ACOUSTIC_AND_HIGH_ERROR_CONTROLS"
    elif alignment_status == "PARTIAL_ALIGNMENT_SUPPORT":
        final_recommendation = "PROCEED_WITH_CAUTION_ALIGNMENT_PARTIAL_CONTINUE_CONTROLS"
    else:
        final_recommendation = "DO_NOT_STRENGTHEN_WAVLM_CLAIM_UNTIL_SHIFT_PATTERN_REVIEWED"

    # Plot.
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    ax.plot(stats_df["shift_words"], stats_df["group_delta_over_gpt2_trimmed"], marker="o")
    ax.axvline(0, linestyle="--", linewidth=1.0)
    ax.axhline(0, linewidth=0.8)
    ax.set_xlabel("WavLM feature shift relative to transcript word (words)")
    ax.set_ylabel("GPT-2+WavLM delta over trimmed GPT-2")
    ax.set_title("Step 66 WavLM temporal-shift control")
    fig_path = figures / "FigS_wavlm_temporal_shift_control.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    # Audit files.
    inputs_report = analysis / "wavlm_shift_input_audit.md"
    inputs_report.write_text(
        "\n".join(
            [
                "# Step 66 input audit", "",
                f"- Script version: `{SCRIPT_VERSION}`.",
                f"- Output root: `{output_root}`.",
                f"- GPT-2 feature file: `{gpt2_path}`; shape after valid selection: `{list(gpt2_valid.shape)}`.",
                f"- WavLM feature file: `{wavlm_path}`; shape after valid selection: `{list(wavlm_valid.shape)}`.",
                f"- Valid words before shift trimming: `{len(valid_indices)}`.",
                f"- Max absolute shift: `{max_shift}` words.",
                f"- Valid words after shift trimming: `{n_words_trimmed}`.",
                f"- Joint ECoG shape after trimming: `{list(y_joint.shape)}`.",
                "- This script reuses cached WavLM features only; it does not re-extract audio features.",
                "- Delta values are computed against a GPT-2 baseline rerun on the same trimmed word set.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    report = analysis / "wavlm_temporal_shift_control_report.md"
    report.write_text(
        "\n".join(
            [
                "# Step 66 WavLM temporal-shift control", "",
                "## Purpose", "",
                "This analysis tests whether the GPT-2+WavLM residual gain depends on local word-audio alignment. WavLM feature rows are shifted relative to transcript words while the ECoG responses and GPT-2 features remain fixed. The GPT-2 baseline is rerun on the same shift-trimmed word set.", "",
                "## Key results", "",
                f"- Alignment status: `{alignment_status}`.",
                f"- Peak status: `{peak_status}`.",
                f"- Shift 0 delta over trimmed GPT-2: `{aligned_delta:.6f}`; positive subjects `{aligned_pos}/9`; sign-flip p `{aligned_p:.6g}`.",
                f"- Strongest tested shift: `{strongest_shift:+d}` words; delta `{strongest_delta:.6f}`.",
                f"- Shift 0 minus far-shift mean (±10/±20): `{zero_minus_far:.6f}`; positive subjects `{zero_minus_far_pos}/9`; sign-flip p `{zero_minus_far_p:.6g}`.",
                f"- Final recommendation: `{final_recommendation}`.",
                "", "## Per-shift statistics", "",
                markdown_table(stats_df), "",
                "## Alignment contrasts", "",
                markdown_table(contrasts_df), "",
                "## Interpretation guardrails", "",
                "- A zero or near-zero peak supports local word-audio alignment, but does not prove millisecond-precise timing.",
                "- Because Step 64c allowed only `local word-aligned speech/audio context`, this result should not be described as strict pre-onset causal evidence.",
                "- If far shifts remain similarly strong, WavLM should be treated cautiously until additional leakage/alignment controls are reviewed.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    decision = analysis / "v16_step66_decision.md"
    decision.write_text(
        "\n".join(
            [
                "# Step 66 decision", "",
                f"- Alignment status: `{alignment_status}`.",
                f"- Peak status: `{peak_status}`.",
                f"- Overall recommendation: `{final_recommendation}`.",
                "", "## Can WavLM remain v16 core evidence?", "",
                "YES, with cautious wording." if final_recommendation.startswith("PROCEED") else "NOT YET. Review the shift pattern before strengthening WavLM-centered claims.",
                "", "## Can the manuscript claim strict causal pre-onset context?", "",
                "NO. Step 64c still restricts wording to local word-aligned speech/audio context.",
                "", "## What remains before final manuscript?", "",
                "- Step 67 GPT-2+Acoustic+WavLM acoustic control.",
                "- Step 68 WavLM high-error temporal profile.",
                "- Final v16 evidence integration after all WavLM controls are complete.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    generated = [
        result_path,
        delta_path,
        stats_path,
        contrasts_path,
        inputs_report,
        report,
        decision,
        fig_path,
        paper_tables / "SuppTable_wavlm_temporal_shift_control.csv",
    ]
    print("Generated files:")
    for path in generated:
        print(f"- {path}")
    print(f"alignment status: {alignment_status}")
    print(f"peak status: {peak_status}")
    print(f"shift0 delta: {aligned_delta:.6f}")
    print(f"shift0 positive subjects: {aligned_pos}/9")
    print(f"shift0 signflip p: {aligned_p:.6g}")
    print(f"shift0 minus far mean: {zero_minus_far:.6f}")
    print(f"shift0 minus far positive subjects: {zero_minus_far_pos}/9")
    print(f"shift0 minus far signflip p: {zero_minus_far_p:.6g}")
    print(f"strongest shift: {strongest_shift:+d}")
    print(f"final recommendation: {final_recommendation}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        raise
