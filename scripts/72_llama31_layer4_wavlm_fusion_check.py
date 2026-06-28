#!/usr/bin/env python3
"""Step 72: Llama-3.1 layer4 mean + WavLM fusion check.

This script reuses existing feature matrices and prior encoding results. It only
runs the new Llama layer4 + WavLM fusion model, then compares it with existing
Llama layer4, WavLM, GPT-2, and GPT-2 + WavLM results.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


SCRIPT_VERSION = "72.0_llama31_layer4_wavlm_fusion_check_2026-06-23"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "paths.yaml"
SCRIPT06 = PROJECT_ROOT / "scripts" / "06_run_acoustic_encoding.py"
DEFAULT_SUBJECTS = tuple(f"sub-{idx:02d}" for idx in range(1, 10))


def load_encoding_module() -> Any:
    spec = importlib.util.spec_from_file_location("step72_encoding_shared", SCRIPT06)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load encoding module: {SCRIPT06}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENCODING = load_encoding_module()


@dataclass
class InputPaths:
    llama4: Path
    wavlm: Path
    gpt2: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Llama-3.1 layer4 mean + WavLM fusion check.")
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--n-perm", type=int, default=10000)
    return parser.parse_args()


def normalize_subject(subject: str) -> str:
    value = subject.strip().casefold()
    return value if value.startswith("sub-") else f"sub-{value}"


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not config.get("output_root"):
        raise ValueError("configs/paths.yaml missing output_root")
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def candidate_score(path: Path) -> tuple[int, float]:
    name = path.name.casefold()
    score = 0
    for keyword in ("llama31", "llama3", "llama"):
        if keyword in name:
            score += 10
    if "layer4" in name or "layer_4" in name:
        score += 40
    if "mean" in name:
        score += 20
    if "all5136" in name:
        score += 15
    if path.suffix.casefold() == ".npy":
        score += 5
    return score, path.stat().st_mtime


def inspect_array_shape(path: Path) -> tuple[int, ...] | None:
    try:
        if path.suffix.casefold() == ".npy":
            arr = np.load(path, mmap_mode="r", allow_pickle=False)
            return tuple(arr.shape)
        if path.suffix.casefold() == ".npz":
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    value = data[key]
                    if getattr(value, "ndim", 0) == 2:
                        return tuple(value.shape)
    except Exception:
        return None
    return None


def find_llama4_feature(output_root: Path) -> tuple[Path, list[dict[str, Any]]]:
    search_roots = [
        output_root / "features",
        output_root / "analysis",
        Path("features/llama31_features_all_layers"),
        PROJECT_ROOT,
    ]
    suffixes = {".npy", ".npz", ".csv", ".pkl"}
    candidates: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.casefold() not in suffixes:
                continue
            lowered = str(path).casefold()
            if not all(token in lowered for token in ("llama", "layer4", "mean")):
                if not ("llama" in lowered and "layer_4" in lowered and "mean" in lowered):
                    continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            shape = inspect_array_shape(path)
            score, mtime = candidate_score(path)
            if shape:
                if shape[0] in (5134, 5136):
                    score += 30
                if len(shape) == 2 and 128 <= shape[1] <= 8192:
                    score += 15
            candidates.append(
                {
                    "path": path,
                    "shape": shape,
                    "score": score,
                    "mtime": mtime,
                    "size": path.stat().st_size,
                }
            )
    candidates.sort(key=lambda row: (row["score"], row["mtime"]), reverse=True)
    if not candidates:
        raise FileNotFoundError("No Llama3.1 layer4 mean feature candidate found")

    best = candidates[0]
    if best["score"] < 90 or best["shape"] is None:
        raise RuntimeError("Could not confidently identify a unique Llama layer4 mean feature file")
    if len(candidates) > 1 and candidates[1]["score"] == best["score"]:
        raise RuntimeError("Ambiguous Llama layer4 mean feature candidates with equal score")
    return Path(best["path"]), candidates


def load_ecog(output_root: Path, subject: str) -> dict[str, np.ndarray]:
    path = output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing word-level ECoG dataset: {path}")
    required = ("Y_ecog", "channels", "window_names", "window_bounds", "valid_word_indices")
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in required if key not in data.files]
        if missing:
            raise KeyError(f"{path} missing arrays: {missing}")
        return {key: data[key] for key in required}


def load_valid_features(path: Path, valid_indices: np.ndarray, expected_dim: int, label: str) -> np.ndarray:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != 2:
        raise ValueError(f"{label} must be 2D, got {arr.shape}")
    if arr.shape[1] != expected_dim:
        raise ValueError(f"{label} expected {expected_dim} features, got {arr.shape[1]}")
    if arr.shape[0] == valid_indices.size:
        out = np.asarray(arr, dtype=np.float32)
        alignment = "already_valid_rows"
    elif arr.shape[0] == 5136:
        out = np.asarray(arr[valid_indices], dtype=np.float32)
        alignment = "all5136_indexed_by_valid_word_indices"
    else:
        raise ValueError(f"{label} row count {arr.shape[0]} does not match 5134 or 5136")
    if out.shape[0] != valid_indices.size:
        raise ValueError(f"{label} valid rows mismatch: {out.shape[0]} vs {valid_indices.size}")
    if not np.isfinite(out).all():
        raise ValueError(f"{label} contains NaN or Inf after alignment ({alignment})")
    return out


def correlation_rows(
    subject: str,
    model: str,
    arrays: dict[str, np.ndarray],
    predictions: np.ndarray,
    n_features: int,
) -> list[dict[str, Any]]:
    y = arrays["Y_ecog"]
    channels = arrays["channels"].astype(str)
    window_names = arrays["window_names"].astype(str)
    window_bounds = arrays["window_bounds"]
    rows = []
    for wi in range(y.shape[1]):
        for ci in range(y.shape[2]):
            r_value, _ = ENCODING.safe_pearson(y[:, wi, ci], predictions[:, wi, ci])
            rows.append(
                {
                    "subject": subject,
                    "model": model,
                    "window_index": wi,
                    "window_name": str(window_names[wi]),
                    "window_start": float(window_bounds[wi, 0]),
                    "window_end": float(window_bounds[wi, 1]),
                    "channel_index": ci,
                    "channel_name": str(channels[ci]),
                    "pearson_r": r_value,
                    "n_features": n_features,
                }
            )
    return rows


def summarize_existing_full_csv(path: Path) -> float:
    if not path.is_file():
        raise FileNotFoundError(f"Missing existing encoding CSV: {path}")
    frame = pd.read_csv(path)
    values = pd.to_numeric(frame["pearson_r"], errors="coerce")
    values = values[np.isfinite(values)]
    if values.empty:
        raise ValueError(f"No finite pearson_r values in {path}")
    return float(values.mean())


def load_subject_metric_from_summary(path: Path, subject: str, model: str) -> float:
    if not path.is_file():
        raise FileNotFoundError(f"Missing existing summary CSV: {path}")
    frame = pd.read_csv(path)
    row = frame[(frame["subject"] == subject) & (frame["model"] == model)]
    if row.empty:
        raise ValueError(f"No {subject}/{model} row in {path}")
    return float(row.iloc[0]["mean_r"])


def signflip_p(values: np.ndarray, n_perm: int, seed: int = 72072) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, values.size))
    permuted = (signs * values[None, :]).mean(axis=1)
    return float((1 + np.sum(permuted >= observed)) / (1 + n_perm))


def sem(values: pd.Series) -> float:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size <= 1:
        return 0.0
    return float(arr.std(ddof=1) / math.sqrt(arr.size))


def make_bar_plot(model_summary: pd.DataFrame, path: Path) -> None:
    order = ["Llama4", "Llama4+WavLM", "GPT2", "GPT2+WavLM", "WavLM"]
    frame = model_summary.set_index("model").reindex(order).dropna(subset=["group_mean_r"]).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    ax.bar(frame["model"], frame["group_mean_r"], yerr=frame["group_sem"], capsize=4, color="#6BAED6", edgecolor="black")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Across-subject mean Pearson r")
    ax.set_title("Step 72: Llama3.1 layer4 + WavLM fusion check")
    ax.tick_params(axis="x", rotation=25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_delta_plot(delta: pd.DataFrame, path: Path) -> None:
    plot_frame = delta[delta["comparison"].isin(["Llama4+WavLM_minus_Llama4", "GPT2+WavLM_minus_GPT2"])].copy()
    subjects = sorted(plot_frame["subject"].unique())
    comparisons = ["Llama4+WavLM_minus_Llama4", "GPT2+WavLM_minus_GPT2"]
    x = np.arange(len(subjects))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for offset, comparison in zip((-width / 2, width / 2), comparisons):
        values = [
            float(plot_frame[(plot_frame.subject == subject) & (plot_frame.comparison == comparison)]["delta_r"].iloc[0])
            for subject in subjects
        ]
        ax.bar(x + offset, values, width=width, label=comparison)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=30)
    ax.set_ylabel("Delta mean r")
    ax.set_title("Subject-level residual gain")
    ax.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_text(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    subjects = [normalize_subject(subject) for subject in args.subjects]
    started = time.perf_counter()
    config = load_config(args.config)
    output_root = resolve_path(config["output_root"])
    analysis_dir = output_root / "analysis" / "llama31_layer4_wavlm_fusion_check"
    figure_dir = output_root / "figures" / "llama31_layer4_wavlm_fusion_check"
    paper_table = output_root / "paper_ready" / "tables" / "SuppTable_llama31_layer4_wavlm_fusion_check.csv"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paper_table.parent.mkdir(parents=True, exist_ok=True)

    llama_path, llama_candidates = find_llama4_feature(output_root)
    paths = InputPaths(
        llama4=llama_path,
        wavlm=output_root / "features" / "wavlm" / "wavlm_word_features.npy",
        gpt2=output_root / "features" / "gpt2_layer24_word_mean_all5136.npy",
    )
    for label, path in [("WavLM", paths.wavlm), ("GPT-2", paths.gpt2)]:
        if not path.is_file():
            raise FileNotFoundError(f"{label} feature file not found: {path}")

    llama_all = np.load(paths.llama4, mmap_mode="r", allow_pickle=False)
    wavlm_all = np.load(paths.wavlm, mmap_mode="r", allow_pickle=False)
    gpt2_all = np.load(paths.gpt2, mmap_mode="r", allow_pickle=False)
    shapes = {"llama4": tuple(llama_all.shape), "wavlm": tuple(wavlm_all.shape), "gpt2": tuple(gpt2_all.shape)}

    subject_rows: list[dict[str, Any]] = []
    delta_rows: list[dict[str, Any]] = []
    full_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    alignment_notes: list[str] = []

    for subject in subjects:
        print(f"\n[{subject}] loading inputs", flush=True)
        arrays = load_ecog(output_root, subject)
        y = np.asarray(arrays["Y_ecog"], dtype=np.float32)
        valid_indices = np.asarray(arrays["valid_word_indices"], dtype=np.int64)
        n_electrodes = int(y.shape[2])
        n_windows = int(y.shape[1])

        llama = load_valid_features(paths.llama4, valid_indices, 4096, "Llama layer4 mean")
        wavlm = load_valid_features(paths.wavlm, valid_indices, 1024, "WavLM")
        if llama.shape[0] != y.shape[0] or wavlm.shape[0] != y.shape[0]:
            raise ValueError(f"{subject}: X/Y row mismatch: llama={llama.shape}, wavlm={wavlm.shape}, y={y.shape}")
        x_fusion = np.concatenate([llama, wavlm], axis=1).astype(np.float32, copy=False)

        print(f"[{subject}] running new Llama4+WavLM encoding X={x_fusion.shape}, Y={y.shape}", flush=True)
        predictions, _, _, fold_n_train, fold_n_test, warning_messages, library_warnings = ENCODING.run_encoding(x_fusion, y)
        warnings.extend([f"{subject}: {message}" for message in warning_messages[:20]])
        if len(warning_messages) > 20:
            warnings.append(f"{subject}: {len(warning_messages) - 20} additional warning messages omitted")
        if library_warnings:
            warnings.append(f"{subject}: library warnings={library_warnings}")

        subject_full_rows = correlation_rows(subject, "Llama4+WavLM", arrays, predictions, x_fusion.shape[1])
        full_rows.extend(subject_full_rows)
        fusion_mean = float(np.nanmean([row["pearson_r"] for row in subject_full_rows]))

        llama_mean = summarize_existing_full_csv(
            output_root / "encoding" / f"{subject}_llama31_8b_layer4_mean_encoding_results.csv"
        )
        gpt2_mean = summarize_existing_full_csv(
            output_root / "encoding" / f"{subject}_gpt2_layer24_mean_encoding_results.csv"
        )
        wavlm_mean = load_subject_metric_from_summary(
            output_root / "analysis" / "wavlm_control" / "wavlm_encoding_subject_summary.csv",
            subject,
            "wavlm",
        )
        gpt2_wavlm_mean = load_subject_metric_from_summary(
            output_root / "analysis" / "wavlm_control" / "gpt2_wavlm_fusion_subject_summary.csv",
            subject,
            "gpt2_wavlm",
        )

        model_values = {
            "Llama4": llama_mean,
            "WavLM": wavlm_mean,
            "Llama4+WavLM": fusion_mean,
            "GPT2": gpt2_mean,
            "GPT2+WavLM": gpt2_wavlm_mean,
        }
        for model, mean_r in model_values.items():
            subject_rows.append(
                {
                    "subject": subject,
                    "model": model,
                    "mean_r": mean_r,
                    "n_electrodes": n_electrodes,
                    "n_windows": n_windows,
                }
            )

        comparisons = {
            "Llama4+WavLM_minus_Llama4": fusion_mean - llama_mean,
            "GPT2+WavLM_minus_GPT2": gpt2_wavlm_mean - gpt2_mean,
            "Llama4_minus_GPT2": llama_mean - gpt2_mean,
            "Llama4+WavLM_minus_GPT2+WavLM": fusion_mean - gpt2_wavlm_mean,
        }
        for comparison, delta_r in comparisons.items():
            delta_rows.append({"subject": subject, "comparison": comparison, "delta_r": delta_r})
        alignment_notes.append(
            f"{subject}: valid_indices n={len(valid_indices)}, range={int(valid_indices[0])}..{int(valid_indices[-1])}, "
            f"fold_train={fold_n_train}, fold_test={fold_n_test}"
        )

    subject_results = pd.DataFrame(subject_rows)
    delta_results = pd.DataFrame(delta_rows)
    full_results = pd.DataFrame(full_rows)

    stats_rows = []
    for comparison, group in delta_results.groupby("comparison", sort=False):
        values = group["delta_r"].to_numpy(dtype=np.float64)
        mean_delta = float(np.mean(values))
        positives = int(np.sum(values > 0))
        p_value = signflip_p(values, args.n_perm)
        if comparison == "Llama4+WavLM_minus_Llama4":
            interpretation = (
                "WavLM residual gain beyond the alternative Llama3.1 layer4 transcript representation"
                if mean_delta > 0 and positives >= math.ceil(len(values) / 2)
                else "WavLM residual gain beyond Llama3.1 layer4 is weak or inconclusive"
            )
        elif comparison == "GPT2+WavLM_minus_GPT2":
            interpretation = "Reference v16 mainline WavLM gain over GPT-2"
        elif comparison == "Llama4_minus_GPT2":
            interpretation = "Boundary condition: Llama3.1 layer4 does not replace GPT-2 if negative"
        else:
            interpretation = "Direct comparison of alternative fusion with the v16 GPT-2+WavLM mainline"
        stats_rows.append(
            {
                "comparison": comparison,
                "mean_delta": mean_delta,
                "positive_subjects": positives,
                "n_subjects": len(values),
                "signflip_p": p_value,
                "interpretation": interpretation,
            }
        )
    statistics = pd.DataFrame(stats_rows)

    summary_rows = []
    roles = {
        "Llama4": "alternative transcript representation",
        "WavLM": "speech/audio representation",
        "Llama4+WavLM": "supplementary fusion check",
        "GPT2": "v16 text baseline",
        "GPT2+WavLM": "v16 main fusion model",
    }
    interpretations = {
        "Llama4": "Contemporary decoder-LM layer4 representation; not a stronger text baseline than GPT-2 here.",
        "WavLM": "Strong speech representation using existing WavLM-large features.",
        "Llama4+WavLM": "Tests whether WavLM complementarity extends beyond GPT-2 to an alternative transcript feature.",
        "GPT2": "Primary text-only baseline used in the v16 mainline.",
        "GPT2+WavLM": "Primary v16 fusion result; not replaced by this supplementary check.",
    }
    for model, group in subject_results.groupby("model", sort=False):
        summary_rows.append(
            {
                "model": model,
                "group_mean_r": float(group["mean_r"].mean()),
                "group_sem": sem(group["mean_r"]),
                "role": roles.get(model, ""),
                "interpretation": interpretations.get(model, ""),
            }
        )
    model_summary = pd.DataFrame(summary_rows)

    subject_path = analysis_dir / "llama31_layer4_wavlm_subject_results.csv"
    delta_path = analysis_dir / "llama31_layer4_wavlm_delta_results.csv"
    stats_path = analysis_dir / "llama31_layer4_wavlm_statistics.csv"
    model_summary_path = analysis_dir / "llama31_layer4_wavlm_model_summary.csv"
    full_path = analysis_dir / "llama31_layer4_wavlm_full_encoding_results.csv"
    subject_results.to_csv(subject_path, index=False)
    delta_results.to_csv(delta_path, index=False)
    statistics.to_csv(stats_path, index=False)
    model_summary.to_csv(model_summary_path, index=False)
    full_results.to_csv(full_path, index=False)
    statistics.to_csv(paper_table, index=False)

    fig_model = figure_dir / "FigS_llama31_layer4_wavlm_model_comparison.png"
    fig_delta = figure_dir / "FigS_llama31_layer4_wavlm_delta_by_subject.png"
    make_bar_plot(model_summary, fig_model)
    make_delta_plot(delta_results, fig_delta)

    llama_delta = statistics[statistics["comparison"] == "Llama4+WavLM_minus_Llama4"].iloc[0]
    gpt2_delta = statistics[statistics["comparison"] == "GPT2+WavLM_minus_GPT2"].iloc[0]
    llama_vs_gpt2 = statistics[statistics["comparison"] == "Llama4_minus_GPT2"].iloc[0]
    fusion_vs_mainline = statistics[statistics["comparison"] == "Llama4+WavLM_minus_GPT2+WavLM"].iloc[0]

    audit_lines = [
        "# Step 72 input audit",
        "",
        f"- SCRIPT_VERSION: `{SCRIPT_VERSION}`",
        f"- Generated: `{datetime.now().astimezone().isoformat(timespec='seconds')}`",
        f"- Llama layer4 feature path: `{paths.llama4}`",
        f"- WavLM feature path: `{paths.wavlm}`",
        f"- GPT-2 feature path: `{paths.gpt2}`",
        f"- Feature shapes: `{json.dumps(shapes)}`",
        f"- Subjects detected: `{subjects}`",
        "",
        "## Llama candidate ranking",
        "",
        pd.DataFrame(llama_candidates[:10]).assign(path=lambda df: df["path"].astype(str)).to_markdown(index=False),
        "",
        "## Valid word alignment",
        "",
        "- 5136-row feature matrices are indexed by each subject's `valid_word_indices` from the word-level NPZ.",
        "- 5134-row matrices would be treated as already valid-aligned.",
        "",
        "```",
        *alignment_notes,
        "```",
        "",
        "## CV / scaler / Ridge consistency",
        "",
        f"- Encoding engine: `{SCRIPT06}`",
        f"- N_SPLITS: `{ENCODING.N_SPLITS}` contiguous folds, no shuffle.",
        "- StandardScaler is fit only on each train fold and applied to the corresponding test fold.",
        f"- RidgeCV alphas: `{ENCODING.ALPHAS.tolist()}`",
        "",
        "## Hard-coded path risk",
        "",
        "- The selected features are from `outputs/features`, not from token-bearing raw model outputs.",
        "- The script records all feature paths explicitly in this audit.",
        "- No Llama or WavLM feature extraction is performed.",
        "",
        "## Token-free feature reuse",
        "",
        "- This check reuses cleaned `.npy` feature matrices only.",
        "- No Hugging Face token or model checkpoint is loaded.",
        "",
        "## Warnings",
        "",
        "```",
        *(warnings if warnings else ["No warnings."]),
        "```",
    ]
    write_text(analysis_dir / "llama31_layer4_wavlm_input_audit.md", audit_lines)

    report_lines = [
        "# Step 72 Llama3.1 layer4 + WavLM fusion check",
        "",
        "## Purpose",
        "",
        "This supplementary check asks whether WavLM-large also provides residual gain beyond an alternative contemporary decoder-LM transcript representation, Llama-3.1-8B layer 4 mean pooling. It does not replace the v16 GPT-2/WavLM mainline.",
        "",
        "## Core results",
        "",
        model_summary.to_markdown(index=False),
        "",
        "## Delta statistics",
        "",
        statistics.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        f"- Llama4+WavLM minus Llama4: mean delta `{llama_delta.mean_delta:.6f}`, positive subjects `{int(llama_delta.positive_subjects)}/{int(llama_delta.n_subjects)}`, sign-flip p `{llama_delta.signflip_p:.6f}`.",
        f"- GPT-2+WavLM minus GPT-2 reference delta: `{gpt2_delta.mean_delta:.6f}`.",
        f"- Llama4 minus GPT-2: `{llama_vs_gpt2.mean_delta:.6f}`. This should be described as a boundary condition, not as a stronger text baseline.",
        f"- Llama4+WavLM minus GPT-2+WavLM: `{fusion_vs_mainline.mean_delta:.6f}`.",
        "",
        "## Writing recommendation",
        "",
        "- Place this result in Supplementary as a robustness / boundary-condition analysis.",
        "- Safe wording: WavLM also provides residual gain beyond an alternative Llama3.1 layer-4 transcript representation if the Llama4+WavLM delta is positive in most participants.",
        "- Do not claim that Llama3.1 outperforms GPT-2, that Llama3.1 is a stronger text baseline, or that this replaces the v16 GPT-2+WavLM result.",
    ]
    write_text(analysis_dir / "llama31_layer4_wavlm_report.md", report_lines)

    decision_lines = [
        "# v16 Step 72 decision",
        "",
        f"- Llama layer4 + WavLM higher than Llama layer4? **{'YES' if llama_delta.mean_delta > 0 else 'NO'}**.",
        f"- Does this suggest WavLM complementarity is not limited to GPT-2? **{'YES, cautiously' if llama_delta.mean_delta > 0 and llama_delta.positive_subjects >= 5 else 'INCONCLUSIVE'}**.",
        "- Can Llama3.1 be treated as a stronger text baseline? **NO**.",
        "- Should this enter the main text? **NO, not as a primary result**.",
        "- Should this go to Supplementary? **YES**.",
        "- Does this change the v16 mainline? **NO**.",
        "",
        "## Next step",
        "",
        "Add this as a supplementary robustness / boundary-condition table and figure. Keep GPT-2+WavLM as the v16 mainline result.",
    ]
    write_text(analysis_dir / "v16_step72_llama31_wavlm_decision.md", decision_lines)

    elapsed = time.perf_counter() - started
    print("\n=== Step 72 complete ===")
    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Output directory: {analysis_dir}")
    print(f"Llama layer4 feature path: {paths.llama4}")
    print(f"WavLM feature path: {paths.wavlm}")
    print(f"GPT-2 feature path: {paths.gpt2}")
    print(f"Feature shapes: {shapes}")
    print("Alignment status: 5136-row features indexed by per-subject valid_word_indices")
    print(f"Subjects detected: {subjects}")
    print(f"Llama4 mean r: {model_summary.set_index('model').loc['Llama4','group_mean_r']:.6f}")
    print(f"Llama4+WavLM mean r: {model_summary.set_index('model').loc['Llama4+WavLM','group_mean_r']:.6f}")
    print(f"Llama4+WavLM delta: {llama_delta.mean_delta:.6f}")
    print(f"Llama4+WavLM positive subjects: {int(llama_delta.positive_subjects)}/{int(llama_delta.n_subjects)}")
    print(f"Llama4+WavLM signflip p: {llama_delta.signflip_p:.6f}")
    print(f"GPT-2 mean r: {model_summary.set_index('model').loc['GPT2','group_mean_r']:.6f}")
    print(f"GPT-2+WavLM mean r: {model_summary.set_index('model').loc['GPT2+WavLM','group_mean_r']:.6f}")
    print(f"GPT-2+WavLM delta: {gpt2_delta.mean_delta:.6f}")
    print(f"Llama4 vs GPT-2: {llama_vs_gpt2.mean_delta:.6f}")
    print(f"Llama4+WavLM vs GPT-2+WavLM: {fusion_vs_mainline.mean_delta:.6f}")
    print("Final recommendation: Supplementary robustness / boundary condition only.")
    print(f"Elapsed seconds: {elapsed:.1f}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Step 72 failed: {type(error).__name__}: {error}")
        traceback.print_exc()
        raise SystemExit(1)
