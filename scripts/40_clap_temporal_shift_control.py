#!/usr/bin/env python3
"""Temporal-shift control for CLAP1.0 word alignment."""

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
SCRIPT06 = PROJECT_ROOT / "scripts" / "06_run_acoustic_encoding.py"
SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 10))
SHIFTS = (-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20)
SEED = 42


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENCODING = load_module("shift_encoding_shared", SCRIPT06)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shifts", nargs="+", type=int, default=list(SHIFTS))
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def corr_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = np.full(y.shape[1:], np.nan)
    for w in range(y.shape[1]):
        for c in range(y.shape[2]):
            out[w, c], _ = ENCODING.safe_pearson(y[:, w, c], pred[:, w, c])
    return out


def summarize(subject: str, shift: int, model: str, corr: np.ndarray, n_words: int) -> dict[str, Any]:
    values = corr[np.isfinite(corr)]
    channel_max = np.nanmax(corr, axis=0)
    n_top = max(1, int(np.ceil(len(channel_max) * .1)))
    return {
        "subject": subject, "shift_words": shift, "model": model,
        "mean_r": float(values.mean()), "median_r": float(np.median(values)),
        "top10_mean_r": float(np.sort(channel_max)[-n_top:].mean()), "max_r": float(values.max()),
        "n_valid_words": n_words,
    }


def run_joint(x: np.ndarray, y_joint: np.ndarray, subject_data: dict[str, np.ndarray], shift: int, model: str) -> list[dict[str, Any]]:
    print(f"[shift {shift:+d} {model}] X={x.shape} Y={y_joint.shape}", flush=True)
    pred, _, _, _, _, warnings_list, library_warnings = ENCODING.run_encoding(x, y_joint)
    print(f"[shift {shift:+d} {model}] warnings={len(warnings_list)} library={library_warnings}", flush=True)
    rows, cursor = [], 0
    for subject, y in subject_data.items():
        n_channels = y.shape[2]
        corr = corr_matrix(y, pred[:, :, cursor:cursor + n_channels])
        rows.append(summarize(subject, shift, model, corr, len(x)))
        cursor += n_channels
    return rows


def signflip(delta: np.ndarray, n_perm: int) -> float:
    rng = np.random.default_rng(SEED + 100)
    observed = abs(delta.mean())
    signs = rng.choice((-1., 1.), size=(n_perm, len(delta)))
    perm = np.abs((signs * delta[None, :]).mean(axis=1))
    return float((1 + (perm >= observed).sum()) / (1 + n_perm))


def main() -> int:
    args = parse_args()
    shifts = sorted(set(args.shifts))
    max_shift = max(abs(v) for v in shifts)
    output_root = resolve(load_config(resolve(args.config))["output_root"])
    analysis = output_root / "analysis" / "clap_temporal_shift_control"
    figures = output_root / "figures" / "clap_temporal_shift_control"
    paper = output_root / "paper_ready" / "tables"
    for path in (analysis, figures, paper):
        path.mkdir(parents=True, exist_ok=True)
    result_path = analysis / "shift_subject_results.csv"
    existing = pd.read_csv(result_path) if args.skip_existing and result_path.is_file() else pd.DataFrame()

    y_data: dict[str, np.ndarray] = {}
    valid_indices = None
    for subject in SUBJECTS:
        with np.load(output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz", allow_pickle=False) as data:
            y = np.asarray(data["Y_ecog"], dtype=np.float64)
            valid = data["valid_word_indices"].astype(np.int64)
        if valid_indices is None:
            valid_indices = valid
        elif not np.array_equal(valid_indices, valid):
            raise ValueError(f"valid indices mismatch: {subject}")
        y_data[subject] = y[max_shift:-max_shift]
    if valid_indices is None:
        raise RuntimeError("No data")
    y_joint = np.concatenate(list(y_data.values()), axis=2)
    gpt2_all = np.load(output_root / "features" / "gpt2_layer24_word_mean_all5136.npy", mmap_mode="r", allow_pickle=False)
    gpt2 = np.asarray(gpt2_all[valid_indices], dtype=np.float64)[max_shift:-max_shift]
    clap = np.asarray(np.load(output_root / "features" / "clap_audio_context1.0_sub-01_valid.npy", mmap_mode="r", allow_pickle=False), dtype=np.float64)
    center_indices = np.arange(max_shift, len(clap) - max_shift)
    rows = existing.to_dict("records") if not existing.empty else []

    if existing.empty or not ((existing.model == "gpt2_baseline") & (existing.shift_words == 0)).any():
        rows.extend(run_joint(gpt2, y_joint, y_data, 0, "gpt2_baseline"))
        pd.DataFrame(rows).to_csv(result_path, index=False)
    for shift in shifts:
        shifted = clap[center_indices + shift]
        for model, x in [("clap_shift", shifted), ("gpt2_clap_shift", np.concatenate([gpt2, shifted], axis=1))]:
            if not existing.empty and ((existing.model == model) & (existing.shift_words == shift)).sum() == len(SUBJECTS):
                print(f"[shift {shift:+d} {model}] reused", flush=True)
                continue
            rows.extend(run_joint(x, y_joint, y_data, shift, model))
            pd.DataFrame(rows).to_csv(result_path, index=False)

    results = pd.DataFrame(rows).drop_duplicates(["subject", "shift_words", "model"], keep="last")
    results.to_csv(result_path, index=False)
    baseline = results[results.model.eq("gpt2_baseline")].set_index("subject").mean_r
    fusion = results[results.model.eq("gpt2_clap_shift")]
    delta_rows = []
    for _, row in fusion.iterrows():
        delta_rows.append({"subject": row.subject, "shift_words": row.shift_words, "gpt2_mean_r": baseline[row.subject], "gpt2_clap_shift_mean_r": row.mean_r, "delta_mean_r": row.mean_r - baseline[row.subject]})
    delta = pd.DataFrame(delta_rows)
    delta.to_csv(analysis / "shift_delta_results.csv", index=False)
    stats_rows = []
    for shift, group in delta.groupby("shift_words"):
        values = group.delta_mean_r.to_numpy(dtype=float)
        t = stats.ttest_1samp(values, 0) if stats is not None else None
        try:
            wp = float(stats.wilcoxon(values).pvalue) if stats is not None else np.nan
        except ValueError:
            wp = np.nan
        single = results[(results.model == "clap_shift") & (results.shift_words == shift)]
        stats_rows.append({
            "shift_words": int(shift), "group_mean_r": float(single.mean_r.mean()),
            "group_delta_mean_r": float(values.mean()), "positive_subjects": int((values > 0).sum()),
            "paired_t": float(t.statistic) if t is not None else np.nan, "paired_p": float(t.pvalue) if t is not None else np.nan,
            "wilcoxon_p": wp, "signflip_permutation_p": signflip(values, args.n_perm), "n_subjects": len(values), "n_valid_words": len(gpt2),
        })
    summary = pd.DataFrame(stats_rows).sort_values("shift_words")
    summary.to_csv(analysis / "shift_statistics.csv", index=False)
    summary.to_csv(paper / "SuppTable_clap_temporal_shift_control.csv", index=False)
    aligned = summary[summary.shift_words.eq(0)].iloc[0]
    strongest = summary.loc[summary.group_delta_mean_r.idxmax()]
    near = summary[summary.shift_words.abs().isin([1, 2])].group_delta_mean_r.mean()
    far = summary[summary.shift_words.abs().isin([10, 20])].group_delta_mean_r.mean()
    report = analysis / "clap_temporal_shift_control_report.md"
    report.write_text("\n".join([
        "# CLAP temporal-shift control", "",
        f"- Strongest shift: `{int(strongest.shift_words):+d}` words (delta `{strongest.group_delta_mean_r:.6f}`).",
        f"- Aligned shift 0 delta: `{aligned.group_delta_mean_r:.6f}`, positive `{int(aligned.positive_subjects)}/9`, sign-flip p `{aligned.signflip_permutation_p:.4g}`.",
        f"- Mean near-shift (±1/±2) delta: `{near:.6f}`.",
        f"- Mean far-shift (±10/±20) delta: `{far:.6f}`.",
        "- A peak at zero supports precise word-audio alignment. A broad near-zero peak is compatible with overlapping CLAP context, word-timing imprecision, and continuous speech. If zero is not strongest, that result should be reported directly rather than hidden.",
        "", "## Statistics", "", summary.to_markdown(index=False), "",
    ]), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(summary.shift_words, summary.group_delta_mean_r, marker="o")
    ax.axvline(0, color="red", linestyle="--", label="Aligned shift 0")
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_xlabel("CLAP temporal shift (words)")
    ax.set_ylabel("Group delta over GPT-2")
    ax.legend()
    fig.savefig(figures / "FigS_clap_temporal_shift_control.png", dpi=180)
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
