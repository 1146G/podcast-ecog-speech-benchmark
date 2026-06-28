#!/usr/bin/env python3
"""Analyze CLAP1.0 complementarity across ECoG response windows."""

from __future__ import annotations

import argparse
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
SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 10))
SEED = 42

MODELS = {
    "acoustic": "{subject}_acoustic_encoding_results.csv",
    "gpt2_layer24": "{subject}_gpt2_layer24_mean_encoding_results.csv",
    "clap1": "{subject}_clap_audio_context1.0_encoding_results.csv",
    "gpt2_clap1": "{subject}_gpt2_mean_plus_clap_audio_context1.0_encoding_results.csv",
    "gpt2_acoustic": "{subject}_gpt2_mean_plus_acoustic_encoding_results.csv",
    "gpt2_acoustic_clap1": "{subject}_gpt2_mean_plus_acoustic_plus_clap_audio_context1.0_encoding_results.csv",
    "gpt2_random512": "{subject}_gpt2_plus_random512_encoding_results.csv",
    "gpt2_shuffled_clap1": "{subject}_gpt2_plus_shuffled_clap1.0_encoding_results.csv",
}

COMPARISONS = {
    "GPT-2+CLAP1.0 minus GPT-2": ("gpt2_clap1", "gpt2_layer24"),
    "GPT-2+Acoustic+CLAP1.0 minus GPT-2+Acoustic": ("gpt2_acoustic_clap1", "gpt2_acoustic"),
    "CLAP1.0 minus Acoustic": ("clap1", "acoustic"),
    "GPT-2+CLAP1.0 minus GPT-2+ShuffledCLAP1.0": ("gpt2_clap1", "gpt2_shuffled_clap1"),
    "GPT-2+CLAP1.0 minus GPT-2+Random512": ("gpt2_clap1", "gpt2_random512"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def signflip(delta: np.ndarray, n_perm: int) -> float:
    rng = np.random.default_rng(SEED)
    observed = abs(float(delta.mean()))
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(delta)))
    values = np.abs((signs * delta[None, :]).mean(axis=1))
    return float((1 + (values >= observed).sum()) / (1 + n_perm))


def tests(delta: np.ndarray, n_perm: int) -> dict[str, float]:
    result = {"paired_t": np.nan, "paired_p": np.nan, "wilcoxon_p": np.nan, "signflip_permutation_p": signflip(delta, n_perm)}
    if stats is not None:
        t = stats.ttest_1samp(delta, 0.0)
        result.update(paired_t=float(t.statistic), paired_p=float(t.pvalue))
        try:
            result["wilcoxon_p"] = float(stats.wilcoxon(delta).pvalue)
        except ValueError:
            pass
    return result


def main() -> int:
    args = parse_args()
    output_root = resolve(load_config(resolve(args.config))["output_root"])
    analysis = output_root / "analysis" / "temporal_window_clap"
    figures = output_root / "figures" / "temporal_window_clap"
    paper = output_root / "paper_ready" / "tables"
    for path in (analysis, figures, paper):
        path.mkdir(parents=True, exist_ok=True)
    warnings_list = []
    model_rows = []
    raw: dict[tuple[str, str], pd.DataFrame] = {}
    for subject in SUBJECTS:
        for model, pattern in MODELS.items():
            path = output_root / "encoding" / pattern.format(subject=subject)
            if not path.is_file():
                warnings_list.append(f"missing: {path}")
                continue
            frame = pd.read_csv(path)
            raw[(subject, model)] = frame
            for window_id, group in frame.groupby("window_index", sort=True):
                values = group.pearson_r.to_numpy(dtype=float)
                n_top = max(1, int(np.ceil(len(values) * 0.10)))
                model_rows.append({
                    "subject": subject, "window_id": int(window_id), "window_label": str(group.iloc[0].window_name),
                    "model": model, "mean_r": float(np.nanmean(values)), "median_r": float(np.nanmedian(values)),
                    "top10_mean_r": float(np.nanmean(np.sort(values[np.isfinite(values)])[-n_top:])), "max_r": float(np.nanmax(values)),
                })
    model_frame = pd.DataFrame(model_rows)
    model_frame.to_csv(analysis / "temporal_window_model_results.csv", index=False)

    delta_rows = []
    for subject in SUBJECTS:
        for comparison, (model_a, model_b) in COMPARISONS.items():
            if (subject, model_a) not in raw or (subject, model_b) not in raw:
                continue
            a = raw[(subject, model_a)]
            b = raw[(subject, model_b)]
            merged = a.merge(b, on=["window_index", "channel_index"], suffixes=("_a", "_b"))
            for window_id, group in merged.groupby("window_index", sort=True):
                d = group.pearson_r_a.to_numpy() - group.pearson_r_b.to_numpy()
                n_top = max(1, int(np.ceil(len(group) * 0.10)))
                a_top = np.sort(group.pearson_r_a.to_numpy())[-n_top:].mean()
                b_top = np.sort(group.pearson_r_b.to_numpy())[-n_top:].mean()
                delta_rows.append({
                    "subject": subject, "window_id": int(window_id), "window_label": str(group.iloc[0].window_name_a),
                    "comparison": comparison, "model_a": model_a, "model_b": model_b,
                    "delta_mean_r": float(np.mean(d)), "delta_top10_mean_r": float(a_top - b_top),
                    "positive_electrodes": int((d > 0).sum()), "negative_electrodes": int((d < 0).sum()),
                })
    delta_frame = pd.DataFrame(delta_rows)
    delta_frame.to_csv(analysis / "temporal_window_delta_results.csv", index=False)

    stats_rows = []
    for (comparison, window_id), group in delta_frame.groupby(["comparison", "window_id"]):
        delta = group.delta_mean_r.to_numpy(dtype=float)
        test = tests(delta, args.n_perm)
        stats_rows.append({
            "comparison": comparison, "window_id": int(window_id), "window_label": group.iloc[0].window_label,
            "mean_delta_r": float(delta.mean()), "sem_delta_r": float(delta.std(ddof=1) / math.sqrt(len(delta))),
            "positive_subjects": int((delta > 0).sum()), "n_subjects": len(delta), **test,
        })
    stats_frame = pd.DataFrame(stats_rows)
    stats_frame.to_csv(analysis / "temporal_window_statistics.csv", index=False)
    stats_frame.to_csv(paper / "SuppTable_temporal_window_clap.csv", index=False)

    clap_single = model_frame[model_frame.model.eq("clap1")].groupby(["window_id", "window_label"], as_index=False).mean(numeric_only=True)
    best_clap = clap_single.loc[clap_single.mean_r.idxmax()]
    primary = stats_frame[stats_frame.comparison.eq("GPT-2+CLAP1.0 minus GPT-2")]
    best_delta = primary.loc[primary.mean_delta_r.idxmax()]
    controlled = stats_frame[stats_frame.comparison.eq("GPT-2+Acoustic+CLAP1.0 minus GPT-2+Acoustic")]
    stable = controlled[controlled.signflip_permutation_p < 0.05]
    report = analysis / "temporal_window_clap_report.md"
    report.write_text("\n".join([
        "# Temporal-window CLAP complementarity", "",
        f"- Strongest CLAP1.0 single-model window: `{best_clap.window_label}` (mean r `{best_clap.mean_r:.6f}`).",
        f"- Largest GPT-2+CLAP1.0 delta: `{best_delta.window_label}` (delta `{best_delta.mean_delta_r:.6f}`).",
        f"- Acoustic-controlled windows with sign-flip p < .05: `{stable.window_label.tolist()}`.",
        "- Early-window dominance supports local auditory-temporal complementarity; late-window dominance supports higher-level audio-text complementarity. Similar effects across windows should be described as temporally distributed modest complementarity.",
        "- The overall temporal pattern can be summarized in the main text; detailed per-window tests belong in Supplementary Results.",
        "", "## Statistics", "", stats_frame.to_markdown(index=False), "",
        "## Warnings", "", *(warnings_list or ["No missing inputs."]), "",
    ]), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for comparison, label, marker in [
        ("GPT-2+CLAP1.0 minus GPT-2", "GPT-2+CLAP1.0 - GPT-2", "o"),
        ("GPT-2+Acoustic+CLAP1.0 minus GPT-2+Acoustic", "Acoustic-controlled CLAP delta", "s"),
    ]:
        frame = stats_frame[stats_frame.comparison.eq(comparison)].sort_values("window_id")
        ax.errorbar(frame.window_label, frame.mean_delta_r, yerr=frame.sem_delta_r, marker=marker, capsize=3, label=label)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Response window")
    ax.set_ylabel("Mean delta r")
    ax.legend()
    fig.savefig(figures / "FigS_temporal_window_clap_delta.png", dpi=180)
    plt.close(fig)
    print(stats_frame.to_string(index=False))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise SystemExit(1)
