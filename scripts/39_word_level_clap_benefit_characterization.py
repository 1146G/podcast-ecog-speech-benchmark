#!/usr/bin/env python3
"""Characterize words that benefit from CLAP1.0 using existing OOF predictions."""

from __future__ import annotations

import argparse
import math
import traceback
import wave
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

try:
    from scipy import stats
    from scipy.io import wavfile
except ImportError:
    stats = None
    wavfile = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 10))
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_audio(path: Path) -> tuple[int, np.ndarray]:
    if wavfile is not None:
        sr, audio = wavfile.read(path)
    else:
        with wave.open(str(path), "rb") as handle:
            sr = handle.getframerate()
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            raw = handle.readframes(handle.getnframes())
        dtype = np.int16 if width == 2 else np.int32
        audio = np.frombuffer(raw, dtype=dtype)
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
    audio = np.asarray(audio)
    integer_scale = None
    if np.issubdtype(audio.dtype, np.integer):
        integer_scale = max(abs(np.iinfo(audio.dtype).min), np.iinfo(audio.dtype).max)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if integer_scale is not None:
        audio = audio.astype(np.float32) / integer_scale
    else:
        audio = audio.astype(np.float32)
    return int(sr), audio


def audio_features(audio: np.ndarray, sr: int, starts: np.ndarray, ends: np.ndarray) -> pd.DataFrame:
    rows = []
    for start, end in zip(starts, ends):
        i0 = max(0, int(round(float(start) * sr)))
        i1 = min(len(audio), max(i0 + 1, int(round(float(end) * sr))))
        clip = audio[i0:i1].astype(np.float64)
        rms = float(np.sqrt(np.mean(clip**2)))
        peak = float(np.max(np.abs(clip)))
        zcr = float(np.mean(np.signbit(clip[1:]) != np.signbit(clip[:-1]))) if len(clip) > 1 else 0.0
        windowed = clip * np.hanning(len(clip)) if len(clip) > 1 else clip
        spectrum = np.abs(np.fft.rfft(windowed))
        freqs = np.fft.rfftfreq(len(windowed), 1 / sr)
        total = float(spectrum.sum())
        if total > 0:
            centroid = float((freqs * spectrum).sum() / total)
            bandwidth = float(np.sqrt((((freqs - centroid) ** 2) * spectrum).sum() / total))
            cumulative = np.cumsum(spectrum)
            rolloff = float(freqs[min(len(freqs) - 1, int(np.searchsorted(cumulative, 0.85 * cumulative[-1])))])
        else:
            centroid = bandwidth = rolloff = 0.0
        rows.append((rms, peak, zcr, centroid, bandwidth, rolloff))
    return pd.DataFrame(rows, columns=["rms_energy", "peak_amplitude", "zero_crossing_rate", "spectral_centroid", "spectral_bandwidth", "spectral_rolloff"])


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan


def main() -> int:
    args = parse_args()
    config = load_config(resolve(args.config))
    dataset_root = resolve(config["dataset_root"])
    output_root = resolve(config["output_root"])
    analysis = output_root / "analysis" / "word_level_clap_benefit"
    figures = output_root / "figures" / "word_level_clap_benefit"
    paper = output_root / "paper_ready" / "tables"
    for path in (analysis, figures, paper):
        path.mkdir(parents=True, exist_ok=True)
    warnings_list = []
    conditions = pd.read_csv(output_root / "analysis" / "word_condition_table.csv")
    n_words = len(conditions)

    raw_benefits, z_benefits, relative_benefits, gpt2_errors = [], [], [], []
    for subject in SUBJECTS:
        path = output_root / "predictions" / f"{subject}_oof_predictions_clap_context1.0.npz"
        if not path.is_file():
            warnings_list.append(f"missing: {path}")
            continue
        with np.load(path, allow_pickle=False) as data:
            y = np.asarray(data["Y_true"], dtype=np.float32)
            g = np.asarray(data["Y_pred_gpt2"], dtype=np.float32)
            f = np.asarray(data["Y_pred_gpt2_clap_context"], dtype=np.float32)
        g_error = np.mean((y - g) ** 2, axis=(1, 2), dtype=np.float64)
        f_error = np.mean((y - f) ** 2, axis=(1, 2), dtype=np.float64)
        benefit = g_error - f_error
        std = benefit.std()
        z = (benefit - benefit.mean()) / std if std > 0 else np.zeros_like(benefit)
        raw_benefits.append(benefit)
        z_benefits.append(z)
        relative_benefits.append(benefit / (g_error + 1e-8))
        ge_std = g_error.std()
        gpt2_errors.append((g_error - g_error.mean()) / ge_std if ge_std > 0 else np.zeros_like(g_error))
    if not z_benefits:
        raise RuntimeError("No OOF predictions available")
    features = conditions.copy()
    features["clap_benefit_raw_mean"] = np.mean(raw_benefits, axis=0)
    features["clap_benefit_relative_mean"] = np.mean(relative_benefits, axis=0)
    features["clap_benefit_subject_z"] = np.mean(z_benefits, axis=0)
    features["gpt2_error_subject_z"] = np.mean(gpt2_errors, axis=0)
    onsets = features.onset.to_numpy(dtype=float)
    offsets = features.offset.to_numpy(dtype=float)
    features["position_in_story"] = np.arange(n_words) / max(1, n_words - 1)
    features["preceding_pause"] = np.maximum(0, onsets - np.r_[onsets[0], offsets[:-1]])
    features["following_pause"] = np.maximum(0, np.r_[onsets[1:], offsets[-1]] - offsets)
    left = np.searchsorted(onsets, onsets - 1.0, side="left")
    right = np.searchsorted(onsets, onsets + 1.0, side="right")
    features["local_speech_rate"] = (right - left) / 2.0

    metadata_path = output_root / "features" / "clap_audio_context1.0_metadata_all5136.csv"
    if metadata_path.is_file():
        metadata = pd.read_csv(metadata_path).set_index("word_index")
        original = features.original_word_index.to_numpy(dtype=int)
        starts = metadata.loc[original, "clip_start"].to_numpy(dtype=float)
        ends = metadata.loc[original, "clip_end"].to_numpy(dtype=float)
    else:
        warnings_list.append(f"missing CLAP metadata: {metadata_path}; using onset-1s to onset")
        starts = np.maximum(0, onsets - 1.0)
        ends = onsets
    sr, audio = load_audio(dataset_root / "stimuli" / "podcast.wav")
    features = pd.concat([features.reset_index(drop=True), audio_features(audio, sr, starts, ends)], axis=1)
    features.to_csv(analysis / "word_level_clap_benefit_features.csv", index=False)

    variables = ["gpt2_error_subject_z", "duration", "word_length_chars", "gpt2_n_tokens", "position_in_story", "local_speech_rate", "preceding_pause", "following_pause", "rms_energy", "peak_amplitude", "zero_crossing_rate", "spectral_centroid", "spectral_bandwidth", "spectral_rolloff"]
    corr_rows = []
    for variable in variables:
        valid = np.isfinite(features[variable]) & np.isfinite(features.clap_benefit_subject_z)
        if stats is not None:
            rho, p = stats.spearmanr(features.loc[valid, variable], features.loc[valid, "clap_benefit_subject_z"])
        else:
            rho, p = features.loc[valid, [variable, "clap_benefit_subject_z"]].corr(method="spearman").iloc[0, 1], np.nan
        corr_rows.append({"variable": variable, "spearman_rho": rho, "p_value": p, "n_words": int(valid.sum())})
    correlations = pd.DataFrame(corr_rows).sort_values("spearman_rho", key=abs, ascending=False)
    correlations.to_csv(analysis / "word_level_clap_benefit_correlations.csv", index=False)
    correlations.to_csv(paper / "SuppTable_word_level_clap_benefit_correlations.csv", index=False)

    q25, q75 = features.clap_benefit_subject_z.quantile([0.25, 0.75])
    low = features[features.clap_benefit_subject_z <= q25]
    high = features[features.clap_benefit_subject_z >= q75]
    quartile_rows = []
    for variable in variables[1:]:
        a = high[variable].dropna().to_numpy(dtype=float)
        b = low[variable].dropna().to_numpy(dtype=float)
        t, p = stats.ttest_ind(a, b, equal_var=False) if stats is not None else (np.nan, np.nan)
        quartile_rows.append({"variable": variable, "high_mean": a.mean(), "low_mean": b.mean(), "difference": a.mean() - b.mean(), "cohens_d": cohens_d(a, b), "p_value": p})
    quartiles = pd.DataFrame(quartile_rows)
    quartiles.to_csv(analysis / "word_level_clap_benefit_quartile_comparison.csv", index=False)

    predictors = ["gpt2_error_subject_z", "duration", "rms_energy", "local_speech_rate", "word_length_chars", "position_in_story"]
    reg = features[predictors + ["clap_benefit_subject_z"]].dropna()
    scaler = StandardScaler()
    x = scaler.fit_transform(reg[predictors])
    y = reg.clap_benefit_subject_z.to_numpy()
    model = LinearRegression().fit(x, y)
    rng = np.random.default_rng(SEED)
    boot = np.empty((args.bootstrap, len(predictors)))
    for i in range(args.bootstrap):
        idx = rng.integers(0, len(reg), len(reg))
        boot[i] = LinearRegression().fit(x[idx], y[idx]).coef_
    regression = pd.DataFrame({
        "predictor": predictors, "standardized_beta": model.coef_,
        "bootstrap_ci_low": np.quantile(boot, 0.025, axis=0), "bootstrap_ci_high": np.quantile(boot, 0.975, axis=0),
    })
    regression["model_r2"] = model.score(x, y)
    regression.to_csv(analysis / "word_level_clap_benefit_regression.csv", index=False)

    examples = pd.concat([features.nlargest(30, "clap_benefit_subject_z").assign(group="top30"), features.nsmallest(30, "clap_benefit_subject_z").assign(group="bottom30")])
    example_cols = ["group", "original_word_index", "word", "onset", "duration", "clap_benefit_subject_z", "gpt2_error_subject_z", "rms_energy", "local_speech_rate"]
    examples[example_cols].to_csv(paper / "SuppTable_top_clap_benefit_words.csv", index=False)

    strongest = correlations.iloc[0]
    report = analysis / "word_level_clap_benefit_report.md"
    report.write_text("\n".join([
        "# Word-level CLAP benefit characterization", "",
        f"- GPT-2 error association: rho `{correlations.set_index('variable').loc['gpt2_error_subject_z', 'spearman_rho']:.4f}`.",
        f"- Strongest absolute correlate: `{strongest.variable}` (rho `{strongest.spearman_rho:.4f}`, p `{strongest.p_value:.4g}`).",
        f"- Regression R2: `{model.score(x, y):.4f}`.",
        "- Positive acoustic/duration/pause associations would support local real-audio complementarity; weak effects should remain exploratory.",
        "- The GPT-2 error association is partly mathematically coupled because benefit contains the GPT-2 error term; it should be interpreted alongside the earlier decoupled electrode analysis.",
        "- Aggregate patterns may be reported; individual top/bottom words are diagnostic examples only.",
        "", "## Correlations", "", correlations.to_markdown(index=False),
        "", "## Quartile comparisons", "", quartiles.to_markdown(index=False),
        "", "## Regression", "", regression.to_markdown(index=False),
        "", "## Warnings", "", *(warnings_list or ["No missing inputs. Surprisal was not available and was omitted."]), "",
    ]), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    plot_corr = correlations.sort_values("spearman_rho")
    ax.barh(plot_corr.variable, plot_corr.spearman_rho)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Spearman rho with subject-z CLAP benefit")
    fig.savefig(figures / "FigS_word_level_clap_benefit_correlations.png", dpi=180)
    plt.close(fig)
    plot_vars = ["duration", "rms_energy", "local_speech_rate", "word_length_chars", "gpt2_error_subject_z"]
    fig, axes = plt.subplots(1, len(plot_vars), figsize=(16, 4), constrained_layout=True)
    for ax, variable in zip(axes, plot_vars):
        ax.bar(["low", "high"], [low[variable].mean(), high[variable].mean()])
        ax.set_title(variable)
    fig.savefig(figures / "FigS_high_vs_low_benefit_word_properties.png", dpi=180)
    plt.close(fig)
    print(correlations.to_string(index=False))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise SystemExit(1)
