#!/usr/bin/env python3
"""Test whether Wav2Vec2 reproduces CLAP1.0 high-error complementarity."""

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


ENCODING = load_module("wav_high_error_encoding", SCRIPT06)
DECOUPLED = load_module("wav_high_error_decoupled", SCRIPT26)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def mse(y: np.ndarray, pred: np.ndarray, window: int, channels: np.ndarray) -> np.ndarray:
    return np.mean((np.asarray(y[:, window, channels] - pred[:, window, channels], dtype=np.float32)) ** 2, axis=1, dtype=np.float64)


def benefit(y: np.ndarray, base: np.ndarray, model: np.ndarray, window: int, channels: np.ndarray) -> np.ndarray:
    base_error = mse(y, base, window, channels)
    scale_eps = max(float(np.median(base_error)) * 1e-6, np.finfo(np.float64).tiny)
    return (base_error - mse(y, model, window, channels)) / np.maximum(base_error, scale_eps)


def signflip(values: np.ndarray, n_perm: int) -> float:
    rng = np.random.default_rng(SEED + 44)
    observed = abs(values.mean())
    signs = rng.choice((-1., 1.), size=(n_perm, len(values)))
    return float((1 + (np.abs((signs * values[None, :]).mean(axis=1)) >= observed).sum()) / (1 + n_perm))


def ensure_oof(output_root: Path, skip_existing: bool) -> None:
    paths = [output_root / "predictions" / f"{subject}_oof_predictions_wav2vec2_control.npz" for subject in SUBJECTS]
    if all(path.is_file() for path in paths):
        print("Reusing Wav2Vec2 OOF predictions", flush=True)
        return
    feature_path = output_root / "features" / "speech_audio_models" / "wav2vec2_base_word_features_context1.npy"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Missing Wav2Vec2 features: {feature_path}. Run script 41 first.")
    wav_all = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    gpt2_all = np.load(output_root / "features" / "gpt2_layer24_word_mean_all5136.npy", mmap_mode="r", allow_pickle=False)
    subject_data, y_parts, valid_indices = {}, [], None
    for subject in SUBJECTS:
        with np.load(output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz", allow_pickle=False) as data:
            y = np.asarray(data["Y_ecog"], dtype=np.float64)
            valid = data["valid_word_indices"].astype(np.int64)
            arrays = {key: data[key] for key in ("words", "onsets", "offsets", "channels", "window_names", "window_bounds", "valid_word_indices")}
        valid_indices = valid if valid_indices is None else valid_indices
        subject_data[subject] = {"Y_ecog": y, **arrays}
        y_parts.append(y)
    x = np.concatenate([np.asarray(gpt2_all[valid_indices], dtype=np.float64), np.asarray(wav_all[valid_indices], dtype=np.float64)], axis=1)
    y_joint = np.concatenate(y_parts, axis=2)
    print(f"Running GPT-2+Wav2Vec2 OOF: X={x.shape}, Y={y_joint.shape}", flush=True)
    pred, _, _, _, _, warnings_list, library_warnings = ENCODING.run_encoding(x, y_joint)
    print(f"warnings={len(warnings_list)} library={library_warnings}", flush=True)
    cursor = 0
    for subject, arrays in subject_data.items():
        nc = arrays["Y_ecog"].shape[2]
        context_path = output_root / "predictions" / f"{subject}_oof_predictions_clap_context1.0.npz"
        with np.load(context_path, allow_pickle=False) as data:
            gpt2_pred = np.asarray(data["Y_pred_gpt2"], dtype=np.float32)
        out = output_root / "predictions" / f"{subject}_oof_predictions_wav2vec2_control.npz"
        np.savez_compressed(out, Y_true=np.asarray(arrays["Y_ecog"], dtype=np.float32), Y_pred_gpt2=gpt2_pred, Y_pred_gpt2_wav2vec2=np.asarray(pred[:, :, cursor:cursor + nc], dtype=np.float32), words=arrays["words"], onsets=arrays["onsets"], offsets=arrays["offsets"], channels=arrays["channels"], window_names=arrays["window_names"], window_bounds=arrays["window_bounds"], valid_word_indices=arrays["valid_word_indices"])
        cursor += nc


def main() -> int:
    args = parse_args()
    output_root = resolve(load_config(resolve(args.config))["output_root"])
    analysis = output_root / "analysis" / "wav2vec2_high_error_control"
    figures = output_root / "figures" / "wav2vec2_high_error_control"
    paper = output_root / "paper_ready" / "tables"
    for path in (analysis, figures, paper):
        path.mkdir(parents=True, exist_ok=True)
    warnings_list = []
    try:
        ensure_oof(output_root, args.skip_existing)
    except Exception as exc:
        warning = f"Cannot create Wav2Vec2 OOF predictions: {type(exc).__name__}: {exc}"
        (analysis / "wav2vec2_high_error_control_report.md").write_text("# Wav2Vec2 high-error control\n\n" + warning, encoding="utf-8")
        raise RuntimeError(warning) from exc
    electrode = pd.read_csv(output_root / "analysis" / "electrode_level_gpt2_clap_delta.csv")
    subject_rows = []
    for subject in SUBJECTS:
        wav_path = output_root / "predictions" / f"{subject}_oof_predictions_wav2vec2_control.npz"
        clap_path = output_root / "predictions" / f"{subject}_oof_predictions_clap_context1.0.npz"
        if not wav_path.is_file() or not clap_path.is_file():
            warnings_list.append(f"missing OOF for {subject}: {wav_path} or {clap_path}")
            continue
        with np.load(wav_path, allow_pickle=False) as data:
            y = np.asarray(data["Y_true"], dtype=np.float32)
            gpt2 = np.asarray(data["Y_pred_gpt2"], dtype=np.float32)
            wav = np.asarray(data["Y_pred_gpt2_wav2vec2"], dtype=np.float32)
            windows = np.asarray(data["window_names"], dtype=str)
        with np.load(clap_path, allow_pickle=False) as data:
            clap = np.asarray(data["Y_pred_gpt2_clap_context"], dtype=np.float32)
        pool, _ = DECOUPLED.select_pool(electrode[electrode.subject.eq(subject)], y.shape[2], .20)
        selection, test = DECOUPLED.split_pool(pool, DECOUPLED.subject_seed(SEED, subject, 20))
        for window, label in enumerate(windows):
            selection_error = mse(y, gpt2, window, selection)
            high, low, _, _ = DECOUPLED.high_low_masks(selection_error)
            clap_b = benefit(y, gpt2, clap, window, test)
            wav_b = benefit(y, gpt2, wav, window, test)
            entries = [
                ("clap_high_error_benefit", clap_b[high].mean()),
                ("wav2vec2_high_error_benefit", wav_b[high].mean()),
                ("clap_minus_wav2vec2_high_error", clap_b[high].mean() - wav_b[high].mean()),
                ("clap_high_minus_low", clap_b[high].mean() - clap_b[low].mean()),
                ("wav2vec2_high_minus_low", wav_b[high].mean() - wav_b[low].mean()),
            ]
            for condition, value in entries:
                subject_rows.append({"subject": subject, "window_id": window, "window_label": label, "condition": condition, "delta": float(value)})
    subjects = pd.DataFrame(subject_rows)
    subjects.to_csv(analysis / "wav2vec2_high_error_subject_results.csv", index=False)
    rows = []
    for (window, label, condition), group in subjects.groupby(["window_id", "window_label", "condition"]):
        values = group.delta.to_numpy(dtype=float)
        t_p = wilcoxon_p = np.nan
        if stats is not None:
            t_p = float(stats.ttest_1samp(values, 0).pvalue)
            try:
                wilcoxon_p = float(stats.wilcoxon(values).pvalue)
            except ValueError:
                pass
        rows.append({"window_id": window, "window_label": label, "condition": condition, "mean_delta": values.mean(), "sem_delta": values.std(ddof=1) / math.sqrt(len(values)), "positive_subjects": int((values > 0).sum()), "n_subjects": len(values), "paired_t_p": t_p, "wilcoxon_p": wilcoxon_p, "signflip_permutation_p": signflip(values, args.n_perm)})
    summary = pd.DataFrame(rows)
    summary.to_csv(analysis / "wav2vec2_high_error_statistics.csv", index=False)
    summary.to_csv(paper / "SuppTable_wav2vec2_high_error_control.csv", index=False)
    clap = summary[summary.condition.eq("clap_high_error_benefit")]
    wav = summary[summary.condition.eq("wav2vec2_high_error_benefit")]
    difference = summary[summary.condition.eq("clap_minus_wav2vec2_high_error")]
    report = analysis / "wav2vec2_high_error_control_report.md"
    report.write_text("\n".join([
        "# Wav2Vec2 high-error control", "",
        "Primary metric: relative MSE improvement on held-out test electrodes for words selected as high-error using disjoint GPT-2 selection electrodes.", "",
        f"- Mean CLAP high-error benefit across windows: `{clap.mean_delta.mean():.6f}`.",
        f"- Mean Wav2Vec2 high-error benefit across windows: `{wav.mean_delta.mean():.6f}`.",
        f"- Mean CLAP minus Wav2Vec2 high-error difference: `{difference.mean_delta.mean():.6f}`.",
        f"- Windows where CLAP exceeds Wav2Vec2 with sign-flip p < .05: `{difference[difference.signflip_permutation_p < .05].window_label.tolist()}`.",
        "- If Wav2Vec2 remains weak while CLAP is positive, the result supports a distinctive contribution from audio-text aligned representations. If Wav2Vec2 matches CLAP, the claim should broaden to real-audio speech representation complementarity.",
        "", "## Statistics", "", summary.to_markdown(index=False), "", "## Warnings", "", *(warnings_list or ["No missing inputs."]), "",
    ]), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for condition, label, marker in [("clap_high_error_benefit", "CLAP1.0", "o"), ("wav2vec2_high_error_benefit", "Wav2Vec2", "s")]:
        frame = summary[summary.condition.eq(condition)].sort_values("window_id")
        ax.errorbar(frame.window_label, frame.mean_delta, yerr=frame.sem_delta, marker=marker, capsize=3, label=label)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_ylabel("High-error relative MSE improvement")
    ax.set_xlabel("Response window")
    ax.legend()
    fig.savefig(figures / "FigS_wav2vec2_high_error_control.png", dpi=180)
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
