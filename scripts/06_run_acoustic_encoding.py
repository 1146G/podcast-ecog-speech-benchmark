#!/usr/bin/env python3
"""Run time-ordered acoustic RidgeCV encoding for word-level Podcast ECoG."""

from __future__ import annotations

import argparse
import json
import traceback
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "paths.yaml"
ALPHAS = np.asarray([0.1, 1, 10, 100, 1000, 10000], dtype=np.float64)
N_SPLITS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict word-level ECoG responses from acoustic features."
    )
    parser.add_argument("--subject", default="sub-01", help="BIDS subject ID (default: sub-01)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def normalize_subject(value: str) -> str:
    subject = value.strip().casefold()
    if not subject:
        raise ValueError("Subject cannot be empty.")
    if not subject.startswith("sub-"):
        subject = f"sub-{subject}"
    return subject


def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not config.get("output_root"):
        raise ValueError("Missing required config key: output_root")
    return config


def resolve_config_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, str | None]:
    true_values = np.asarray(y_true, dtype=np.float64)
    pred_values = np.asarray(y_pred, dtype=np.float64)
    finite = np.isfinite(true_values) & np.isfinite(pred_values)
    if finite.sum() < 2:
        return np.nan, "fewer_than_two_finite_pairs"
    true_values = true_values[finite]
    pred_values = pred_values[finite]
    if np.ptp(true_values) == 0:
        return np.nan, "zero_variance_y_true"
    if np.ptp(pred_values) == 0:
        return np.nan, "zero_variance_y_pred"
    return float(np.corrcoef(true_values, pred_values)[0, 1]), None


def modal_alpha(values: np.ndarray) -> float:
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        return np.nan
    counts = Counter(finite)
    return sorted(counts, key=lambda value: (-counts[value], value))[0]


def validate_arrays(data: Any) -> dict[str, np.ndarray]:
    required = (
        "X_acoustic",
        "Y_ecog",
        "words",
        "onsets",
        "channels",
        "window_names",
        "window_bounds",
    )
    missing = [key for key in required if key not in data.files]
    if missing:
        raise KeyError(f"NPZ is missing required arrays: {', '.join(missing)}")

    arrays = {key: data[key] for key in required}
    x = arrays["X_acoustic"]
    y = arrays["Y_ecog"]
    if x.ndim != 2:
        raise ValueError(f"X_acoustic must be 2D, got {x.shape}")
    if y.ndim != 3:
        raise ValueError(f"Y_ecog must be 3D, got {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"X/Y word count mismatch: {x.shape[0]} vs {y.shape[0]}")
    if y.shape[1] != len(arrays["window_names"]):
        raise ValueError("Y window dimension does not match window_names")
    if y.shape[1] != len(arrays["window_bounds"]):
        raise ValueError("Y window dimension does not match window_bounds")
    if y.shape[2] != len(arrays["channels"]):
        raise ValueError("Y channel dimension does not match channels")
    if len(arrays["words"]) != x.shape[0] or len(arrays["onsets"]) != x.shape[0]:
        raise ValueError("words/onsets length does not match X_acoustic")
    if not np.isfinite(x).all():
        raise ValueError("X_acoustic contains non-finite values")
    if not np.isfinite(y).all():
        raise ValueError("Y_ecog contains non-finite values")
    if x.shape[0] < N_SPLITS:
        raise ValueError(f"Need at least {N_SPLITS} words for {N_SPLITS}-fold CV")
    return arrays


def run_encoding(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int], list[str], int]:
    n_words, n_windows, n_channels = y.shape
    predictions = np.full((n_words, n_windows, n_channels), np.nan, dtype=np.float32)
    fold_alphas = np.full((N_SPLITS, n_windows, n_channels), np.nan, dtype=np.float64)
    fold_correlations = np.full((N_SPLITS, n_windows, n_channels), np.nan, dtype=np.float64)
    fold_n_train: list[int] = []
    fold_n_test: list[int] = []
    warning_messages: list[str] = []
    library_warning_count = 0

    splitter = KFold(n_splits=N_SPLITS, shuffle=False)
    for fold_index, (train_indices, test_indices) in enumerate(splitter.split(x)):
        fold_n_train.append(len(train_indices))
        fold_n_test.append(len(test_indices))
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x[train_indices])
        x_test = scaler.transform(x[test_indices])

        for window_index in range(n_windows):
            y_train_all = y[train_indices, window_index, :]
            y_test_all = y[test_indices, window_index, :]
            train_nonconstant = np.ptp(y_train_all, axis=0) != 0
            active_channels = np.flatnonzero(train_nonconstant)
            constant_channels = np.flatnonzero(~train_nonconstant)

            if constant_channels.size:
                constant_means = y_train_all[:, constant_channels].mean(axis=0)
                predictions[np.ix_(test_indices, [window_index], constant_channels)] = (
                    constant_means[None, None, :]
                )
                for channel_index in constant_channels:
                    warning_messages.append(
                        f"fold={fold_index}, window={window_index}, channel={channel_index}: "
                        "zero_variance_training_target"
                    )

            if active_channels.size:
                model = RidgeCV(alphas=ALPHAS, alpha_per_target=True)
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    model.fit(x_train, y_train_all[:, active_channels])
                    predicted = model.predict(x_test)
                library_warning_count += len(captured)
                for warning_item in captured:
                    warning_messages.append(
                        f"fold={fold_index}, window={window_index}: "
                        f"{warning_item.category.__name__}: {warning_item.message}"
                    )

                predicted = np.asarray(predicted)
                if predicted.ndim == 1:
                    predicted = predicted[:, None]
                predictions[:, window_index, :][np.ix_(test_indices, active_channels)] = predicted.astype(
                    np.float32
                )
                selected_alphas = np.atleast_1d(np.asarray(model.alpha_, dtype=np.float64))
                fold_alphas[fold_index, window_index, active_channels] = selected_alphas

            for channel_index in range(n_channels):
                r_value, warning_code = safe_pearson(
                    y_test_all[:, channel_index],
                    predictions[test_indices, window_index, channel_index],
                )
                fold_correlations[fold_index, window_index, channel_index] = r_value
                if warning_code:
                    warning_messages.append(
                        f"fold={fold_index}, window={window_index}, channel={channel_index}: {warning_code}"
                    )

        print(
            f"Completed fold {fold_index + 1}/{N_SPLITS}: "
            f"n_train={len(train_indices)}, n_test={len(test_indices)}"
        )

    if not np.isfinite(predictions).all():
        missing = int((~np.isfinite(predictions)).sum())
        raise RuntimeError(f"Out-of-fold predictions contain {missing} non-finite values")
    return (
        predictions,
        fold_alphas,
        fold_correlations,
        fold_n_train,
        fold_n_test,
        warning_messages,
        library_warning_count,
    )


def build_results(
    subject: str,
    arrays: dict[str, np.ndarray],
    predictions: np.ndarray,
    fold_alphas: np.ndarray,
    fold_correlations: np.ndarray,
    fold_n_train: list[int],
    fold_n_test: list[int],
    warning_messages: list[str],
) -> tuple[pd.DataFrame, np.ndarray]:
    y = arrays["Y_ecog"]
    window_names = arrays["window_names"].astype(str)
    window_bounds = arrays["window_bounds"]
    channels = arrays["channels"].astype(str)
    n_words, n_windows, n_channels = y.shape
    overall_correlations = np.full((n_windows, n_channels), np.nan, dtype=np.float64)

    warning_counts: Counter[tuple[int, int]] = Counter()
    for message in warning_messages:
        window_match = None
        channel_match = None
        for item in message.split(","):
            stripped = item.strip()
            if stripped.startswith("window="):
                window_match = int(stripped.split("=", 1)[1])
            elif stripped.startswith("channel="):
                channel_text = stripped.split("=", 1)[1].split(":", 1)[0]
                channel_match = int(channel_text)
        if window_match is not None and channel_match is not None:
            warning_counts[(window_match, channel_match)] += 1

    rows: list[dict[str, Any]] = []
    for window_index in range(n_windows):
        for channel_index in range(n_channels):
            pearson_r, warning_code = safe_pearson(
                y[:, window_index, channel_index],
                predictions[:, window_index, channel_index],
            )
            if warning_code:
                warning_messages.append(
                    f"overall, window={window_index}, channel={channel_index}: {warning_code}"
                )
                warning_counts[(window_index, channel_index)] += 1
            overall_correlations[window_index, channel_index] = pearson_r
            alpha_values = fold_alphas[:, window_index, channel_index]
            fold_r_values = fold_correlations[:, window_index, channel_index]
            rows.append(
                {
                    "subject": subject,
                    "window_index": window_index,
                    "window_name": window_names[window_index],
                    "window_start": float(window_bounds[window_index, 0]),
                    "window_end": float(window_bounds[window_index, 1]),
                    "channel_index": channel_index,
                    "channel_name": channels[channel_index],
                    "pearson_r": pearson_r,
                    "best_alpha": modal_alpha(alpha_values),
                    "n_train": json.dumps(fold_n_train),
                    "n_test": json.dumps(fold_n_test),
                    "n_folds": N_SPLITS,
                    "n_words": n_words,
                    "fold_pearson_r": json.dumps(
                        [None if not np.isfinite(value) else float(value) for value in fold_r_values]
                    ),
                    "fold_best_alphas": json.dumps(
                        [None if not np.isfinite(value) else float(value) for value in alpha_values]
                    ),
                    "warning_count": warning_counts[(window_index, channel_index)],
                }
            )
    return pd.DataFrame(rows), overall_correlations


def finite_stats(values: np.ndarray) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {"mean": np.nan, "median": np.nan, "max": np.nan}
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "max": float(np.max(finite)),
    }


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(str(column) for column in columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    rows = []
    for _, row in frame.iterrows():
        values = [str(row[column]).replace("|", "\\|") for column in columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *rows])


def save_heatmap(
    subject: str,
    correlations: np.ndarray,
    channels: np.ndarray,
    window_names: np.ndarray,
    figure_path: Path,
) -> None:
    finite = correlations[np.isfinite(correlations)]
    limit = max(0.05, float(np.max(np.abs(finite)))) if finite.size else 1.0
    figure_height = max(14.0, len(channels) * 0.22)
    fig, ax = plt.subplots(figsize=(10, figure_height), constrained_layout=True)
    image = ax.imshow(
        correlations.T,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.set_xticks(np.arange(len(window_names)))
    ax.set_xticklabels(window_names.astype(str), rotation=30, ha="right")
    ax.set_yticks(np.arange(len(channels)))
    ax.set_yticklabels(channels.astype(str), fontsize=7)
    ax.set_xlabel("Response window")
    ax.set_ylabel("ECoG channel")
    ax.set_title(f"{subject} acoustic encoding: out-of-fold Pearson r")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Pearson r")
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


def save_report(
    report_path: Path,
    subject: str,
    input_path: Path,
    arrays: dict[str, np.ndarray],
    results: pd.DataFrame,
    fold_n_train: list[int],
    fold_n_test: list[int],
    warning_messages: list[str],
    library_warning_count: int,
    results_path: Path,
    figure_path: Path,
) -> None:
    overall = finite_stats(results["pearson_r"].to_numpy())
    window_rows = []
    for window_index, group in results.groupby("window_index", sort=True):
        stats = finite_stats(group["pearson_r"].to_numpy())
        first = group.iloc[0]
        window_rows.append(
            {
                "window": first["window_name"],
                "bounds": f"{first['window_start']:.1f}–{first['window_end']:.1f} s",
                "mean_r": f"{stats['mean']:.6f}",
                "median_r": f"{stats['median']:.6f}",
                "max_r": f"{stats['max']:.6f}",
            }
        )
    window_frame = pd.DataFrame(window_rows)

    top = results.sort_values("pearson_r", ascending=False, na_position="last").head(15).copy()
    top_frame = top[
        ["window_name", "channel_name", "pearson_r", "best_alpha"]
    ].copy()
    top_frame["pearson_r"] = top_frame["pearson_r"].map(lambda value: f"{value:.6f}")

    nan_count = int(results["pearson_r"].isna().sum())
    lines = [
        f"# Acoustic encoding: {subject}",
        "",
        f"Generated: `{datetime.now().astimezone().isoformat(timespec='seconds')}`",
        "",
        f"- Input NPZ: `{input_path}`",
        f"- Results CSV: `{results_path}`",
        f"- Heatmap: `{figure_path}`",
        f"- X shape: `{arrays['X_acoustic'].shape}`",
        f"- Y shape: `{arrays['Y_ecog'].shape}`",
        f"- Number of windows: `{arrays['Y_ecog'].shape[1]}`",
        f"- Number of channels: `{arrays['Y_ecog'].shape[2]}`",
        "",
        "## Cross-validation",
        "",
        f"- Outer CV: `{N_SPLITS}` contiguous folds using `KFold(shuffle=False)`",
        f"- Training sizes by fold: `{fold_n_train}`",
        f"- Test sizes by fold: `{fold_n_test}`",
        "- StandardScaler is fitted only on each fold's training rows.",
        f"- RidgeCV alpha candidates: `{ALPHAS.tolist()}`",
        "- `RidgeCV(alpha_per_target=True)` independently selects an alpha for each channel while sharing the design-matrix decomposition within a window.",
        "- Final Pearson r is calculated from concatenated out-of-fold predictions in original word order.",
        "",
        "## Overall summary",
        "",
        f"- Overall mean r: `{overall['mean']}`",
        f"- Overall median r: `{overall['median']}`",
        f"- Maximum r: `{overall['max']}`",
        f"- NaN count: `{nan_count}`",
        f"- Warning count: `{len(warning_messages)}`",
        f"- Captured sklearn/numpy warning count: `{library_warning_count}`",
        "",
        "## Window summary",
        "",
        markdown_table(window_frame),
        "",
        "## Top 15 channel × window results",
        "",
        markdown_table(top_frame),
        "",
        "## Warnings",
        "",
    ]
    if warning_messages:
        lines.extend(f"- `{message}`" for message in warning_messages[:100])
        if len(warning_messages) > 100:
            lines.append(f"- ... {len(warning_messages) - 100} additional warnings omitted")
    else:
        lines.append("No zero-variance or library warnings were encountered.")
    lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    subject = normalize_subject(args.subject)
    try:
        config = load_config(args.config.resolve())
        output_root = resolve_config_path(config["output_root"])
        input_path = output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz"
        results_path = output_root / "encoding" / f"{subject}_acoustic_encoding_results.csv"
        report_path = output_root / "audit" / f"acoustic_encoding_{subject}.md"
        figure_path = output_root / "figures" / f"{subject}_acoustic_encoding_heatmap.png"
        if not input_path.is_file():
            raise FileNotFoundError(f"Word-level input dataset not found: {input_path}")

        with np.load(input_path, allow_pickle=False) as data:
            arrays = validate_arrays(data)
        x = np.asarray(arrays["X_acoustic"], dtype=np.float64)
        y = np.asarray(arrays["Y_ecog"], dtype=np.float64)

        (
            predictions,
            fold_alphas,
            fold_correlations,
            fold_n_train,
            fold_n_test,
            warning_messages,
            library_warning_count,
        ) = run_encoding(x, y)
        results, correlations = build_results(
            subject,
            arrays,
            predictions,
            fold_alphas,
            fold_correlations,
            fold_n_train,
            fold_n_test,
            warning_messages,
        )

        results_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(results_path, index=False)
        save_heatmap(
            subject,
            correlations,
            arrays["channels"],
            arrays["window_names"],
            figure_path,
        )
        save_report(
            report_path,
            subject,
            input_path,
            arrays,
            results,
            fold_n_train,
            fold_n_test,
            warning_messages,
            library_warning_count,
            results_path,
            figure_path,
        )

        stats = finite_stats(results["pearson_r"].to_numpy())
        print("Acoustic encoding completed.")
        print(f"X shape: {arrays['X_acoustic'].shape}")
        print(f"Y shape: {arrays['Y_ecog'].shape}")
        print(
            f"Pearson r: mean={stats['mean']:.6f}, median={stats['median']:.6f}, "
            f"max={stats['max']:.6f}"
        )
        print(f"NaN results: {int(results['pearson_r'].isna().sum())}")
        print(f"Warnings: {len(warning_messages)}")
        print(f"Results saved to: {results_path}")
        print(f"Report saved to: {report_path}")
        print(f"Heatmap saved to: {figure_path}")
        return 0
    except Exception as error:
        print(f"Acoustic encoding failed: {type(error).__name__}: {error}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
