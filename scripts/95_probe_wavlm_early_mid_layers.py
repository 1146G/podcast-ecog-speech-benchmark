#!/usr/bin/env python3
"""Exploratory WavLM-large early/middle layer probe.

This is an internal sanity check, not a manuscript-changing analysis. It tests
two pre-specified WavLM-large layers by the same time-ordered RidgeCV encoding
pipeline used for the existing final-layer WavLM result.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import os
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"
SCRIPT06 = PROJECT_ROOT / "scripts" / "06_run_acoustic_encoding.py"
SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 10))
MODEL_ID = "microsoft/wavlm-large"
DEFAULT_LAYERS = (6, 12)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENCODING = load_module("encoding_shared", SCRIPT06)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe early/middle WavLM-large layers.")
    parser.add_argument("--layers", nargs="+", type=int, default=list(DEFAULT_LAYERS), help="1-based WavLM transformer layers to test.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse cached layer feature files when present.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def validate_layers(layers: list[int], n_hidden_layers: int) -> list[int]:
    unique = sorted(dict.fromkeys(int(x) for x in layers))
    bad = [x for x in unique if x < 1 or x > n_hidden_layers]
    if bad:
        raise ValueError(f"Invalid WavLM layers {bad}; valid range is 1..{n_hidden_layers}")
    return unique


def feature_path(feature_root: Path, layer: int) -> Path:
    return feature_root / f"wavlm_large_layer{layer:02d}_word_features.npy"


def extract_layers(
    dataset_root: Path,
    output_root: Path,
    layers: list[int],
    batch_size: int,
    requested_device: str,
    skip_existing: bool,
) -> tuple[dict[int, Path], dict[str, Any], list[str]]:
    # The local workstation may have stale HuggingFace cache variables pointing
    # to detached drives. Prefer the existing <local_huggingface_cache> cache when present.
    stable_hf_home = Path(os.environ.get("HF_HOME", "models/huggingface"))
    if stable_hf_home.exists():
        os.environ["HF_HOME"] = str(stable_hf_home)
        os.environ["HF_HUB_CACHE"] = str(stable_hf_home / "hub")
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(stable_hf_home / "hub")
        os.environ["TRANSFORMERS_CACHE"] = str(stable_hf_home / "hub")
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor, AutoModel

    feature_root = output_root / "features" / "wavlm_layer_probe"
    feature_root.mkdir(parents=True, exist_ok=True)
    existing = {layer: feature_path(feature_root, layer) for layer in layers}
    if skip_existing and all(path.exists() for path in existing.values()):
        metadata = {
            "model_id": MODEL_ID,
            "layers": layers,
            "pooling": "hidden_state_layer_mean_over_valid_time",
            "reused_existing_features": True,
        }
        return existing, metadata, ["reused_existing_layer_features"]

    device = "cuda" if requested_device == "auto" and torch.cuda.is_available() else requested_device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    n_hidden_layers = int(getattr(model.config, "num_hidden_layers", 24))
    layers = validate_layers(layers, n_hidden_layers)

    audio, sr = sf.read(dataset_root / "stimuli" / "podcast.wav", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    target_sr = int(getattr(extractor, "sampling_rate", 16000))
    if int(sr) != target_sr:
        gcd = math.gcd(int(sr), target_sr)
        audio = resample_poly(audio, target_sr // gcd, int(sr) // gcd).astype(np.float32)
    else:
        audio = audio.astype(np.float32)

    metadata_csv = output_root / "features" / "clap_audio_context1.0_metadata_all5136.csv"
    if not metadata_csv.exists():
        raise FileNotFoundError(f"Missing word-aligned audio clip metadata: {metadata_csv}")
    metadata = pd.read_csv(metadata_csv)
    clips: list[np.ndarray] = []
    for row in metadata.itertuples():
        start = max(0, int(round(float(row.clip_start) * target_sr)))
        end = min(len(audio), max(start + 1, int(round(float(row.clip_end) * target_sr))))
        clips.append(audio[start:end])

    pooled_by_layer: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    with torch.inference_mode():
        for start in range(0, len(clips), batch_size):
            batch = clips[start:start + batch_size]
            inputs = extractor(batch, sampling_rate=target_sr, return_tensors="pt", padding=True, return_attention_mask=True)
            input_values = inputs["input_values"].to(device)
            attention_mask = inputs.get("attention_mask")
            kwargs = {"attention_mask": attention_mask.to(device)} if attention_mask is not None else {}
            outputs = model(input_values, **kwargs, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            for layer in layers:
                hidden = hidden_states[layer]
                if attention_mask is not None and hasattr(model, "_get_feature_vector_attention_mask"):
                    mask = model._get_feature_vector_attention_mask(hidden.shape[1], attention_mask.to(device)).unsqueeze(-1)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                else:
                    pooled = hidden.mean(dim=1)
                pooled_by_layer[layer].append(pooled.cpu().float().numpy())
            if start % (batch_size * 10) == 0 or start + batch_size >= len(clips):
                print(f"[WavLM layer probe] {min(start + batch_size, len(clips))}/{len(clips)}", flush=True)

    paths: dict[int, Path] = {}
    for layer in layers:
        features = np.concatenate(pooled_by_layer[layer]).astype(np.float32)
        if features.shape != (5136, 1024) or not np.isfinite(features).all():
            raise ValueError(f"Invalid layer {layer} features: shape={features.shape}, finite={np.isfinite(features).all()}")
        path = feature_path(feature_root, layer)
        np.save(path, features)
        paths[layer] = path

    metadata_out = {
        "model_id": MODEL_ID,
        "device": device,
        "sampling_rate": target_sr,
        "layers": layers,
        "hidden_state_indexing": "hidden_states[0]=conv/embedding output, hidden_states[layer]=1-based transformer layer output",
        "pooling": "hidden_state_layer_mean_over_valid_time",
        "feature_dimension": 1024,
        "shape": [5136, 1024],
        "context_metadata": str(metadata_csv),
    }
    (feature_root / "wavlm_layer_probe_metadata.yaml").write_text(yaml.safe_dump(metadata_out, sort_keys=False), encoding="utf-8")
    return paths, metadata_out, [f"extracted_layer_{layer:02d}" for layer in layers]


def load_subject_data(output_root: Path) -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray]:
    subject_data: dict[str, dict[str, Any]] = {}
    y_parts = []
    valid_indices: np.ndarray | None = None
    for subject in SUBJECTS:
        path = output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz"
        with np.load(path, allow_pickle=False) as data:
            y = np.asarray(data["Y_ecog"], dtype=np.float64)
            valid = data["valid_word_indices"].astype(np.int64)
            arrays = {key: data[key] for key in ("channels", "window_names", "window_bounds", "valid_word_indices")}
        if valid_indices is None:
            valid_indices = valid
        elif not np.array_equal(valid_indices, valid):
            raise ValueError(f"valid_word_indices differ for {subject}; this probe assumes common valid word rows")
        subject_data[subject] = {"Y_ecog": y, **arrays}
        y_parts.append(y)
    if valid_indices is None:
        raise RuntimeError("No subject data loaded")
    return subject_data, np.concatenate(y_parts, axis=2), valid_indices


def correlation_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = np.full(y.shape[1:], np.nan)
    for window in range(y.shape[1]):
        for channel in range(y.shape[2]):
            out[window, channel], _ = ENCODING.safe_pearson(y[:, window, channel], pred[:, window, channel])
    return out


def summarize(subject: str, feature_name: str, layer: int | str, corr: np.ndarray) -> dict[str, Any]:
    values = corr[np.isfinite(corr)]
    channel_max = np.nanmax(corr, axis=0)
    n_top = max(1, int(np.ceil(len(channel_max) * 0.1)))
    best_flat = int(np.nanargmax(corr))
    best_window, best_channel = np.unravel_index(best_flat, corr.shape)
    return {
        "subject": subject,
        "feature_name": feature_name,
        "layer": layer,
        "mean_r": float(values.mean()),
        "median_r": float(np.median(values)),
        "max_r": float(values.max()),
        "top10_channel_max_mean_r": float(np.sort(channel_max)[-n_top:].mean()),
        "best_window_index": int(best_window),
        "best_channel_index": int(best_channel),
    }


def encode_layer(
    output_root: Path,
    subject_data: dict[str, dict[str, Any]],
    y_joint: np.ndarray,
    valid_indices: np.ndarray,
    layer: int,
    layer_feature_file: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    layer_all = np.load(layer_feature_file, mmap_mode="r", allow_pickle=False)
    wavlm_x = np.asarray(layer_all[valid_indices], dtype=np.float64)
    gpt2_all = np.load(output_root / "features" / "gpt2_layer24_word_mean_all5136.npy", mmap_mode="r", allow_pickle=False)
    gpt2_x = np.asarray(gpt2_all[valid_indices], dtype=np.float64)
    models = {
        f"wavlm_large_layer{layer:02d}": wavlm_x,
        f"gpt2_plus_wavlm_large_layer{layer:02d}": np.concatenate([gpt2_x, wavlm_x], axis=1),
    }
    for feature_name, x in models.items():
        print(f"[encoding] {feature_name}: X={x.shape}, Y={y_joint.shape}", flush=True)
        predictions, *_rest = ENCODING.run_encoding(x, y_joint)
        cursor = 0
        for subject, arrays in subject_data.items():
            n_channels = arrays["Y_ecog"].shape[2]
            subject_pred = predictions[:, :, cursor:cursor + n_channels]
            corr = correlation_matrix(arrays["Y_ecog"], subject_pred)
            rows.append(summarize(subject, feature_name, layer, corr))
            cursor += n_channels
    return pd.DataFrame(rows)


def load_final_layer_reference(output_root: Path) -> pd.DataFrame:
    rows = []
    wavlm_path = output_root / "analysis" / "wavlm_control" / "wavlm_encoding_subject_summary.csv"
    fusion_path = output_root / "analysis" / "wavlm_control" / "gpt2_wavlm_fusion_subject_summary.csv"
    if wavlm_path.exists():
        df = pd.read_csv(wavlm_path)
        for _, row in df.iterrows():
            rows.append({
                "subject": row["subject"],
                "feature_name": "wavlm_large_final_layer24",
                "layer": "final/24",
                "mean_r": row["mean_r"],
                "median_r": row["median_r"],
                "max_r": row["max_r"],
                "top10_channel_max_mean_r": row.get("top10_mean_r", np.nan),
                "best_window_index": np.nan,
                "best_channel_index": np.nan,
            })
    if fusion_path.exists():
        df = pd.read_csv(fusion_path)
        for _, row in df.iterrows():
            rows.append({
                "subject": row["subject"],
                "feature_name": "gpt2_plus_wavlm_large_final_layer24",
                "layer": "final/24",
                "mean_r": row["mean_r"],
                "median_r": row["median_r"],
                "max_r": row["max_r"],
                "top10_channel_max_mean_r": row.get("top10_mean_r", np.nan),
                "best_window_index": np.nan,
                "best_channel_index": np.nan,
            })
    return pd.DataFrame(rows)


def group_summary(subject_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (feature, layer), df in subject_summary.groupby(["feature_name", "layer"], dropna=False):
        rows.append({
            "feature_name": feature,
            "layer": layer,
            "n_subjects": int(df["subject"].nunique()),
            "group_mean_r": float(df["mean_r"].mean()),
            "group_median_r": float(df["mean_r"].median()),
            "group_sem_r": float(df["mean_r"].std(ddof=1) / np.sqrt(len(df))) if len(df) > 1 else np.nan,
            "group_mean_max_r": float(df["max_r"].mean()),
            "group_mean_top10_channel_max_r": float(df["top10_channel_max_mean_r"].mean()),
        })
    return pd.DataFrame(rows).sort_values(["feature_name", "layer"], kind="stable")


def plot_group(group: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=180)
    labels = group["feature_name"].str.replace("gpt2_plus_", "GPT-2+", regex=False).str.replace("wavlm_large_", "WavLM ", regex=False).tolist()
    x = np.arange(len(group))
    ax.bar(x, group["group_mean_r"], yerr=group["group_sem_r"], capsize=4, color="#2b6cb0")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Across-subject mean r")
    ax.set_title("Exploratory WavLM-large layer probe")
    ax.axhline(0, color="black", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    args = parse_args()
    config = load_config(resolve(args.config))
    dataset_root = resolve(config["dataset_root"])
    output_root = resolve(config["output_root"])
    analysis_dir = output_root / "analysis" / "wavlm_layer_probe"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    try:
        layer_paths, metadata, attempts = extract_layers(
            dataset_root,
            output_root,
            args.layers,
            args.batch_size,
            args.device,
            args.skip_existing,
        )
        subject_data, y_joint, valid_indices = load_subject_data(output_root)
        all_subject_rows = []
        for layer in sorted(layer_paths):
            layer_summary = encode_layer(output_root, subject_data, y_joint, valid_indices, layer, layer_paths[layer])
            layer_summary.to_csv(analysis_dir / f"wavlm_large_layer{layer:02d}_subject_summary.csv", index=False)
            all_subject_rows.append(layer_summary)
        subject_summary = pd.concat(all_subject_rows + [load_final_layer_reference(output_root)], ignore_index=True)
        subject_summary.to_csv(analysis_dir / "wavlm_layer_probe_subject_summary.csv", index=False)
        group = group_summary(subject_summary)
        group.to_csv(analysis_dir / "wavlm_layer_probe_group_summary.csv", index=False)
        plot_group(group, analysis_dir / "wavlm_layer_probe_group_mean_r.png")

        best_fusion = group[group["feature_name"].str.startswith("gpt2_plus")].sort_values("group_mean_r", ascending=False).head(1)
        best_wavlm = group[~group["feature_name"].str.startswith("gpt2_plus")].sort_values("group_mean_r", ascending=False).head(1)
        report = [
            "# Exploratory WavLM-large layer probe",
            "",
            "This is an internal sanity check only. It tests two pre-specified layers rather than scanning all layers.",
            "",
            f"- Model: `{MODEL_ID}`",
            f"- Tested layers: `{sorted(layer_paths)}`",
            "- Existing final-layer reference is included for context when available.",
            "- Layer indexing: `hidden_states[0]` is the convolutional/embedding output; `hidden_states[layer]` is the 1-based transformer layer output.",
            "- Pooling: mean over valid time frames within the same word-aligned audio clips used by the current WavLM analysis.",
            f"- Attempts: `{attempts}`",
            "",
            "## Group summary",
            "",
            group.to_markdown(index=False),
            "",
        ]
        if not best_wavlm.empty:
            row = best_wavlm.iloc[0]
            report.append(f"- Best WavLM-only among these rows: `{row.feature_name}` with group mean r = `{row.group_mean_r:.6f}`.")
        if not best_fusion.empty:
            row = best_fusion.iloc[0]
            report.append(f"- Best GPT-2+WavLM fusion among these rows: `{row.feature_name}` with group mean r = `{row.group_mean_r:.6f}`.")
        report.extend([
            "",
            "## Interpretation guardrail",
            "",
            "Do not replace the current manuscript result with a best layer based on this exploratory probe without a separate layer-selection control or a full layer-profile correction. If useful, this can be reported only as supplementary robustness/exploration.",
        ])
        (analysis_dir / "wavlm_layer_probe_report.md").write_text("\n".join(report), encoding="utf-8")
        print(group.to_string(index=False))
        print(f"Output directory: {analysis_dir}")
        return 0
    except Exception as exc:
        tb = traceback.format_exc()
        (analysis_dir / "wavlm_layer_probe_report.md").write_text(
            f"# Exploratory WavLM-large layer probe failed\n\n{type(exc).__name__}: {exc}\n\n```text\n{tb}\n```",
            encoding="utf-8",
        )
        print(tb)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
