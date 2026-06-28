#!/usr/bin/env python3
"""WavLM speech-only encoder control for GPT-2/CLAP complementarity."""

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
MODEL_CANDIDATES = ("microsoft/wavlm-large", "microsoft/wavlm-base-plus")
SEED = 42


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ENCODING = load_module("wavlm_encoding_shared", SCRIPT06)
DECOUPLED = load_module("wavlm_decoupled_shared", SCRIPT26)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WavLM speech encoder control.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def extract_candidate(model_id: str, dataset_root: Path, output_root: Path, batch_size: int, requested_device: str) -> tuple[np.ndarray, dict[str, Any]]:
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import AutoFeatureExtractor, AutoModel

    device = "cuda" if requested_device == "auto" and torch.cuda.is_available() else requested_device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    extractor = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    audio, sr = sf.read(dataset_root / "stimuli" / "podcast.wav", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    target_sr = int(getattr(extractor, "sampling_rate", 16000))
    if int(sr) != target_sr:
        gcd = math.gcd(int(sr), target_sr)
        audio = resample_poly(audio, target_sr // gcd, int(sr) // gcd).astype(np.float32)
    else:
        audio = audio.astype(np.float32)
    metadata = pd.read_csv(output_root / "features" / "clap_audio_context1.0_metadata_all5136.csv")
    clips = []
    for row in metadata.itertuples():
        start = max(0, int(round(float(row.clip_start) * target_sr)))
        end = min(len(audio), max(start + 1, int(round(float(row.clip_end) * target_sr))))
        clips.append(audio[start:end])
    batches = []
    with torch.inference_mode():
        for start in range(0, len(clips), batch_size):
            batch = clips[start:start + batch_size]
            inputs = extractor(batch, sampling_rate=target_sr, return_tensors="pt", padding=True, return_attention_mask=True)
            input_values = inputs["input_values"].to(device)
            attention_mask = inputs.get("attention_mask")
            kwargs = {"attention_mask": attention_mask.to(device)} if attention_mask is not None else {}
            hidden = model(input_values, **kwargs).last_hidden_state
            if attention_mask is not None and hasattr(model, "_get_feature_vector_attention_mask"):
                mask = model._get_feature_vector_attention_mask(hidden.shape[1], attention_mask.to(device)).unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                pooled = hidden.mean(dim=1)
            batches.append(pooled.cpu().float().numpy())
            if start % (batch_size * 10) == 0 or start + batch_size >= len(clips):
                print(f"[{model_id}] {min(start + batch_size, len(clips))}/{len(clips)}", flush=True)
    features = np.concatenate(batches).astype(np.float32)
    if features.shape[0] != 5136 or not np.isfinite(features).all():
        raise ValueError(f"Invalid WavLM features: {features.shape}")
    metadata_out = {"model_id": model_id, "device": device, "sampling_rate": target_sr, "pooling": "final_hidden_mean_over_valid_time", "feature_dimension": int(features.shape[1]), "shape": list(features.shape)}
    return features, metadata_out


def ensure_features(dataset_root: Path, output_root: Path, batch_size: int, device: str) -> tuple[Path, dict[str, Any], list[str]]:
    feature_root = output_root / "features" / "wavlm"
    feature_root.mkdir(parents=True, exist_ok=True)
    path = feature_root / "wavlm_word_features.npy"
    metadata_path = feature_root / "wavlm_feature_metadata.yaml"
    attempts: list[str] = []
    if path.is_file() and metadata_path.is_file():
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        return path, metadata, ["reused_existing_features"]
    last_error = None
    for model_id in MODEL_CANDIDATES:
        try:
            features, metadata = extract_candidate(model_id, dataset_root, output_root, batch_size, device)
            np.save(path, features)
            metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
            attempts.append(f"SUCCESS {model_id}")
            return path, metadata, attempts
        except Exception as exc:
            last_error = exc
            attempts.append(f"FAILED {model_id}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
    raise RuntimeError("; ".join(attempts)) from last_error


def correlation_matrix(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = np.full(y.shape[1:], np.nan)
    for window in range(y.shape[1]):
        for channel in range(y.shape[2]):
            out[window, channel], _ = ENCODING.safe_pearson(y[:, window, channel], pred[:, window, channel])
    return out


def summarize(subject: str, model: str, corr: np.ndarray) -> dict[str, Any]:
    values = corr[np.isfinite(corr)]
    channel_max = np.nanmax(corr, axis=0)
    n_top = max(1, int(np.ceil(len(channel_max) * .1)))
    return {"subject": subject, "model": model, "mean_r": values.mean(), "median_r": np.median(values), "max_r": values.max(), "top10_mean_r": np.sort(channel_max)[-n_top:].mean()}


def signflip(values: np.ndarray, n_perm: int) -> float:
    rng = np.random.default_rng(SEED)
    observed = abs(values.mean())
    signs = rng.choice((-1., 1.), size=(n_perm, len(values)))
    return float((1 + (np.abs((signs * values[None, :]).mean(axis=1)) >= observed).sum()) / (1 + n_perm))


def fdr_bh(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranked = values[order]
    adjusted = np.minimum.accumulate((ranked * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1)
    return out


def relative_benefit(y: np.ndarray, base: np.ndarray, model: np.ndarray, channels: np.ndarray) -> np.ndarray:
    base_error = np.mean((y[:, :, channels] - base[:, :, channels]) ** 2, axis=(1, 2), dtype=np.float64)
    model_error = np.mean((y[:, :, channels] - model[:, :, channels]) ** 2, axis=(1, 2), dtype=np.float64)
    eps = max(float(np.median(base_error)) * 1e-6, np.finfo(np.float64).tiny)
    return (base_error - model_error) / np.maximum(base_error, eps)


def main() -> int:
    args = parse_args()
    config = load_config(resolve(args.config))
    dataset_root, output_root = resolve(config["dataset_root"]), resolve(config["output_root"])
    encoding_root = output_root / "encoding" / "wavlm_control"
    analysis = output_root / "analysis" / "wavlm_control"
    figure_root = analysis
    for path in (encoding_root, analysis):
        path.mkdir(parents=True, exist_ok=True)
    report = analysis / "wavlm_control_report.md"
    try:
        feature_path, metadata, attempts = ensure_features(dataset_root, output_root, args.batch_size, args.device)
    except Exception as exc:
        message = f"WavLM feature extraction failed: {type(exc).__name__}: {exc}"
        (output_root / "features" / "wavlm").mkdir(parents=True, exist_ok=True)
        (output_root / "features" / "wavlm" / "wavlm_feature_report.md").write_text("# WavLM feature report\n\n" + message, encoding="utf-8")
        report.write_text("# WavLM control report\n\n" + message, encoding="utf-8")
        print(message)
        return 0
    features_all = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    subject_data, y_parts, valid_indices = {}, [], None
    for subject in SUBJECTS:
        with np.load(output_root / "word_level" / f"{subject}_word_level_acoustic_dataset.npz", allow_pickle=False) as data:
            y = np.asarray(data["Y_ecog"], dtype=np.float64)
            valid = data["valid_word_indices"].astype(np.int64)
            arrays = {key: data[key] for key in ("words", "onsets", "offsets", "channels", "window_names", "window_bounds", "valid_word_indices")}
        valid_indices = valid if valid_indices is None else valid_indices
        subject_data[subject] = {"Y_ecog": y, **arrays}
        y_parts.append(y)
    wavlm = np.asarray(features_all[valid_indices], dtype=np.float64)
    gpt2_all = np.load(output_root / "features" / "gpt2_layer24_word_mean_all5136.npy", mmap_mode="r", allow_pickle=False)
    gpt2 = np.asarray(gpt2_all[valid_indices], dtype=np.float64)
    y_joint = np.concatenate(y_parts, axis=2)
    subject_rows, fusion_predictions = [], {}
    for model_name, x in [("wavlm", wavlm), ("gpt2_wavlm", np.concatenate([gpt2, wavlm], axis=1))]:
        print(f"[{model_name}] X={x.shape}, Y={y_joint.shape}", flush=True)
        pred, _, _, _, _, warning_messages, library_warnings = ENCODING.run_encoding(x, y_joint)
        cursor = 0
        for subject, arrays in subject_data.items():
            nc = arrays["Y_ecog"].shape[2]
            subject_pred = pred[:, :, cursor:cursor + nc]
            subject_rows.append(summarize(subject, model_name, correlation_matrix(arrays["Y_ecog"], subject_pred)))
            if model_name == "gpt2_wavlm":
                fusion_predictions[subject] = np.asarray(subject_pred, dtype=np.float32)
            cursor += nc
        print(f"[{model_name}] warnings={len(warning_messages)} library={library_warnings}", flush=True)
    subject_summary = pd.DataFrame(subject_rows)
    subject_summary[subject_summary.model.eq("wavlm")].to_csv(analysis / "wavlm_encoding_subject_summary.csv", index=False)
    subject_summary[subject_summary.model.eq("gpt2_wavlm")].to_csv(analysis / "gpt2_wavlm_fusion_subject_summary.csv", index=False)
    subject_summary.to_csv(encoding_root / "wavlm_all_subject_results.csv", index=False)

    electrode = pd.read_csv(output_root / "analysis" / "electrode_level_gpt2_clap_delta.csv")
    high_rows = []
    for subject in SUBJECTS:
        context_path = output_root / "predictions" / f"{subject}_oof_predictions_clap_context1.0.npz"
        with np.load(context_path, allow_pickle=False) as data:
            y = np.asarray(data["Y_true"], dtype=np.float32)
            gpt2_pred = np.asarray(data["Y_pred_gpt2"], dtype=np.float32)
            clap_pred = np.asarray(data["Y_pred_gpt2_clap_context"], dtype=np.float32)
        pool, _ = DECOUPLED.select_pool(electrode[electrode.subject.eq(subject)], y.shape[2], .20)
        selection, test = DECOUPLED.split_pool(pool, DECOUPLED.subject_seed(20260617, subject, 20))
        selection_error = np.mean((y[:, :, selection] - gpt2_pred[:, :, selection]) ** 2, axis=(1, 2), dtype=np.float64)
        high, low, _, _ = DECOUPLED.high_low_masks(selection_error)
        clap_b = relative_benefit(y, gpt2_pred, clap_pred, test)
        wavlm_b = relative_benefit(y, gpt2_pred, fusion_predictions[subject], test)
        high_rows.append({"subject": subject, "clap_high_benefit": clap_b[high].mean(), "wavlm_high_benefit": wavlm_b[high].mean(), "clap_minus_wavlm_high": clap_b[high].mean() - wavlm_b[high].mean(), "clap_high_minus_low": clap_b[high].mean() - clap_b[low].mean(), "wavlm_high_minus_low": wavlm_b[high].mean() - wavlm_b[low].mean()})
        out = output_root / "predictions" / f"{subject}_oof_predictions_wavlm_control.npz"
        np.savez_compressed(out, Y_true=y, Y_pred_gpt2=gpt2_pred, Y_pred_gpt2_wavlm=fusion_predictions[subject], channels=subject_data[subject]["channels"], window_names=subject_data[subject]["window_names"], valid_word_indices=subject_data[subject]["valid_word_indices"])
    high_summary = pd.DataFrame(high_rows)
    high_summary.to_csv(analysis / "wavlm_high_error_control_summary.csv", index=False)

    baselines = {
        "acoustic": pd.Series({s: pd.read_csv(output_root / "encoding" / f"{s}_acoustic_encoding_results.csv").pearson_r.mean() for s in SUBJECTS}),
        "wav2vec2": pd.read_csv(output_root / "analysis" / "speech_only_audio_control" / "speech_only_audio_subject_results.csv").query("model == 'speech_audio_model'").set_index("subject").mean_r,
        "clap1": pd.Series({s: pd.read_csv(output_root / "encoding" / f"{s}_clap_audio_context1.0_encoding_results.csv").pearson_r.mean() for s in SUBJECTS}),
        "gpt2": pd.Series({s: pd.read_csv(output_root / "encoding" / f"{s}_gpt2_layer24_mean_encoding_results.csv").pearson_r.mean() for s in SUBJECTS}),
        "gpt2_clap1": pd.Series({s: pd.read_csv(output_root / "encoding" / f"{s}_gpt2_mean_plus_clap_audio_context1.0_encoding_results.csv").pearson_r.mean() for s in SUBJECTS}),
    }
    wavlm_values = subject_summary.query("model == 'wavlm'").set_index("subject").mean_r
    fusion_values = subject_summary.query("model == 'gpt2_wavlm'").set_index("subject").mean_r
    comparisons = [
        ("WavLM vs Acoustic", wavlm_values, baselines["acoustic"]),
        ("WavLM vs Wav2Vec2", wavlm_values, baselines["wav2vec2"]),
        ("WavLM vs CLAP1.0", wavlm_values, baselines["clap1"]),
        ("GPT-2+WavLM vs GPT-2", fusion_values, baselines["gpt2"]),
        ("GPT-2+CLAP1.0 vs GPT-2+WavLM", baselines["gpt2_clap1"], fusion_values),
        ("CLAP vs WavLM high-error benefit", high_summary.set_index("subject").clap_high_benefit, high_summary.set_index("subject").wavlm_high_benefit),
    ]
    stat_rows = []
    for name, a, b in comparisons:
        paired = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        delta = (paired.a - paired.b).to_numpy(dtype=float)
        t_p = float(stats.ttest_1samp(delta, 0).pvalue) if stats is not None else np.nan
        try:
            wilcoxon_p = float(stats.wilcoxon(delta).pvalue) if stats is not None else np.nan
        except ValueError:
            wilcoxon_p = np.nan
        stat_rows.append({"comparison": name, "mean_a": paired.a.mean(), "mean_b": paired.b.mean(), "mean_delta": delta.mean(), "positive_subjects": int((delta > 0).sum()), "n_subjects": len(delta), "paired_t_p": t_p, "wilcoxon_p": wilcoxon_p, "signflip_permutation_p": signflip(delta, args.n_perm)})
    comparison_stats = pd.DataFrame(stat_rows)
    comparison_stats["fdr_p"] = fdr_bh(comparison_stats.signflip_permutation_p.to_numpy(dtype=float))
    comparison_stats.to_csv(analysis / "wavlm_vs_clap_fusion_statistics.csv", index=False)
    feature_report = output_root / "features" / "wavlm" / "wavlm_feature_report.md"
    feature_report.write_text("\n".join(["# WavLM feature report", "", f"- Selected model: `{metadata.get('model_id')}`.", f"- Shape: `{list(features_all.shape)}`; finite: `{bool(np.isfinite(features_all).all())}`.", f"- Pooling: `{metadata.get('pooling')}`; device: `{metadata.get('device')}`.", "", "## Attempts", "", *[f"- {item}" for item in attempts], ""]), encoding="utf-8")
    report.write_text("\n".join(["# WavLM control report", "", f"- Selected model: `{metadata.get('model_id')}`.", f"- WavLM group mean r: `{wavlm_values.mean():.6f}`.", f"- GPT-2+WavLM group mean r: `{fusion_values.mean():.6f}`; delta over GPT-2 `{(fusion_values - baselines['gpt2']).mean():.6f}`.", f"- CLAP minus WavLM high-error benefit: `{high_summary.clap_minus_wavlm_high.mean():.6f}`.", "", "## Statistics", "", comparison_stats.to_markdown(index=False), "", "## Interpretation", "", "A stronger speech-only encoder did not reproduce the CLAP1.0 fusion benefit, suggesting that the tested complementarity is not explained by speech-only self-supervised features alone." if comparison_stats.query("comparison == 'GPT-2+WavLM vs GPT-2'").iloc[0].fdr_p >= .05 else "WavLM also provided complementary information, indicating that part of the CLAP1.0 effect may reflect stronger speech representations rather than audio-text alignment alone.", ""]), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    labels = ["Acoustic", "Wav2Vec2", "WavLM", "CLAP1.0", "GPT-2", "GPT-2+WavLM", "GPT-2+CLAP1.0"]
    values = [baselines["acoustic"].mean(), baselines["wav2vec2"].mean(), wavlm_values.mean(), baselines["clap1"].mean(), baselines["gpt2"].mean(), fusion_values.mean(), baselines["gpt2_clap1"].mean()]
    ax.bar(labels, values)
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("Group mean Pearson r")
    fig.savefig(analysis / "FigS_wavlm_control.png", dpi=180)
    plt.close(fig)
    print(comparison_stats.to_string(index=False))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise SystemExit(1)
