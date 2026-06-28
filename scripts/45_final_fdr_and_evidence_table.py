#!/usr/bin/env python3
"""Build the final FDR-corrected manuscript evidence table."""

from __future__ import annotations

import argparse
import math
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

try:
    from scipy import stats
except ImportError:
    stats = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def fdr_bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1)
    return out


def paired_summary(a: pd.Series, b: pd.Series) -> tuple[float, int, int, float]:
    frame = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    delta = (frame.a - frame.b).to_numpy(dtype=float)
    p = float(stats.ttest_1samp(delta, 0).pvalue) if stats is not None else np.nan
    return float(delta.mean()), int((delta > 0).sum()), len(delta), p


def main() -> int:
    args = parse_args()
    with resolve(args.config).open("r", encoding="utf-8") as handle:
        output_root = resolve((yaml.safe_load(handle) or {})["output_root"])
    analysis = output_root / "analysis" / "final_evidence_table"
    paper = output_root / "paper_ready" / "tables"
    analysis.mkdir(parents=True, exist_ok=True)
    paper.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    core = pd.read_csv(output_root / "analysis" / "core_subject_statistics" / "core_subject_level_statistics.csv")
    core_map = {
        "GPT-2 vs Acoustic": ("E01", "baseline", "main_text", "GPT-2 is a stable stronger semantic baseline than acoustic features."),
        "CLAP1.0 vs Acoustic": ("E02", "baseline", "supplementary", "CLAP1.0 captures more ECoG variance than handcrafted acoustic features."),
        "GPT-2+CLAP1.0 vs GPT-2": ("E03", "fusion", "main_text", "Aligned CLAP1.0 provides a modest subject-consistent increment over GPT-2."),
        "GPT-2+Acoustic+CLAP1.0 vs GPT-2+Acoustic": ("E04", "acoustic_control", "main_text", "CLAP1.0 retains incremental value after acoustic control."),
        "CLAP1.0 fusion vs Random512": ("E05", "dimension_control", "supplementary", "Random added dimensions do not reproduce aligned CLAP fusion."),
        "CLAP1.0 fusion vs ShuffledCLAP1.0": ("E06", "alignment_control", "main_figure", "Destroying word-audio alignment removes the CLAP fusion advantage."),
    }
    for comparison, (eid, family, location, interpretation) in core_map.items():
        item = core[core.comparison.eq(comparison)].iloc[0]
        rows.append({"evidence_id": eid, "analysis_family": family, "comparison": comparison, "effect_size": item.mean_delta, "positive_subjects": item.positive_subjects, "n_subjects": item.n_subjects, "raw_p": item.paired_t_p, "evidence_role": "primary" if location != "supplementary" else "control", "recommended_location": location, "interpretation": interpretation})

    shift_subject = pd.read_csv(output_root / "analysis" / "clap_temporal_shift_control" / "shift_delta_results.csv")
    shift_pivot = shift_subject.pivot(index="subject", columns="shift_words", values="delta_mean_r")
    aligned = shift_pivot[0]
    rows.append({"evidence_id": "E07", "analysis_family": "temporal_alignment", "comparison": "Shift 0 aligned CLAP effect", "effect_size": aligned.mean(), "positive_subjects": int((aligned > 0).sum()), "n_subjects": len(aligned), "raw_p": float(stats.ttest_1samp(aligned, 0).pvalue), "evidence_role": "mechanism", "recommended_location": "main_figure", "interpretation": "Aligned CLAP produces a positive increment over GPT-2."})
    far = shift_pivot[[-20, -10, 10, 20]].mean(axis=1)
    rows.append({"evidence_id": "E08", "analysis_family": "temporal_alignment", "comparison": "Aligned shift 0 vs mean shifts +/-10 and +/-20", "effect_size": float((aligned - far).mean()), "positive_subjects": int(((aligned - far) > 0).sum()), "n_subjects": len(aligned), "raw_p": float(stats.ttest_1samp(aligned - far, 0).pvalue), "evidence_role": "mechanism_control", "recommended_location": "main_figure", "interpretation": "Far temporal misalignment markedly reduces the CLAP contribution."})

    speech_subject = pd.read_csv(output_root / "analysis" / "speech_only_audio_control" / "speech_only_audio_subject_results.csv")
    wav_fusion = speech_subject[speech_subject.model.eq("gpt2_speech_audio_model")].set_index("subject").mean_r
    gpt2 = pd.Series({s: pd.read_csv(output_root / "encoding" / f"{s}_gpt2_layer24_mean_encoding_results.csv").pearson_r.mean() for s in wav_fusion.index})
    clap_fusion = pd.Series({s: pd.read_csv(output_root / "encoding" / f"{s}_gpt2_mean_plus_clap_audio_context1.0_encoding_results.csv").pearson_r.mean() for s in wav_fusion.index})
    effect, pos, n, p = paired_summary(wav_fusion, gpt2)
    rows.append({"evidence_id": "E09", "analysis_family": "speech_encoder_control", "comparison": "GPT-2+Wav2Vec2 vs GPT-2", "effect_size": effect, "positive_subjects": pos, "n_subjects": n, "raw_p": p, "evidence_role": "negative_control", "recommended_location": "supplementary", "interpretation": "Generic speech features do not provide a reliable GPT-2 increment."})
    effect, pos, n, p = paired_summary(clap_fusion, wav_fusion)
    rows.append({"evidence_id": "E10", "analysis_family": "speech_encoder_control", "comparison": "GPT-2+CLAP1.0 vs GPT-2+Wav2Vec2", "effect_size": effect, "positive_subjects": pos, "n_subjects": n, "raw_p": p, "evidence_role": "representation_control", "recommended_location": "main_text", "interpretation": "Audio-text aligned CLAP fusion exceeds the generic speech-encoder fusion."})

    norm = core[core.comparison.str.startswith("Normalized high-error")]
    for eid, metric in zip(("E11", "E12", "E13"), ("raw", "relative", "subject_z")):
        item = norm[norm.metric.eq(metric)].iloc[0]
        raw_p = item.existing_permutation_p if np.isfinite(item.existing_permutation_p) else item.paired_t_p
        rows.append({"evidence_id": eid, "analysis_family": "normalized_high_error", "comparison": f"Normalized high-error {metric}", "effect_size": item.mean_delta, "positive_subjects": item.positive_subjects, "n_subjects": item.n_subjects, "raw_p": raw_p, "evidence_role": "mechanism", "recommended_location": "main_text" if metric == "subject_z" else "supplementary", "interpretation": "CLAP preferentially benefits GPT-2 high-error words after normalization."})

    window = pd.read_csv(output_root / "analysis" / "high_error_temporal_window" / "high_error_temporal_window_statistics.csv")
    high_low = window[window.condition.eq("high_vs_low_clap_difference")]
    strongest = high_low.loc[high_low.mean_delta.idxmax()]
    rows.append({"evidence_id": "E14", "analysis_family": "high_error_timing", "comparison": f"Strongest high-error temporal window ({strongest.window_label})", "effect_size": strongest.mean_delta, "positive_subjects": strongest.positive_subjects, "n_subjects": strongest.n_subjects, "raw_p": strongest.signflip_permutation_p, "evidence_role": "mechanism_timing", "recommended_location": "supplementary" if strongest.fdr_p >= .05 else "main_text", "interpretation": "Timing analysis localizes the high-error mechanism when it survives FDR."})

    wav_high = pd.read_csv(output_root / "analysis" / "wav2vec2_high_error_control" / "wav2vec2_high_error_subject_results.csv")
    comparison = wav_high[wav_high.condition.eq("clap_minus_wav2vec2_high_error")].groupby("subject").delta.mean()
    rows.append({"evidence_id": "E15", "analysis_family": "high_error_speech_control", "comparison": "CLAP vs Wav2Vec2 high-error benefit", "effect_size": comparison.mean(), "positive_subjects": int((comparison > 0).sum()), "n_subjects": len(comparison), "raw_p": float(stats.ttest_1samp(comparison, 0).pvalue), "evidence_role": "mechanism_control", "recommended_location": "main_text", "interpretation": "CLAP high-error benefit exceeds the generic speech-encoder benefit if FDR-supported."})

    evidence = pd.DataFrame(rows)
    evidence["fdr_p"] = fdr_bh(evidence.raw_p.to_numpy(dtype=float))
    evidence = evidence[["evidence_id", "analysis_family", "comparison", "effect_size", "positive_subjects", "n_subjects", "raw_p", "fdr_p", "evidence_role", "recommended_location", "interpretation"]]
    evidence.to_csv(analysis / "final_evidence_table.csv", index=False)
    evidence.to_csv(paper / "Table_final_evidence_summary.csv", index=False)
    supported = evidence[evidence.fdr_p < .05]
    report = analysis / "final_evidence_table_report.md"
    report.write_text("\n".join(["# Final evidence table", "", f"- FDR-supported evidence rows: `{len(supported)}/{len(evidence)}`.", f"- Main-text/main-figure supported rows: `{supported[supported.recommended_location.isin(['main_text','main_figure'])].evidence_id.tolist()}`.", "- FDR correction is applied across the selected final evidence set, not across every exploratory statistic generated in the project.", "", evidence.to_markdown(index=False), ""]), encoding="utf-8")
    print(evidence.to_string(index=False))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        raise SystemExit(1)
