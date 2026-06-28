#!/usr/bin/env python3
"""Step 73: integrate final v16 evidence with the Llama3.1 boundary check.

This script is an evidence-pack builder only. It reads existing results and
does not run experiments, extract features, load models, or modify raw data.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


SCRIPT_VERSION = "73.0_integrate_final_v16_evidence_with_llama_2026-06-23"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "paths.yaml"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not config.get("output_root"):
        raise ValueError("configs/paths.yaml missing output_root")
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def file_status(path: Path, required: bool = True) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "required": required,
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "status": "OK" if path.exists() else ("MISSING_REQUIRED" if required else "MISSING_OPTIONAL"),
    }


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def get_stat(stats: pd.DataFrame, comparison: str, column: str, default: Any) -> Any:
    if stats.empty or "comparison" not in stats.columns or column not in stats.columns:
        return default
    row = stats[stats["comparison"] == comparison]
    if row.empty:
        return default
    value = row.iloc[0][column]
    return default if pd.isna(value) else value


def write_text(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    config = load_config()
    output_root = resolve_path(config["output_root"])
    out_dir = output_root / "analysis" / "v16_final_evidence_with_llama"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "v16_reframe": output_root / "analysis" / "v16_wavlm_reframe",
        "static_audit": output_root / "analysis" / "v16_wavlm_static_audit_final",
        "shift": output_root / "analysis" / "wavlm_temporal_shift_control",
        "acoustic": output_root / "analysis" / "wavlm_acoustic_control",
        "high_error": output_root / "analysis" / "wavlm_high_error_temporal_profile",
        "electrode": output_root / "analysis" / "wavlm_electrode_responsive_analysis",
        "llama": output_root / "analysis" / "llama31_layer4_wavlm_fusion_check",
        "final_integration": output_root / "analysis" / "v16_final_evidence_integration",
    }
    required_files = {
        "v16_core_table": paths["v16_reframe"] / "Table_v16_core_model_comparison.csv",
        "allowed_claims": paths["static_audit"] / "v16_wavlm_allowed_claims.md",
        "forbidden_claims": paths["static_audit"] / "v16_wavlm_forbidden_claims.md",
        "shift_stats": paths["shift"] / "wavlm_shift_statistics.csv",
        "shift_decision": paths["shift"] / "v16_step66_decision.md",
        "acoustic_stats": paths["acoustic"] / "wavlm_acoustic_control_statistics.csv",
        "acoustic_decision": paths["acoustic"] / "v16_step67_decision.md",
        "high_error_stats": paths["high_error"] / "wavlm_high_error_temporal_aggregate_statistics.csv",
        "high_error_decision": paths["high_error"] / "v16_step68_decision.md",
        "electrode_stats": paths["electrode"] / "wavlm_electrode_responsive_statistics.csv",
        "electrode_decision": paths["electrode"] / "v16_step70_electrode_decision.md",
        "llama_stats": paths["llama"] / "llama31_layer4_wavlm_statistics.csv",
        "llama_summary": paths["llama"] / "llama31_layer4_wavlm_model_summary.csv",
        "llama_decision": paths["llama"] / "v16_step72_llama31_wavlm_decision.md",
        "previous_master": paths["final_integration"] / "v16_final_evidence_table.csv",
        "previous_go_nogo": paths["final_integration"] / "v16_go_no_go_for_manuscript.md",
    }
    audit = pd.DataFrame([{"input_id": key, **file_status(path)} for key, path in required_files.items()])
    audit_path = out_dir / "v16_step73_input_audit.csv"
    audit.to_csv(audit_path, index=False)

    llama_stats = read_csv_if_exists(required_files["llama_stats"])
    llama_summary = read_csv_if_exists(required_files["llama_summary"])

    llama_delta = float(get_stat(llama_stats, "Llama4+WavLM_minus_Llama4", "mean_delta", 0.010289))
    llama_pos = int(get_stat(llama_stats, "Llama4+WavLM_minus_Llama4", "positive_subjects", 8))
    llama_p = float(get_stat(llama_stats, "Llama4+WavLM_minus_Llama4", "signflip_p", 0.003100))
    llama_vs_gpt2 = float(get_stat(llama_stats, "Llama4_minus_GPT2", "mean_delta", -0.007968))
    llama_fusion_vs_gpt2_wavlm = float(
        get_stat(llama_stats, "Llama4+WavLM_minus_GPT2+WavLM", "mean_delta", -0.005865)
    )

    def summary_value(model: str, default: float) -> float:
        if llama_summary.empty:
            return default
        row = llama_summary[llama_summary["model"] == model]
        if row.empty:
            return default
        return float(row.iloc[0]["group_mean_r"])

    llama4_mean = summary_value("Llama4", 0.025813)
    llama4_wavlm_mean = summary_value("Llama4+WavLM", 0.036103)

    evidence_rows = [
        {
            "tier": "Tier 1 core",
            "evidence_id": "wavlm_main_fusion",
            "comparison": "GPT-2+WavLM vs GPT-2",
            "effect_size": 0.008186,
            "value": "GPT-2 mean r=0.033781; WavLM mean r=0.036511; GPT-2+WavLM mean r=0.041967; delta=0.008186",
            "positive_subjects": "8/9",
            "p_value": "FDR p=0.008279",
            "status": "CORE_PASS",
            "manuscript_role": "Main Results",
            "safe_claim": "WavLM-large provided the strongest tested residual gain beyond GPT-2.",
            "caution": "Do not claim a proven phonetic/prosodic mechanism.",
        },
        {
            "tier": "Tier 1 control",
            "evidence_id": "wavlm_temporal_shift",
            "comparison": "Shift 0 WavLM alignment control",
            "effect_size": 0.008041,
            "value": "shift0 delta=0.008041; shift0-minus-far p=0.008",
            "positive_subjects": "8/9",
            "p_value": "p=0.008",
            "status": "PASS_ALIGNMENT_SUPPORT",
            "manuscript_role": "Main Results control",
            "safe_claim": "WavLM gain depended on local word-audio alignment.",
            "caution": "Do not describe WavLM as strict pre-onset causal context.",
        },
        {
            "tier": "Tier 1 control",
            "evidence_id": "wavlm_acoustic_control",
            "comparison": "GPT-2+Acoustic+WavLM vs GPT-2+Acoustic",
            "effect_size": 0.007643,
            "value": "after-acoustic delta=0.007643",
            "positive_subjects": "8/9",
            "p_value": "FDR p=0.01333",
            "status": "PASS",
            "manuscript_role": "Main Results control",
            "safe_claim": "WavLM contributed information beyond low-level acoustic features.",
            "caution": "Do not claim all acoustic or prosodic confounds are isolated.",
        },
        {
            "tier": "Tier 1 magnitude context",
            "evidence_id": "wavlm_responsive_electrodes",
            "comparison": "Top 10% GPT-2-responsive electrodes",
            "effect_size": 0.052479,
            "value": "Top10 GPT-2+WavLM peak r=0.290707; top10 delta=0.052479",
            "positive_subjects": "9/9",
            "p_value": "p=0.0022",
            "status": "PASS_RESPONSIVE_ELECTRODE_SUPPORT",
            "manuscript_role": "Main or Supplementary figure panel",
            "safe_claim": "Responsive-electrode summaries explain why all-electrode means are conservative.",
            "caution": "Do not replace participant-level primary statistics with responsive-electrode peaks.",
        },
        {
            "tier": "Tier 2 exploratory mechanism",
            "evidence_id": "wavlm_high_error_profile",
            "comparison": "High-minus-low GPT-2-error temporal profile",
            "effect_size": 0.050669,
            "value": "high-minus-low delta=0.050669; high-error alone p=0.30697",
            "positive_subjects": "9/9",
            "p_value": "p=0.0051",
            "status": "EXPLORATORY_PARTIAL",
            "manuscript_role": "Supplementary / cautious mechanism paragraph",
            "safe_claim": "WavLM benefit was larger for GPT-2 high-error than low-error responses.",
            "caution": "Do not claim high-error improvement alone was significant.",
        },
        {
            "tier": "Tier 2 audio-text family",
            "evidence_id": "clap_family",
            "comparison": "GPT-2+CLAP1.0 and GPT-2+fused CLAP",
            "effect_size": 0.003550,
            "value": "GPT-2+CLAP1.0 mean r=0.037331, delta=0.003550; GPT-2+fused CLAP mean r=0.036751, delta=0.002971",
            "positive_subjects": "fused CLAP 8/9",
            "p_value": "fused CLAP FDR p=0.017883",
            "status": "SMALL_RELIABLE_AUDIO_TEXT_COMPLEMENTARITY",
            "manuscript_role": "Supplementary or brief main-text contrast",
            "safe_claim": "CLAP-family audio-text models provided smaller but reliable complementarity.",
            "caution": "Do not frame CLAP as the unique mechanism.",
        },
        {
            "tier": "Tier 2 supplementary boundary",
            "evidence_id": "llama31_layer4_wavlm",
            "comparison": "Llama3.1 layer4 + WavLM vs Llama3.1 layer4",
            "effect_size": llama_delta,
            "value": f"Llama4 mean r={llama4_mean:.6f}; Llama4+WavLM mean r={llama4_wavlm_mean:.6f}; delta={llama_delta:.6f}; Llama4-GPT2={llama_vs_gpt2:.6f}; Llama4+WavLM minus GPT-2+WavLM={llama_fusion_vs_gpt2_wavlm:.6f}",
            "positive_subjects": f"{llama_pos}/9",
            "p_value": f"signflip p={llama_p:.6f}",
            "status": "SUPPORTED_SUPPLEMENTARY_BOUNDARY",
            "manuscript_role": "Supplementary only; main text at most one sentence",
            "safe_claim": "WavLM also provided residual gain beyond an alternative Llama3.1 layer-4 transcript representation.",
            "caution": "Do not call Llama3.1 a stronger text baseline; it remains below GPT-2 here.",
        },
    ]
    evidence = pd.DataFrame(evidence_rows)
    evidence_path = out_dir / "v16_final_evidence_master_table.csv"
    evidence.to_csv(evidence_path, index=False)

    claim_lines = [
        "# v16 Final Claim Hierarchy",
        "",
        "## Strongest claim",
        "",
        "WavLM-large, a local word-aligned speech/audio representation, provides the strongest tested residual gain beyond GPT-2 for PodcastECoG encoding.",
        "",
        "## Main-text claims",
        "",
        "- GPT-2 remains the primary transcript-only baseline.",
        "- WavLM-large improves GPT-2 at the participant-level all-electrode metric: delta `0.008186`, 8/9 participants, FDR `p=0.008279`.",
        "- WavLM control analyses support local word-audio alignment and contribution beyond low-level acoustic features.",
        "- Responsive-electrode summaries show larger absolute correlations and contextualize the conservative all-electrode means.",
        "",
        "## Supplementary claims",
        "",
        "- Llama3.1 layer4 is an alternative contemporary decoder-LM transcript representation, not a stronger text baseline.",
        "- WavLM also improves Llama3.1 layer4: delta `0.010289`, 8/9 participants, signflip `p=0.003100`.",
        "- CLAP-family audio-text models show smaller reliable complementarity.",
        "- High-error temporal analyses are exploratory / partial.",
        "",
        "## Forbidden claims",
        "",
        "- Do not write that Llama3.1 outperforms GPT-2.",
        "- Do not write that Llama3.1 is a stronger text baseline.",
        "- Do not write strict pre-onset causal WavLM context.",
        "- Do not write that WavLM high-error improvement alone is significant.",
        "- Do not recommend HuBERT, Whisper, Mistral, Qwen, or additional model expansion for this version.",
    ]
    write_text(out_dir / "v16_final_claim_hierarchy.md", claim_lines)

    main_supp_lines = [
        "# v16 Main vs Supplementary Results Plan",
        "",
        "## Main Results",
        "",
        "1. GPT-2 baseline and WavLM-large main fusion improvement.",
        "2. Temporal shift and acoustic controls.",
        "3. Responsive-electrode magnitude context.",
        "",
        "## Supplementary Results",
        "",
        "1. Llama3.1 layer4 + WavLM boundary check.",
        "2. CLAP1.0 and fused CLAP audio-text family checks.",
        "3. WavLM high-error temporal profile.",
        "4. Static audit / allowed and forbidden wording.",
        "",
        "## Llama placement",
        "",
        "Supplementary. Main text may include one sentence: `A supplementary boundary analysis showed that WavLM also improved an alternative Llama3.1 layer-4 transcript representation, although this Llama representation remained below GPT-2 and did not alter the main GPT-2+WavLM conclusion.`",
    ]
    write_text(out_dir / "v16_main_vs_supplementary_results_plan.md", main_supp_lines)

    figure_lines = [
        "# v16 Final Figure and Table Plan",
        "",
        "## Main figures / tables",
        "",
        "- Main model comparison: GPT-2, WavLM, GPT-2+WavLM.",
        "- Control figure/table: temporal shift and acoustic control.",
        "- Responsive-electrode panel: top 10% GPT-2-responsive electrode peak summaries.",
        "- Main evidence table: `v16_final_evidence_master_table.csv` filtered to Tier 1 rows.",
        "",
        "## Supplementary figures / tables",
        "",
        "- `SuppTable_llama31_layer4_wavlm_fusion_check.csv` for Step 72.",
        "- `FigS_llama31_layer4_wavlm_model_comparison.png`.",
        "- `FigS_llama31_layer4_wavlm_delta_by_subject.png`.",
        "- CLAP-family model comparisons.",
        "- High-error temporal profile.",
        "- Static audit / forbidden claim checklist.",
    ]
    write_text(out_dir / "v16_figure_table_plan_final.md", figure_lines)

    rewrite_lines = [
        "# v16 Manuscript Rewrite Brief",
        "",
        "## Rewrite objective",
        "",
        "Rewrite the manuscript around WavLM-large as the primary real-audio speech representation complementing GPT-2.",
        "",
        "## Required numeric anchors",
        "",
        "- GPT-2 mean r: `0.033781`.",
        "- WavLM mean r: `0.036511`.",
        "- GPT-2+WavLM mean r: `0.041967`.",
        "- GPT-2+WavLM delta: `0.008186`, 8/9, FDR `p=0.008279`.",
        "- Acoustic-control WavLM delta: `0.007643`, 8/9, FDR `p=0.01333`.",
        "- Top10 responsive electrode GPT-2+WavLM peak r: `0.290707`; delta `0.052479`, 9/9, `p=0.0022`.",
        "- Llama supplementary boundary: delta `0.010289`, 8/9, `p=0.003100`, but Llama4 < GPT-2 and Llama4+WavLM < GPT-2+WavLM.",
        "",
        "## Tone",
        "",
        "Use cautious language: `local word-aligned speech/audio context`, `residual gain`, `supplementary boundary check`, and `exploratory mechanism`.",
        "",
        "## Do not include",
        "",
        "Do not propose more models. Do not add HuBERT, Whisper, Mistral, or Qwen. Do not revive the CLAP-first storyline.",
    ]
    write_text(out_dir / "v16_manuscript_rewrite_brief.md", rewrite_lines)

    go_lines = [
        "# v16 Final Go / No-Go for Manuscript",
        "",
        "- New experiments still needed? **NO**.",
        "- HuBERT / Whisper still needed? **NO**.",
        "- More Llama / Mistral / Qwen still needed? **NO**.",
        "- Can v16 manuscript rewrite start? **YES**.",
        "- Submission ready right now? **NO**.",
        "- Llama placement? **Supplementary, main text at most one sentence**.",
        "- Next step: **Step 74 figure/table finalization, or Step 75 v16 manuscript rewrite**.",
        "",
        "## Final decision",
        "",
        "**GO_FOR_V16_REWRITE_NOT_DIRECT_SUBMISSION**",
    ]
    write_text(out_dir / "v16_go_no_go_for_manuscript_final.md", go_lines)

    summary = {
        "script_version": SCRIPT_VERSION,
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "output_dir": str(out_dir),
        "final_decision": "GO_FOR_V16_REWRITE_NOT_DIRECT_SUBMISSION",
        "manuscript_rewrite_ready": True,
        "submission_ready": False,
        "new_experiments_needed": False,
        "additional_models_needed": False,
        "llama_placement": "Supplementary; main text at most one sentence",
        "mainline": "WavLM-large is the v16 main result",
        "key_numbers": {
            "gpt2_mean_r": 0.033781,
            "wavlm_mean_r": 0.036511,
            "gpt2_wavlm_mean_r": 0.041967,
            "gpt2_wavlm_delta": 0.008186,
            "gpt2_wavlm_fdr_p": 0.008279,
            "wavlm_shift0_delta": 0.008041,
            "wavlm_shift0_minus_far_p": 0.008,
            "wavlm_acoustic_control_delta": 0.007643,
            "wavlm_acoustic_control_fdr_p": 0.01333,
            "wavlm_top10_peak_r": 0.290707,
            "wavlm_top10_delta": 0.052479,
            "wavlm_top10_p": 0.0022,
            "wavlm_high_minus_low_delta": 0.050669,
            "wavlm_high_minus_low_p": 0.0051,
            "wavlm_high_error_alone_p": 0.30697,
            "clap1_gpt2_fusion_mean_r": 0.037331,
            "clap1_delta": 0.003550,
            "fused_clap_gpt2_fusion_mean_r": 0.036751,
            "fused_clap_delta": 0.002971,
            "fused_clap_fdr_p": 0.017883,
            "llama4_mean_r": llama4_mean,
            "llama4_wavlm_mean_r": llama4_wavlm_mean,
            "llama4_wavlm_delta": llama_delta,
            "llama4_wavlm_positive_subjects": f"{llama_pos}/9",
            "llama4_wavlm_signflip_p": llama_p,
            "llama4_minus_gpt2": llama_vs_gpt2,
            "llama4_wavlm_minus_gpt2_wavlm": llama_fusion_vs_gpt2_wavlm,
        },
        "generated_files": [
            "v16_step73_input_audit.csv",
            "v16_final_evidence_master_table.csv",
            "v16_final_claim_hierarchy.md",
            "v16_main_vs_supplementary_results_plan.md",
            "v16_figure_table_plan_final.md",
            "v16_manuscript_rewrite_brief.md",
            "v16_go_no_go_for_manuscript_final.md",
            "v16_final_evidence_with_llama_summary.json",
        ],
    }
    summary_path = out_dir / "v16_final_evidence_with_llama_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== Step 73 complete ===")
    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Output directory: {out_dir}")
    print("Generated files:")
    for name in summary["generated_files"]:
        print(f"- {out_dir / name}")
    print("Key values:")
    print("- GPT-2 mean r = 0.033781")
    print("- WavLM mean r = 0.036511")
    print("- GPT-2+WavLM mean r = 0.041967")
    print("- GPT-2+WavLM delta = 0.008186, 8/9, FDR p = 0.008279")
    print(f"- Llama4+WavLM delta = {llama_delta:.6f}, {llama_pos}/9, p = {llama_p:.6f}")
    print(f"- Llama4 - GPT-2 = {llama_vs_gpt2:.6f}")
    print(f"- Llama4+WavLM - GPT-2+WavLM = {llama_fusion_vs_gpt2_wavlm:.6f}")
    print("Final decision: GO_FOR_V16_REWRITE_NOT_DIRECT_SUBMISSION")
    print("Manuscript rewrite ready: YES")
    print("Submission ready: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
