#!/usr/bin/env python3
"""Step 82: polish v16 figures and tables for journal-level presentation.

This script redraws Figure 1 and reformats Table 1 / Table 2 from existing
outputs only. It does not rerun experiments, extract features, add models,
modify raw data, overwrite old drafts, or submit anything.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import yaml


SCRIPT_VERSION = "82.0_polish_v16_figures_tables_2026-06-27"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "paths.yaml"

FIG1_MODELS = [
    ("GPT-2", "Transcript text", 0.033781, 0.000000, ""),
    ("WavLM", "Speech", 0.036511, 0.002730, "strongest speech representation"),
    ("GPT-2+WavLM", "Fusion", 0.041967, 0.008186, "highest fusion"),
    ("GPT-2+CLAP1.0", "Audio-text fusion", 0.037331, 0.003550, "smaller reliable complementarity"),
    ("GPT-2+fused CLAP", "Audio-text fusion", 0.036751, 0.002971, "smaller reliable complementarity"),
]

FORBIDDEN_PHRASES = [
    "strict pre-onset causal context",
    "high-error improvement alone was significant",
    "Llama3.1 is a stronger text baseline",
    "Llama3.1 outperforms GPT-2",
]


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not config.get("output_root"):
        raise ValueError("configs/paths.yaml missing output_root")
    return config


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def format_float(value: Any, digits: int = 4) -> str:
    try:
        if pd.isna(value):
            return ""
        return f"{float(value):.{digits}f}"
    except Exception:
        value = "" if value is None else str(value)
        return "" if value.lower() == "nan" else value


def format_p(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    match = re.search(r"([0-9]*\.?[0-9]+)", text)
    if not match:
        return text
    number = float(match.group(1))
    prefix = "FDR p" if "fdr" in text.lower() else "p"
    return f"{prefix} = {number:.4f}"


def draw_polished_figure1(output_dir: Path) -> tuple[Path, Path]:
    labels = [item[0] for item in FIG1_MODELS]
    values = [item[2] for item in FIG1_MODELS]
    deltas = [item[3] for item in FIG1_MODELS]
    y = list(range(len(labels)))

    colors = {
        "GPT-2": "#4C78A8",
        "WavLM": "#72B7B2",
        "GPT-2+WavLM": "#F58518",
        "GPT-2+CLAP1.0": "#9D755D",
        "GPT-2+fused CLAP": "#B279A2",
    }

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.axvline(0.033781, color="#4C78A8", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.text(0.0312, -0.55, "GPT-2 baseline", color="#4C78A8", fontsize=8)

    for yi, label, value, delta in zip(y, labels, values, deltas):
        ax.hlines(yi, 0, value, color="#D8D8D8", linewidth=5, zorder=1)
        ax.scatter(value, yi, s=110 if label == "GPT-2+WavLM" else 80, color=colors[label], edgecolor="black", linewidth=0.6, zorder=3)
        value_text = f"r = {value:.4f}"
        if delta > 0:
            value_text += f"  (+{delta:.4f})"
        ax.text(value + 0.0007, yi, value_text, va="center", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean encoding performance (Pearson r)")
    ax.set_title("Core v16 model comparison", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlim(0, 0.047)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.8)

    ax.annotate(
        "highest fusion",
        xy=(0.041967, 2),
        xytext=(0.0375, 2.65),
        arrowprops=dict(arrowstyle="->", color="#F58518", linewidth=1.0),
        color="#8A4B08",
        fontsize=8.5,
    )
    ax.annotate(
        "smaller audio-text complementarity",
        xy=(0.037331, 3),
        xytext=(0.0215, 3.78),
        arrowprops=dict(arrowstyle="->", color="#9D755D", linewidth=1.0),
        color="#6B4A3A",
        fontsize=8.5,
    )

    fig.tight_layout()
    png_path = output_dir / "Figure1_v16_core_model_comparison_polished.png"
    pdf_path = output_dir / "Figure1_v16_core_model_comparison_polished.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def make_table1(evidence_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(evidence_csv)
    rows = []
    for _, row in df.iterrows():
        evidence_id = str(row.get("evidence_id", ""))
        if evidence_id == "clap_family":
            rows.append(
                {
                    "Evidence": "GPT-2+CLAP1.0",
                    "Comparison": "GPT-2+CLAP1.0 vs GPT-2",
                    "Effect size": "0.0036",
                    "Positive subjects": "",
                    "p value": "",
                    "Role": "Secondary audio-text evidence",
                    "Safe interpretation": "CLAP1.0 showed smaller complementary evidence.",
                }
            )
            rows.append(
                {
                    "Evidence": "GPT-2+fused CLAP",
                    "Comparison": "GPT-2+fused CLAP vs GPT-2",
                    "Effect size": "0.0030",
                    "Positive subjects": "8/9",
                    "p value": "FDR p = 0.0179",
                    "Role": "Secondary audio-text evidence",
                    "Safe interpretation": "Fused CLAP showed smaller but reliable complementarity.",
                }
            )
            continue
        rows.append(
            {
                "Evidence": evidence_id,
                "Comparison": str(row.get("comparison", "")).replace("nan", ""),
                "Effect size": format_float(row.get("effect_size"), 4),
                "Positive subjects": "" if str(row.get("positive_subjects", "")).lower() == "nan" else str(row.get("positive_subjects", "")),
                "p value": format_p(row.get("p_value")),
                "Role": str(row.get("manuscript_role", "")).replace("nan", ""),
                "Safe interpretation": str(row.get("safe_claim", "")).replace("nan", ""),
            }
        )
    out = pd.DataFrame(rows)
    return out.fillna("").replace("nan", "", regex=False)


def make_table2(core_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(core_csv)
    desired = [
        "GPT-2",
        "WavLM",
        "GPT-2+WavLM",
        "GPT-2+CLAP1.0",
        "GPT-2+fused CLAP",
        "Wav2Vec2",
        "Acoustic",
        "CLIP-text",
    ]
    df["_order"] = df["model"].apply(lambda value: desired.index(value) if value in desired else 999)
    df = df[df["_order"] < 999].sort_values("_order")
    rows = []
    for _, row in df.iterrows():
        model = str(row["model"])
        rows.append(
            {
                "Model": model,
                "Family": str(row.get("model_family", "")).replace("nan", ""),
                "Mean r": format_float(row.get("group_mean_r"), 4),
                "Delta vs GPT-2": format_float(row.get("delta_over_GPT2"), 4),
                "Positive subjects": "" if str(row.get("positive_participants", "")).lower() == "nan" else str(row.get("positive_participants", "")),
                "p value": format_p(row.get("FDR_or_perm_p")),
            }
        )
    return pd.DataFrame(rows).fillna("").replace("nan", "", regex=False)


def dataframe_to_docx_word(df: pd.DataFrame, path: Path, title: str) -> None:
    import win32com.client as win32

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = None
    try:
        doc = word.Documents.Add()
        selection = word.Selection
        selection.Font.Name = "Times New Roman"
        selection.Font.Size = 11
        selection.Font.Bold = -1
        selection.TypeText(title)
        selection.TypeParagraph()
        selection.Font.Bold = 0

        table = doc.Tables.Add(selection.Range, len(df) + 1, len(df.columns))
        try:
            table.Style = "Table Grid"
        except Exception:
            pass
        table.AllowAutoFit = True
        for j, col in enumerate(df.columns, start=1):
            table.Cell(1, j).Range.Text = str(col)
            table.Cell(1, j).Range.Bold = True
        for i, (_, row) in enumerate(df.iterrows(), start=2):
            for j, col in enumerate(df.columns, start=1):
                table.Cell(i, j).Range.Text = str(row[col])
        table.Rows(1).HeadingFormat = True
        table.AutoFitBehavior(1)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc.SaveAs2(str(path), FileFormat=16)
    finally:
        if doc is not None:
            try:
                doc.Close(False)
            except Exception:
                pass
        try:
            word.Quit()
        except Exception:
            pass


def make_caption_text() -> str:
    return """
# v16 Polished Figure Caption Draft

## Figure 1. Core v16 model comparison

Mean word-level ECoG encoding performance for the primary transcript, speech, and fusion models. GPT-2 served as the transcript baseline. WavLM-large was the strongest speech representation and GPT-2+WavLM produced the highest fusion performance. CLAP1.0 and fused CLAP showed smaller but reliable audio-text complementarity.

## Figure 2. WavLM temporal shift control

The WavLM gain was strongest for locally aligned word-audio representations and weakened under temporal shifts, supporting local word-aligned speech/audio context.

## Figure 3. WavLM acoustic control

WavLM retained residual predictive value after controlling for GPT-2 plus low-level acoustic features.

## Figure 4. Responsive-electrode summary

Responsive-electrode analyses contextualized effect magnitude while preserving the all-electrode participant-level analysis as the conservative primary metric.

## Figure S1. Exploratory high-error / surprisal evidence

Exploratory high-minus-low analyses suggested larger WavLM benefit for GPT-2 high-error responses. High-error improvement alone was not significant.

## Figure S2. Llama3.1 layer4 + WavLM boundary check

WavLM also improved a supplementary Llama3.1 layer-4 transcript representation, but Llama3.1 remained below GPT-2 in the present pipeline.
"""


def make_table_caption_text() -> str:
    return """
# v16 Polished Table Caption Draft

## Table 1. Final v16 evidence summary

Curated summary of the core WavLM evidence, alignment and acoustic controls, responsive-electrode magnitude context, exploratory high-error results, and secondary audio-text evidence. Values are rounded for readability.

## Table 2. Core model comparison

Mean participant-level encoding performance for the main transcript, speech, audio-text, and fusion models. Deltas are expressed relative to GPT-2.
"""


def check_forbidden(text: str) -> list[str]:
    lower = text.lower()
    return [phrase for phrase in FORBIDDEN_PHRASES if phrase.lower() in lower]


def main() -> None:
    config = load_config()
    output_root = resolve_path(config["output_root"])

    input_fig_dir = output_root / "paper_ready" / "v16_publication_figures"
    evidence_csv = output_root / "analysis" / "v16_final_evidence_with_llama" / "v16_final_evidence_master_table.csv"
    core_csv = output_root / "analysis" / "v16_wavlm_reframe" / "Table_v16_core_model_comparison.csv"
    output_dir = output_root / "paper_ready" / "v16_polished_figures_tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    required = [
        input_fig_dir / "Figure2_v16_wavlm_temporal_shift.png",
        input_fig_dir / "Figure3_v16_wavlm_acoustic_control.png",
        input_fig_dir / "Figure4_v16_wavlm_responsive_electrodes.png",
        input_fig_dir / "Figure5_v16_exploratory_high_error_surprisal.png",
        evidence_csv,
        core_csv,
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing Step 82 inputs: " + "; ".join(str(path) for path in missing))

    fig_png, fig_pdf = draw_polished_figure1(output_dir)

    table1 = make_table1(evidence_csv)
    table2 = make_table2(core_csv)
    table1_csv = output_dir / "Table1_v16_final_evidence_summary_polished.csv"
    table2_csv = output_dir / "Table2_v16_core_model_comparison_polished.csv"
    table1_docx = output_dir / "Table1_v16_final_evidence_summary_polished.docx"
    table2_docx = output_dir / "Table2_v16_core_model_comparison_polished.docx"
    table1.to_csv(table1_csv, index=False, encoding="utf-8-sig")
    table2.to_csv(table2_csv, index=False, encoding="utf-8-sig")
    dataframe_to_docx_word(table1, table1_docx, "Table 1. Final v16 evidence summary")
    dataframe_to_docx_word(table2, table2_docx, "Table 2. Core model comparison")

    fig_caption = make_caption_text()
    table_caption = make_table_caption_text()
    write_text(output_dir / "v16_polished_figure_caption_draft.md", fig_caption)
    write_text(output_dir / "v16_polished_table_caption_draft.md", table_caption)

    combined_outputs = "\n".join(
        [
            table1.to_csv(index=False),
            table2.to_csv(index=False),
            fig_caption,
            table_caption,
        ]
    )
    forbidden = check_forbidden(combined_outputs)
    table_nan_cleared = "nan" not in combined_outputs.lower()
    table_clap_split_fixed = "GPT-2+CLAP1.0" in table1["Evidence"].tolist() and "GPT-2+fused CLAP" in table1["Evidence"].tolist()

    report = f"""
# v16 Figure/Table Polishing Report

- SCRIPT_VERSION: `{SCRIPT_VERSION}`
- Generated: `{datetime.now().astimezone().isoformat(timespec='seconds')}`
- Output directory: `{output_dir}`

## Figure 1

- Redrawn: `True`
- PNG: `{fig_png}`
- PDF: `{fig_pdf}`
- Style: horizontal lollipop / dot plot, white background, 600 dpi PNG, no crowded x-axis labels.

## Tables

- Table 1 nan cleared: `{table_nan_cleared}`
- Table 1 CLAP row split fixed: `{table_clap_split_fixed}`
- Table 2 nan cleared: `{table_nan_cleared}`
- Values rounded to 4 decimals and p values standardized.

## Other Figures

- Figure 2-4 were retained from existing publication-ready outputs.
- Figure 5 remains explicitly exploratory and is recommended for Supplementary placement.

## Safety

- Forbidden caption/table phrase count: `{len(forbidden)}`
- Forbidden phrases found: `{'; '.join(forbidden) if forbidden else 'None'}`
"""
    write_text(output_dir / "v16_figure_table_polishing_report.md", report)

    decision = f"""
# v16 Step 82 Decision

- SCRIPT_VERSION: `{SCRIPT_VERSION}`
- Generated: `{datetime.now().astimezone().isoformat(timespec='seconds')}`
- Output directory: `{output_dir}`
- Figure 1 redrawn: `True`
- Table nan cleared: `{table_nan_cleared}`
- Table CLAP row split fixed: `{table_clap_split_fixed}`
- Forbidden phrase count: `{len(forbidden)}`
- Can enter formal manuscript polishing? **{'YES' if table_nan_cleared and table_clap_split_fixed and not forbidden else 'NO'}**

## Decision

**{'READY_FOR_FORMAL_MANUSCRIPT_POLISHING' if table_nan_cleared and table_clap_split_fixed and not forbidden else 'FIX_POLISHED_FIGURES_TABLES'}**
"""
    write_text(output_dir / "v16_step82_decision.md", decision)

    generated = [
        fig_png,
        fig_pdf,
        table1_csv,
        table1_docx,
        table2_csv,
        table2_docx,
        output_dir / "v16_polished_figure_caption_draft.md",
        output_dir / "v16_polished_table_caption_draft.md",
        output_dir / "v16_figure_table_polishing_report.md",
        output_dir / "v16_step82_decision.md",
    ]

    print("=== Step 82 complete ===")
    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Output directory: {output_dir}")
    print("Generated files:")
    for path in generated:
        print(f"- {path}")
    print("Figure 1 redrawn: True")
    print(f"Table nan cleared: {table_nan_cleared}")
    print(f"Table CLAP row split fixed: {table_clap_split_fixed}")
    print(f"Forbidden phrase count: {len(forbidden)}")
    print(f"Can enter formal manuscript polishing: {'YES' if table_nan_cleared and table_clap_split_fixed and not forbidden else 'NO'}")


if __name__ == "__main__":
    main()
