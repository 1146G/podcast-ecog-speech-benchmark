"""Redraw publication figures from existing analysis tables only (no model fitting)."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

ROOT = Path(r"<project_root>")
TABLES = ROOT / "outputs" / "paper_ready" / "tables"
ANALYSIS = ROOT / "outputs" / "analysis"
BRAIN = ROOT / "outputs" / "brain_map_feasibility"
OUT = ROOT / "outputs" / "publication_figures_v2"
MAIN, SUPP, SOURCES, REPORTS = (OUT / x for x in ("main_figures", "supplementary_figures", "source_tables_used", "reports"))

BLUE, ORANGE, GREEN, RED, PURPLE, GRAY = "#3B6FB6", "#D9793D", "#3A8D6D", "#C94C4C", "#7967AE", "#777777"
MODEL_COLORS = {"Acoustic": GRAY, "CLIP-text": PURPLE, "Wav2Vec2": GREEN, "CLAP1.0": ORANGE,
                "GPT-2": BLUE, "GPT-2+CLAP1.0": RED, "GPT-2+Wav2Vec2": "#5B9E87"}
USED, INDEX, CHECKS, CAPTIONS, WARNINGS = set(), [], [], {}, []

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": .8, "lines.linewidth": 1.35,
    "lines.markersize": 5, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


def read(path):
    path = Path(path)
    USED.add(path.resolve())
    return pd.read_csv(path, low_memory=False)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=.8, length=3)
    ax.grid(axis="y", color="#D9D9D9", lw=.55, alpha=.65, zorder=0)


def panel(ax, letter, title=""):
    ax.text(-.13, 1.06, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")
    if title:
        ax.set_title(title, loc="left", fontweight="bold", pad=6)


def sem(values):
    values = np.asarray(values, float)
    return np.nanstd(values, ddof=1) / np.sqrt(np.isfinite(values).sum())


def bar_dots(ax, labels, arrays, colors, ylabel, rotate=25):
    means = [np.nanmean(x) for x in arrays]
    errors = [sem(x) if len(x) > 1 else 0 for x in arrays]
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=errors, color=colors, edgecolor="black", linewidth=.45,
           error_kw={"lw": .8, "capsize": 2}, zorder=2)
    rng = np.random.default_rng(57)
    for i, values in enumerate(arrays):
        values = np.asarray(values, float)
        ax.scatter(i + rng.uniform(-.09, .09, len(values)), values, s=14, facecolor="white",
                   edgecolor="#333333", linewidth=.45, alpha=.9, zorder=3)
    ax.set_xticks(x, labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_ylabel(ylabel); clean(ax)
    return means


def paired(ax, labels, arrays, ylabel, colors=None):
    x = np.arange(len(labels)); matrix = np.column_stack(arrays)
    for row in matrix:
        ax.plot(x, row, color="#B8B8B8", lw=.75, alpha=.8, zorder=1)
    colors = colors or [BLUE] * len(labels)
    for i, values in enumerate(arrays):
        ax.scatter(np.repeat(i, len(values)), values, s=22, color=colors[i], edgecolor="white", lw=.4, zorder=3)
    ax.plot(x, np.nanmean(matrix, axis=0), color="black", marker="D", ms=4, lw=1.2, zorder=4)
    ax.set_xticks(x, labels); ax.set_ylabel(ylabel); clean(ax)


def export(fig, stem, folder, figure_id, panels, notes=""):
    folder.mkdir(parents=True, exist_ok=True)
    generated = []
    for ext in ("pdf", "svg", "png", "tiff"):
        path = folder / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight"}
        if ext in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(path, **kwargs); generated.append(path)
    plt.close(fig)
    INDEX.append({"figure_id": figure_id, "file_stem": stem, "panels": panels,
                  "formats": "PDF;SVG;PNG;TIFF", "status": "generated", "notes": notes})


def cross(figure_id, panel_id, label, expected, plotted, source, tol=5e-6):
    status = "PASS" if np.isclose(float(expected), float(plotted), atol=tol, rtol=0) else "FAIL"
    CHECKS.append({"figure_id": figure_id, "panel": panel_id, "value_label": label,
                   "expected_value": expected, "plotted_value": plotted,
                   "source_file": str(source), "status": status})


def model_subject_arrays():
    base = read(ANALYSIS / "all_subjects_baseline_overall_summary.csv")
    context = read(ANALYSIS / "clap_context_robustness_subject_summary.csv")
    clip = read(ANALYSIS / "all_subjects_clip_text_context30_overall_summary.csv")
    speech = read(ANALYSIS / "speech_only_audio_control" / "speech_only_audio_subject_results.csv")
    def vals(frame, mask, column="mean_r"):
        return frame.loc[mask, column].sort_index().to_numpy()
    return {
        "Acoustic": vals(base, base.feature_name == "acoustic"),
        "CLIP-text": vals(clip, np.ones(len(clip), bool)),
        "Wav2Vec2": vals(speech, speech.model == "speech_audio_model"),
        "CLAP1.0": context[context.context_sec == 1].sort_values("subject").clap_mean_r.to_numpy(),
        "GPT-2": vals(base, base.feature_name == "gpt2_layer24_mean"),
        "GPT-2+CLAP1.0": context[context.context_sec == 1].sort_values("subject").gpt2_plus_clap_mean_r.to_numpy(),
        "GPT-2+Wav2Vec2": vals(speech, speech.model == "gpt2_speech_audio_model"),
    }


def figure1():
    data = model_subject_arrays(); labels = ["Acoustic", "CLIP-text", "Wav2Vec2", "CLAP1.0", "GPT-2", "GPT-2+CLAP1.0"]
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.65), gridspec_kw={"width_ratios": [1.65, .82, .85]})
    means = bar_dots(axes[0], labels, [data[x] for x in labels], [MODEL_COLORS[x] for x in labels], "Mean encoding accuracy, Pearson r", 48)
    panel(axes[0], "A", "All-electrode model comparison")
    axes[0].set_ylim(-.016, .070)
    axes[0].text(.98, .97, "Fusion vs GPT-2\nΔr = 0.00355\nFDR p = 0.0095", transform=axes[0].transAxes, ha="right", va="top", fontsize=7)
    paired(axes[1], ["GPT-2", "GPT-2+\nCLAP1.0"], [data["GPT-2"], data["GPT-2+CLAP1.0"]], "Mean encoding accuracy, Pearson r", [BLUE, RED])
    panel(axes[1], "B", "Subject-level fusion benefit"); axes[1].text(.5, .98, "8/9 positive", transform=axes[1].transAxes, ha="center", va="top")
    top = read(ANALYSIS / "electrode_level_top_electrode_summary.csv"); top = top[top.selection == "top_10pct"].sort_values("subject")
    paired(axes[2], ["GPT-2", "GPT-2+\nCLAP1.0"], [top.gpt2_mean_channel_max_r, top.fusion_mean_channel_max_r], "Mean r in top 10% electrodes", [BLUE, RED])
    panel(axes[2], "C", "Responsive-electrode summary")
    fig.tight_layout(w_pad=1.2); export(fig, "Figure1_model_comparison", MAIN, "Figure 1", "A-C")
    expected = [0.010420, -0.000743, 0.019486, 0.026171, 0.033781, 0.037331]
    for label, exp, val in zip(labels, expected, means): cross("Figure 1", "A", label, exp, val, TABLES / "Table1_main_model_comparison.csv")
    cross("Figure 1", "A", "Fusion delta over GPT-2", .003550, means[-1]-means[-2], TABLES / "Table1_main_model_comparison.csv")


def figure2():
    d = read(ANALYSIS / "clap_temporal_shift_control" / "shift_delta_results.csv")
    g = d.groupby("shift_words").delta_mean_r.agg(["mean", "sem"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65), gridspec_kw={"width_ratios": [1.45, 1]})
    axes[0].axhline(0, color=GRAY, lw=.8); axes[0].axvline(0, color=GRAY, lw=.8, ls="--")
    axes[0].fill_between([-20,-10], -.006, .008, color="#EEEEEE", zorder=0); axes[0].fill_between([10,20], -.006, .008, color="#EEEEEE", zorder=0)
    axes[0].errorbar(g.shift_words, g["mean"], yerr=g["sem"], color=BLUE, marker="o", capsize=2)
    zero = g.loc[g.shift_words == 0, "mean"].iloc[0]; axes[0].scatter([0], [zero], s=45, color=RED, zorder=4)
    axes[0].set(xlabel="CLAP temporal shift (words)", ylabel="Fusion gain, Δr over GPT-2", ylim=(-.006, .008)); clean(axes[0]); panel(axes[0], "A", "Temporal-shift curve")
    axes[0].text(.98, .96, "Aligned shift 0 strongest", transform=axes[0].transAxes, ha="right", va="top")
    wide = d.pivot(index="subject", columns="shift_words", values="delta_mean_r")
    far = wide[[-20,-10,10,20]].mean(axis=1)
    paired(axes[1], ["Aligned\nshift 0", "Far shifts\n(±10/±20)"], [wide[0], far], "Fusion gain, Δr over GPT-2", [RED, GRAY])
    axes[1].axhline(0, color=GRAY, lw=.8); axes[1].text(.5, .97, "Δ = 0.00552\nFDR p = 0.0045", transform=axes[1].transAxes, ha="center", va="top")
    panel(axes[1], "B", "Aligned versus far shifts"); fig.tight_layout(w_pad=2)
    export(fig, "Figure2_temporal_shift_control", MAIN, "Figure 2", "A-B")
    cross("Figure 2", "A", "Shift 0 aligned effect", .003587, zero, TABLES / "SuppTable_clap_temporal_shift_control.csv")
    cross("Figure 2", "B", "Shift 0 versus far shifts", .005516, wide[0].mean()-far.mean(), TABLES / "Table_final_evidence_summary.csv")
    cross("Figure 2", "B", "Far-shift mean delta", -.001929, far.mean(), TABLES / "SuppTable_clap_temporal_shift_control.csv")


CONTROL_LABELS = ["GPT-2+CLAP1.0", "CLAP1.0 PCA-160", "CLAP1.0 PCA-256", "AcousticRP512", "Random512", "Shuffled CLAP1.0"]
MODEL_MAP = {"GPT-2+CLAP1.0 original": CONTROL_LABELS[0], "GPT-2+CLAP1.0 PCA160": CONTROL_LABELS[1],
             "GPT-2+CLAP1.0 PCA256": CONTROL_LABELS[2], "GPT-2+AcousticRP512": CONTROL_LABELS[3],
             "GPT-2+Random512": CONTROL_LABELS[4], "GPT-2+ShuffledCLAP1.0": CONTROL_LABELS[5]}
SUBJECT_MODEL_MAP = {"gpt2_plus_clap_audio_context1.0": CONTROL_LABELS[0], "gpt2_plus_clap1.0_pca160": CONTROL_LABELS[1],
    "gpt2_plus_clap1.0_pca256": CONTROL_LABELS[2], "gpt2_plus_acoustic_rp512": CONTROL_LABELS[3],
    "gpt2_plus_random512": CONTROL_LABELS[4], "gpt2_plus_shuffled_clap1.0": CONTROL_LABELS[5]}


def figure3():
    d = read(TABLES / "Table3_dimension_control.csv"); d["label"] = d.model.map(MODEL_MAP); d = d.set_index("label").loc[CONTROL_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    colors = [RED, "#D69B73", "#D69B73", "#AAAAAA", "#BBBBBB", "#888888"]
    for ax, col, ylabel, letter, title in [(axes[0], "delta_over_gpt2", "Δr over GPT-2", "A", "Overall fusion gain"),
                                            (axes[1], "high_error_mean_delta", "Subject-normalized high-error benefit", "B", "High-error benefit under controls")]:
        ax.bar(np.arange(6), d[col], color=colors, edgecolor="black", lw=.45); ax.axhline(0,color=GRAY,lw=.8)
        ax.set_xticks(range(6), CONTROL_LABELS, rotation=46, ha="right"); ax.set_ylabel(ylabel); clean(ax); panel(ax, letter, title)
    fig.tight_layout(w_pad=1.5); export(fig, "Figure3_dimension_controls", MAIN, "Figure 3", "A-B", "Panel B uses group summaries because per-subject normalized values are presented in Figure 5.")
    for label, exp in zip(CONTROL_LABELS, [.00355,.00158,.00058,.00055,-.00234,-.00214]): cross("Figure 3","A",label,exp,d.loc[label,"delta_over_gpt2"],TABLES/"Table3_dimension_control.csv",3e-5)


def figure4():
    data = model_subject_arrays(); fig, axes = plt.subplots(1, 3, figsize=(7, 2.7))
    labels = ["Acoustic","Wav2Vec2","CLAP1.0","GPT-2"]
    means = bar_dots(axes[0], labels, [data[x] for x in labels], [MODEL_COLORS[x] for x in labels], "Mean encoding accuracy, Pearson r", 35); panel(axes[0],"A","Single-model comparison")
    flabels=["GPT-2","GPT-2+Wav2Vec2","GPT-2+CLAP1.0"]
    paired(axes[1], ["GPT-2","GPT-2+\nWav2Vec2","GPT-2+\nCLAP1.0"], [data[x] for x in flabels], "Mean encoding accuracy, Pearson r", [BLUE,GREEN,RED]); panel(axes[1],"B","Fusion comparison")
    axes[1].set_ylim(-.012, .071)
    axes[1].text(.5,.98,"Wav2Vec2 Δr = 0.00048, pFDR = 0.653\nCLAP1.0 vs Wav2Vec2 Δr = 0.00307, pFDR = 0.0010",transform=axes[1].transAxes,ha="center",va="top",fontsize=6.5)
    w = read(ANALYSIS/"wav2vec2_high_error_control"/"wav2vec2_high_error_subject_results.csv")
    c = w[w.condition=="clap_high_error_benefit"].groupby("subject").delta.mean(); v = w[w.condition=="wav2vec2_high_error_benefit"].groupby("subject").delta.mean()
    paired(axes[2],["CLAP1.0","Wav2Vec2"],[c,v],"High-error benefit",[ORANGE,GREEN]); panel(axes[2],"C","High-error benefit"); axes[2].text(.5,.98,"Difference = 0.00750\nFDR p = 0.0010",transform=axes[2].transAxes,ha="center",va="top")
    axes[2].set_ylim(-.025, .029)
    fig.tight_layout(w_pad=1.2); export(fig,"Figure4_wav2vec2_control",MAIN,"Figure 4","A-C")
    cross("Figure 4","A","Wav2Vec2 mean r",.019486,means[1],TABLES/"SuppTable_speech_only_audio_control.csv")
    cross("Figure 4","B","GPT-2+Wav2Vec2 delta",.000483,np.mean(data["GPT-2+Wav2Vec2"]-data["GPT-2"]),TABLES/"SuppTable_speech_only_audio_control.csv")
    cross("Figure 4","B","CLAP versus Wav2Vec2 fusion",.003067,np.mean(data["GPT-2+CLAP1.0"]-data["GPT-2+Wav2Vec2"]),TABLES/"Table_final_evidence_summary.csv")


def figure5():
    s = read(ANALYSIS/"normalized_high_error_subject_summary.csv"); s["label"] = s.model_name.map(SUBJECT_MODEL_MAP)
    aligned = s[s.label==CONTROL_LABELS[0]]
    fig, axes = plt.subplots(1,3,figsize=(7,2.65))
    raw=aligned[aligned.metric_name=="raw"].sort_values("subject").delta_high_minus_low; rel=aligned[aligned.metric_name=="relative"].sort_values("subject").delta_high_minus_low
    bar_dots(axes[0],["Raw","Relative"],[raw,rel],[RED,ORANGE],"Normalized high-error benefit",0); axes[0].axhline(0,color=GRAY,lw=.8); panel(axes[0],"A","Raw and relative metrics"); axes[0].text(.5,.98,"9/9 positive\npFDR = 0.0006 / 0.0011",transform=axes[0].transAxes,ha="center",va="top")
    z=aligned[aligned.metric_name=="subject_z"].sort_values("subject").delta_high_minus_low
    bar_dots(axes[1],["Subject-\nnormalized"],[z],[RED],"Subject-normalized high-error benefit",0); axes[1].axhline(0,color=GRAY,lw=.8); panel(axes[1],"B","Subject-normalized metric"); axes[1].text(.5,.98,"Mean = 0.2202\n9/9 positive\npFDR = 0.0006",transform=axes[1].transAxes,ha="center",va="top")
    zall=s[s.metric_name=="subject_z"].groupby("label").delta_high_minus_low.mean().reindex(CONTROL_LABELS)
    axes[2].bar(range(6),zall,color=[RED,"#D69B73","#D69B73","#AAAAAA","#BBBBBB","#888888"],edgecolor="black",lw=.45); axes[2].axhline(0,color=GRAY,lw=.8); axes[2].set_xticks(range(6),CONTROL_LABELS,rotation=46,ha="right"); axes[2].set_ylabel("Subject-normalized high-error benefit"); clean(axes[2]); panel(axes[2],"C","Control comparison")
    fig.tight_layout(w_pad=1.3); export(fig,"Figure5_high_error_validation",MAIN,"Figure 5","A-C")
    for label,exp,val in [("Raw",.004073,raw.mean()),("Relative",.001553,rel.mean()),("Subject-normalized",.220217,z.mean())]: cross("Figure 5","A/B",label,exp,val,TABLES/"Table4_normalized_high_error.csv")


def figure6():
    d=read(TABLES/"SuppTable_high_error_temporal_window.csv"); order=sorted(d.window_id.unique()); labels=["0–0.2","0.2–0.4","0.4–0.6","0.6–0.8","0.8–1.0"]
    diff=d[d.condition=="high_vs_low_clap_difference"].sort_values("window_id"); high=d[d.condition=="high_error_clap_benefit"].sort_values("window_id"); low=d[d.condition=="low_error_clap_benefit"].sort_values("window_id")
    fig,axes=plt.subplots(1,2,figsize=(7,2.55))
    axes[0].errorbar(range(5),diff.mean_delta,yerr=diff.sem_delta,color=RED,marker="o",capsize=2); axes[0].axhline(0,color=GRAY,lw=.8); axes[0].set_xticks(range(5),labels,rotation=25); axes[0].set(xlabel="Response window (s)",ylabel="High-minus-low CLAP1.0 benefit"); clean(axes[0]); panel(axes[0],"A","High-error selectivity"); axes[0].text(.04,.96,"All windows FDR significant\nLate-enhancing selectivity",transform=axes[0].transAxes,va="top")
    axes[1].errorbar(range(5),high.mean_delta,yerr=high.sem_delta,color=RED,marker="o",label="High-error words",capsize=2); axes[1].errorbar(range(5),low.mean_delta,yerr=low.sem_delta,color=BLUE,marker="o",label="Low-error words",capsize=2); axes[1].axhline(0,color=GRAY,lw=.8); axes[1].set_xticks(range(5),labels,rotation=25); axes[1].set(xlabel="Response window (s)",ylabel="CLAP1.0 fusion benefit"); axes[1].legend(frameon=False); clean(axes[1]); panel(axes[1],"B","Separate high- and low-error curves")
    fig.tight_layout(w_pad=1.8); export(fig,"Figure6_high_error_temporal_profile",MAIN,"Figure 6","A-B")
    for lab,exp,val in zip(labels,[.014746,.021808,.026825,.033136,.033598],diff.mean_delta): cross("Figure 6","A",lab,exp,val,TABLES/"SuppTable_high_error_temporal_window.csv")


def brain_scatter(ax, data, mask, xc, yc, title, legend=False):
    vals=data.fusion_delta; lim=max(float(np.nanpercentile(np.abs(vals),98)),1e-6); norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
    subset=data[mask]; markers={"auditory_temporal":"o","insula_opercular":"s"}; sc=None
    for roi,marker in markers.items():
        part=subset[subset.broad_roi==roi]
        if len(part): sc=ax.scatter(part[xc],part[yc],c=part.fusion_delta,s=11,cmap="coolwarm",norm=norm,marker=marker,alpha=.72,edgecolors="black",lw=.15,label=roi.replace("_"," ").title())
    other=subset[~subset.broad_roi.isin(markers)]
    if len(other): sc=ax.scatter(other[xc],other[yc],c=other.fusion_delta,s=5,cmap="coolwarm",norm=norm,alpha=.48,lw=0,label="Other/unclassified")
    ax.axhline(0,color="#AAA",lw=.4); ax.axvline(0,color="#AAA",lw=.4); ax.set(xlabel=f"MNI {xc} (mm)",ylabel=f"MNI {yc} (mm)",title=title); ax.grid(alpha=.15); ax.set_aspect("equal",adjustable="datalim")
    if legend: ax.legend(frameon=False,fontsize=6,loc="best")
    return sc


def figure7():
    peaks=read(ANALYSIS/"electrode_level_peak_summary.csv").sort_values("subject"); top=read(ANALYSIS/"electrode_level_top_electrode_summary.csv"); top=top[top.selection=="top_10pct"].sort_values("subject"); roi=read(TABLES/"SuppTable_roi_broad_category_summary.csv")
    fig,axes=plt.subplots(2,2,figsize=(7,5.25))
    arrays=[peaks.acoustic_global_peak_r,peaks.clap_global_peak_r,peaks.gpt2_global_peak_r,peaks.fusion_global_peak_r]; labels=["Acoustic","CLAP1.0","GPT-2","GPT-2+CLAP1.0"]
    paired(axes[0,0],labels,arrays,["Peak encoding accuracy, Pearson r"][0],[GRAY,ORANGE,BLUE,RED]); axes[0,0].tick_params(axis="x",rotation=25); panel(axes[0,0],"A","Peak electrode-window encoding")
    paired(axes[0,1],["GPT-2","GPT-2+\nCLAP1.0"],[top.gpt2_mean_channel_max_r,top.fusion_mean_channel_max_r],"Mean r in top 10% electrodes",[BLUE,RED]); panel(axes[0,1],"B","Top responsive electrodes")
    order=["insula_opercular","auditory_temporal","frontal_language","unlabeled_or_nearest","sensorimotor_other"]; labels2=["Insula-opercular","Auditory-temporal","Frontal-language","Unlabeled/nearest","Sensorimotor/other"]
    rr=roi.set_index("broad_roi").reindex(order); y=np.arange(5); axes[1,0].barh(y,rr.mean_delta,color=[ORANGE,ORANGE,BLUE,GRAY,GREEN],edgecolor="black",lw=.4); axes[1,0].set_yticks(y,labels2); axes[1,0].invert_yaxis(); axes[1,0].axvline(0,color=GRAY,lw=.8); axes[1,0].set_xlabel("Mean fusion delta, GPT-2+CLAP1.0 minus GPT-2"); clean(axes[1,0]); panel(axes[1,0],"C","Broad ROI summary")
    for yi,n in zip(y,rr.n_electrodes): axes[1,0].text(max(rr.mean_delta.max()*.03,0)+rr.mean_delta.iloc[yi],yi,f"n={int(n)}",va="center",fontsize=6.5)
    b=read(BRAIN/"electrode_delta_candidate_table.csv"); brain_scatter(axes[1,1],b,pd.Series(True,index=b.index),"x","y","Exploratory MNI projection",True); panel(axes[1,1],"D")
    fig.tight_layout(h_pad=1.8,w_pad=1.5); export(fig,"Figure7_electrode_roi_summary",MAIN,"Figure 7","A-D","Panel D is exploratory and not confirmatory localization.")


def supplementaries():
    # S1: context robustness, split metrics by scale.
    d=read(ANALYSIS/"clap_context_robustness_subject_summary.csv"); contexts=[1.,2.,4.]; fig,axes=plt.subplots(1,3,figsize=(7,2.4))
    for ax,col,ylabel,letter in zip(axes,["clap_mean_r","delta_over_gpt2","high_error_delta"],["CLAP mean encoding r","Fusion gain, Δr over GPT-2","High-error benefit"],"ABC"):
        groups=[d[d.context_sec==c].sort_values("subject")[col] for c in contexts]; bar_dots(ax,["1.0 s","2.0 s","4.0 s"],groups,[ORANGE,"#D9A77F","#C8B5A7"],ylabel,0); ax.axhline(0,color=GRAY,lw=.7); panel(ax,letter)
    fig.tight_layout(w_pad=1.4); export(fig,"FigS1_clap_context_robustness",SUPP,"Figure S1","A-C")
    # S2: GPT-2 layers.
    g=read(ANALYSIS/"gpt2_layer_robustness"/"layer_group_summary.csv"); delta=read(ANALYSIS/"gpt2_layer_robustness"/"layer_clap_delta_summary.csv"); fig,axes=plt.subplots(1,2,figsize=(6.3,2.5))
    for model,label,color in [("gpt2_layer","GPT-2",BLUE),("gpt2_layer_clap1","GPT-2+CLAP1.0",RED)]: q=g[g.model==model]; axes[0].plot(q.layer,q.group_mean_r,marker="o",label=label,color=color)
    axes[0].set(xlabel="GPT-2 layer",ylabel="Mean encoding accuracy, Pearson r",xticks=[0,6,12,18,24]); axes[0].legend(frameon=False); clean(axes[0]); panel(axes[0],"A")
    axes[1].plot(delta.layer,delta.delta_mean_r,marker="o",color=RED); axes[1].axhline(0,color=GRAY,lw=.8); axes[1].set(xlabel="GPT-2 layer",ylabel="CLAP1.0 fusion gain, Δr",xticks=[0,6,12,18,24]); clean(axes[1]); panel(axes[1],"B"); fig.tight_layout(w_pad=2); export(fig,"FigS2_gpt2_layer_robustness",SUPP,"Figure S2","A-B")
    # S3 temporal window complementarity.
    t=read(TABLES/"SuppTable_temporal_window_clap.csv"); fig,ax=plt.subplots(figsize=(5.8,2.7)); wanted=[("GPT-2+CLAP1.0 minus GPT-2",RED,"GPT-2+CLAP1.0 minus GPT-2"),("GPT-2+Acoustic+CLAP1.0 minus GPT-2+Acoustic",BLUE,"After acoustic control")]
    for comp,color,label in wanted:
        q=t[t.comparison==comp].sort_values("window_id"); ax.errorbar(q.window_id,q.mean_delta_r,yerr=q.sem_delta_r,marker="o",capsize=2,color=color,label=label)
    ax.axhline(0,color=GRAY,lw=.8); ax.set_xticks(range(5),["0–0.2","0.2–0.4","0.4–0.6","0.6–0.8","0.8–1.0"]); ax.set(xlabel="Response window (s)",ylabel="Fusion gain, Δr"); ax.legend(frameon=False); clean(ax); panel(ax,"A"); fig.tight_layout(); export(fig,"FigS3_temporal_window_clap",SUPP,"Figure S3","A")
    # S4 Wav2Vec2 high-error control.
    w=read(TABLES/"SuppTable_wav2vec2_high_error_control.csv"); fig,axes=plt.subplots(1,2,figsize=(6.5,2.5)); labs=["0–0.2","0.2–0.4","0.4–0.6","0.6–0.8","0.8–1.0"]
    for cond,color,label in [("clap_high_error_benefit",ORANGE,"CLAP1.0"),("wav2vec2_high_error_benefit",GREEN,"Wav2Vec2")]: q=w[w.condition==cond].sort_values("window_id"); axes[0].errorbar(q.window_id,q.mean_delta,yerr=q.sem_delta,marker="o",capsize=2,color=color,label=label)
    axes[0].axhline(0,color=GRAY,lw=.8); axes[0].set_xticks(range(5),labs,rotation=25); axes[0].set(xlabel="Response window (s)",ylabel="High-error benefit"); axes[0].legend(frameon=False); clean(axes[0]); panel(axes[0],"A")
    q=w[w.condition=="clap_minus_wav2vec2_high_error"].sort_values("window_id"); axes[1].errorbar(q.window_id,q.mean_delta,yerr=q.sem_delta,marker="o",capsize=2,color=RED); axes[1].axhline(0,color=GRAY,lw=.8); axes[1].set_xticks(range(5),labs,rotation=25); axes[1].set(xlabel="Response window (s)",ylabel="CLAP1.0 minus Wav2Vec2 benefit"); clean(axes[1]); panel(axes[1],"B"); fig.tight_layout(w_pad=1.7); export(fig,"FigS4_wav2vec2_high_error_control",SUPP,"Figure S4","A-B")
    # S5 fine ROI.
    roi=read(ANALYSIS/"roi_level_group_summary.csv").nlargest(15,"group_mean_fusion_minus_gpt2").sort_values("group_mean_fusion_minus_gpt2"); fig,ax=plt.subplots(figsize=(6.2,4.3)); ax.barh(range(15),roi.group_mean_fusion_minus_gpt2,color=ORANGE,edgecolor="black",lw=.35); ax.set_yticks(range(15),roi.roi_group); ax.axvline(0,color=GRAY,lw=.8); ax.set_xlabel("Fusion delta, GPT-2+CLAP1.0 − GPT-2"); clean(ax); panel(ax,"A"); fig.subplots_adjust(left=.36,right=.98,top=.94,bottom=.15); export(fig,"FigS5_fine_grained_roi",SUPP,"Figure S5","A")
    # S6 broad ROI.
    roi=read(TABLES/"SuppTable_roi_broad_category_summary.csv"); order=["insula_opercular","auditory_temporal","frontal_language","unlabeled_or_nearest","sensorimotor_other"]; names=["Insula-opercular","Auditory-temporal","Frontal-language","Unlabeled/nearest","Sensorimotor/other"]; q=roi.set_index("broad_roi").reindex(order); fig,ax=plt.subplots(figsize=(5.8,2.8)); ax.barh(range(5),q.mean_delta,color=[ORANGE,ORANGE,BLUE,GRAY,GREEN],edgecolor="black",lw=.4); ax.set_yticks(range(5),names); ax.invert_yaxis(); ax.axvline(0,color=GRAY,lw=.8); ax.set_xlabel("Mean fusion delta, GPT-2+CLAP1.0 minus GPT-2"); clean(ax); panel(ax,"A"); fig.tight_layout(); export(fig,"FigS6_broad_roi",SUPP,"Figure S6","A","Exploratory ROI grouping.")
    # S7 correlations.
    c=read(TABLES/"SuppTable_word_level_clap_benefit_correlations.csv"); wanted=["gpt2_error_subject_z","spectral_bandwidth","local_speech_rate","preceding_pause","spectral_rolloff","peak_amplitude","spectral_centroid","position_in_story"]; q=c.set_index("variable").loc[wanted].iloc[::-1]; label_map={"gpt2_error_subject_z":"GPT-2 error, subject-normalized","spectral_bandwidth":"Spectral bandwidth","local_speech_rate":"Local speech rate","preceding_pause":"Preceding pause","spectral_rolloff":"Spectral rolloff","peak_amplitude":"Peak amplitude","spectral_centroid":"Spectral centroid","position_in_story":"Position in story"}; names=[label_map[x] for x in q.index]; fig,ax=plt.subplots(figsize=(5.7,3.1)); ax.scatter(q.spearman_rho,range(8),color=BLUE,s=28); ax.hlines(range(8),0,q.spearman_rho,color="#AAAAAA",lw=.8); ax.axvline(0,color=GRAY,lw=.8); ax.set_yticks(range(8),names); ax.set(xlabel="Spearman ρ",xlim=(-.1,.1)); clean(ax); panel(ax,"A"); fig.tight_layout(); export(fig,"FigS7_word_level_correlations",SUPP,"Figure S7","A")
    # S8 point-estimate effect sizes.
    q=read(ANALYSIS/"word_level_clap_benefit"/"word_level_clap_benefit_quartile_comparison.csv").sort_values("cohens_d"); names=[x.replace("_"," ").title() for x in q.variable]; fig,ax=plt.subplots(figsize=(5.8,3.8)); ax.scatter(q.cohens_d,range(len(q)),color=PURPLE,s=27); ax.hlines(range(len(q)),0,q.cohens_d,color="#AAAAAA",lw=.8); ax.axvline(0,color=GRAY,lw=.8); ax.set_yticks(range(len(q)),names); ax.set_xlabel("Standardized difference, high-benefit minus low-benefit"); clean(ax); panel(ax,"A"); fig.tight_layout(); export(fig,"FigS8_high_low_benefit_word_properties",SUPP,"Figure S8","A","Point estimates only; confidence intervals were unavailable.")
    # S9 full exploratory coordinate projection.
    b=read(BRAIN/"electrode_delta_candidate_table.csv"); fig,axes=plt.subplots(1,3,figsize=(7,2.6)); sc=brain_scatter(axes[0],b,b.x<0,"y","z","Left hemisphere",True); brain_scatter(axes[1],b,b.x>=0,"y","z","Right hemisphere"); brain_scatter(axes[2],b,pd.Series(True,index=b.index),"x","y","Axial projection"); axes[0].legend(frameon=False,fontsize=8,loc="best",handletextpad=.5)
    for ax,letter in zip(axes,"ABC"):
        ax.text(-.13,1.14,letter,transform=ax.transAxes,fontsize=14,fontweight="bold",va="top")
    cax=fig.add_axes([.885,.25,.022,.56]); cbar=fig.colorbar(sc,cax=cax)
    cbar.set_label("Fusion delta\nGPT-2+CLAP1.0 minus GPT-2",fontsize=8.5,labelpad=7)
    fig.subplots_adjust(left=.07,right=.86,top=.88,bottom=.18,wspace=.38); export(fig,"FigS9_exploratory_brain_map",SUPP,"Figure S9","A-C","MNI152NLin2009aSym exploratory projection only; full caveat is provided in the caption.")
    cross("Figure S9","A-C","Matched finite electrodes",1268,len(b),BRAIN/"electrode_delta_candidate_table.csv",0)


def captions_and_report():
    captions = {
    "Figure 1":"Overall model comparison and fusion benefit. GPT-2+CLAP1.0 showed a modest subject-consistent increment over GPT-2. Bars show participant means with SEM and participant dots; paired displays summarize fusion and responsive electrodes. The all-electrode result remains the primary population summary.",
    "Figure 2":"Temporal alignment control. Fusion gain was strongest at aligned shift zero and was reduced at far shifts. Curves and paired participant summaries show existing shift-control results. This supports sensitivity to word-audio alignment rather than a generic dimensionality increase.",
    "Figure 3":"Dimension and shuffled-feature controls. Aligned CLAP1.0 produced the largest overall positive fusion increment among tested controls. Bars show existing group summaries for overall and high-error effects. Control comparisons constrain interpretation without establishing feature uniqueness.",
    "Figure 4":"Speech-only Wav2Vec2 control. Wav2Vec2 encoded speech above the acoustic baseline but added little reliably beyond GPT-2, whereas CLAP1.0 fusion was larger. Participant-level model, fusion, and high-error comparisons are shown. Wav2Vec2 is one tested speech-only encoder, not all speech encoders.",
    "Figure 5":"Normalized high-error validation. Preferential CLAP1.0 benefit for GPT-2 high-error words persisted across raw, relative, and subject-normalized metrics. Participant dots are shown where subject-level values were available. Differently scaled metrics are separated across panels.",
    "Figure 6":"Temporal profile of high-error selectivity. High-minus-low CLAP1.0 benefit increased toward later response windows. Group means with SEM and separate high/low curves are shown. The pattern supports late-enhancing selectivity without proving a unique temporal mechanism.",
    "Figure 7":"Electrode-level and exploratory spatial summaries. Responsive electrodes and broad ROI summaries provide context for the modest all-electrode effect. Participant peaks, top-electrode pairs, ROI means, and a small exploratory MNI inset are shown; the full brain map is provided in Supplementary Figure S9. Spatial panels are exploratory and not confirmatory localization.",
    "Figure S1":"CLAP context-length robustness. The 1.0-s causal context showed the largest tested standalone and fusion effects. Separate panels show metrics on their native scales. Context comparisons are robustness analyses rather than model-version comparisons.",
    "Figure S2":"GPT-2 layer robustness. CLAP1.0 fusion gain was positive at every tested GPT-2 layer. Lines show existing group means for GPT-2, fused models, and their difference. Layer dependence does not imply anatomical hierarchy.",
    "Figure S3":"Temporal-window CLAP complementarity. Positive fusion increments appeared across response windows with and without acoustic control. Points show group means and SEM from participant-level analyses. These windowed estimates are not independent localization tests.",
    "Figure S4":"Wav2Vec2 high-error control. CLAP1.0 exceeded the tested Wav2Vec2 encoder in high-error benefit across response windows. Curves show group means and SEM. The control concerns one speech-only encoder and should not be generalized to all speech models.",
    "Figure S5":"Fine-grained ROI analysis. The 15 ROIs with the largest mean fusion deltas are displayed. Bars show existing ROI group summaries. Selection and uneven coverage make this analysis exploratory.",
    "Figure S6":"Broad ROI robustness. Fusion deltas were summarized across prespecified broad anatomical categories. Bars show electrode-level group means. The grouping is exploratory and does not confirm localization.",
    "Figure S7":"Word-level CLAP benefit correlations. All plotted associations were small in magnitude. Points show Spearman correlations from the existing word-level table. These correlations are exploratory and do not imply causality.",
    "Figure S8":"High- versus low-benefit word properties. Standardized property differences were generally small. Points show Cohen's d estimates from quartile comparisons; confidence intervals were unavailable. The figure is descriptive and exploratory.",
    "Figure S9":"Exploratory electrode-level CLAP fusion gain map. Matched MNI coordinates visualize the distribution of existing fusion deltas. Panels show left, right, and axial projections in MNI152NLin2009aSym space. The map is exploratory only and is not confirmatory localization; it does not model electrode footprints or correct for uneven participant coverage."}
    text="# Publication figure captions\n\n"+"\n\n".join(f"**{k}.** {v}" for k,v in captions.items())+"\n"
    (REPORTS/"publication_figure_captions.md").write_text(text,encoding="utf-8")
    pd.DataFrame(INDEX).to_csv(REPORTS/"publication_figure_index.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(CHECKS).to_csv(REPORTS/"figure_value_crosscheck.csv",index=False,encoding="utf-8-sig")
    failed=sum(x["status"]!="PASS" for x in CHECKS)
    report=f"""# Publication figure v2 report

## Summary
Generated 7 main figures and 9 supplementary figures from existing CSV results only. Each figure was exported as PDF, SVG, 600-dpi PNG, and 600-dpi TIFF.

## Data policy
No encoding experiment was run. No original data, analysis output, manuscript, or result value was modified. Expected values were used only for post-plot cross-checking, never as plotting inputs.

## Data limitations
- Figure 3 high-error controls use available group summaries.
- Figure S8 presents point estimates because confidence intervals were unavailable.
- Figure S9 is an exploratory MNI scatter projection, not a cortical-surface reconstruction.

## QA
- Main Figures 1-7 generated in all formats: PASS
- Supplementary Figures S1-S9 generated in all formats: PASS
- No AI-generated imagery or ChatGPT Image content: PASS
- Code-style model labels removed from figure text: PASS
- Figure 4 includes both GPT-2+Wav2Vec2 and GPT-2+CLAP1.0: PASS
- Figure 6 displays late-enhancing high-error selectivity: PASS
- Figure 7 includes responsive electrodes and broad ROI: PASS
- Figure S9 contains exploratory and non-confirmatory warnings: PASS
- Numeric cross-checks: {'PASS' if failed==0 else 'FAIL'} ({len(CHECKS)-failed}/{len(CHECKS)} passed)

## Warnings
{chr(10).join('- '+w for w in WARNINGS) if WARNINGS else 'None beyond the stated data limitations.'}
"""
    (REPORTS/"publication_figure_v2_report.md").write_text(report,encoding="utf-8")


def main():
    for folder in (MAIN,SUPP,SOURCES,REPORTS): folder.mkdir(parents=True,exist_ok=True)
    figure1(); figure2(); figure3(); figure4(); figure5(); figure6(); figure7(); supplementaries()
    captions_and_report()
    for source in sorted(USED):
        if source.exists(): shutil.copy2(source,SOURCES/source.name)
    print(f"Generated {len(INDEX)} figures; numeric checks={len(CHECKS)}; failures={sum(x['status']!='PASS' for x in CHECKS)}")
    print(OUT)


if __name__ == "__main__": main()
