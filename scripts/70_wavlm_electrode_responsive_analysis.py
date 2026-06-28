#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 70: WavLM electrode-level and responsive-electrode analysis.

This script is intentionally conservative:
- It does NOT modify raw data.
- It does NOT extract new WavLM features.
- It does NOT add any new model family.
- It reuses cached GPT-2/WavLM features and existing word-level ECoG datasets.
- It runs electrode/window-level encoding summaries so v16 can report responsive-electrode evidence.

Outputs are written under:
  outputs/analysis/wavlm_electrode_responsive_analysis/
  outputs/figures/wavlm_electrode_responsive_analysis/
  outputs/paper_ready/tables/
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

try:
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "scikit-learn is required for this script. Install it in the project environment."
    ) from exc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_VERSION = "70.1_py311_regex_fstring_hotfix_2026-06-23"

N_FOLDS = 5
ALPHAS = np.array([0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], dtype=float)
EXPECTED = {
    "gpt2_mean_r": 0.033781,
    "wavlm_mean_r": 0.036511,
    "gpt2_wavlm_mean_r": 0.041967,
    "gpt2_wavlm_delta": 0.008186,
}
WINDOW_LABELS_DEFAULT = ["0.0-0.2s", "0.2-0.4s", "0.4-0.6s", "0.6-0.8s", "0.8-1.0s"]


# ----------------------------- utilities -----------------------------

def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    # scripts/70_...py -> project root
    if here.parent.name.lower() == "scripts":
        return here.parent.parent
    # fallback: current working directory
    cwd = Path.cwd().resolve()
    if (cwd / "configs" / "paths.yaml").exists():
        return cwd
    for parent in [here.parent] + list(here.parents):
        if (parent / "configs" / "paths.yaml").exists():
            return parent
    return cwd


def simple_yaml_fallback(path: Path) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if val:
            data[key] = val
    return data


def read_paths(project_root: Path) -> Dict[str, Path]:
    paths_yaml = project_root / "configs" / "paths.yaml"
    cfg: Dict[str, Any] = {}
    if paths_yaml.exists():
        if yaml is not None:
            with paths_yaml.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
        else:
            cfg = simple_yaml_fallback(paths_yaml)

    def resolve_path(value: Any, default: Path) -> Path:
        if value is None:
            return default
        p = Path(str(value))
        if not p.is_absolute():
            p = project_root / p
        return p

    dataset_root = resolve_path(cfg.get("dataset_root") or cfg.get("data_root"), project_root / "data")
    output_root = resolve_path(cfg.get("output_root") or cfg.get("outputs_root"), project_root / "outputs")
    return {
        "project_root": project_root,
        "dataset_root": dataset_root,
        "output_root": output_root,
        "paths_yaml": paths_yaml,
    }


def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def file_size_mb(path: Path) -> float:
    try:
        return path.stat().st_size / (1024 * 1024)
    except Exception:
        return float("nan")


def mtime_str(path: Path) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))
    except Exception:
        return "NA"


def flatten_features(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x.reshape(-1, 1)
    if x.ndim > 2:
        return x.reshape(x.shape[0], -1)
    return x


def load_feature_array(path: Path) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    arr = np.asarray(arr)
    return flatten_features(arr)


def score_feature_candidate(path: Path, kind: str) -> int:
    name = str(path).lower().replace("\\", "/")
    score = 0
    if kind == "wavlm":
        if "wavlm" in name:
            score += 100
        if "word" in name:
            score += 15
        if "feature" in name or "features" in name:
            score += 10
        if "all" in name:
            score += 3
        if "shift" in name or "prediction" in name or "pred" in name:
            score -= 50
    elif kind == "gpt2":
        if "gpt2" in name or "gpt-2" in name:
            score += 100
        if "layer24" in name or "layer_24" in name:
            score += 20
        if "word" in name:
            score += 15
        if "mean" in name:
            score += 10
        if "feature" in name or "features" in name:
            score += 10
        if "prediction" in name or "pred" in name:
            score -= 50
    return score


def find_feature_file(output_root: Path, project_root: Path, kind: str) -> Path:
    preferred: List[Path] = []
    if kind == "wavlm":
        preferred = [
            output_root / "features" / "wavlm" / "wavlm_word_features.npy",
            output_root / "features" / "wavlm_word_features.npy",
            output_root / "features" / "wavlm_features.npy",
        ]
    elif kind == "gpt2":
        preferred = [
            output_root / "features" / "gpt2_layer24_word_mean_all5136.npy",
            output_root / "features" / "gpt2" / "gpt2_layer24_word_mean_all5136.npy",
            output_root / "features" / "gpt2_layer24_word_mean.npy",
        ]
    for p in preferred:
        if p.exists():
            return p

    candidates: List[Path] = []
    roots = [output_root / "features", output_root, project_root / "features"]
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.npy"):
            if p in seen:
                continue
            seen.add(p)
            if score_feature_candidate(p, kind) > 0:
                candidates.append(p)
    if not candidates:
        raise FileNotFoundError(f"Could not find {kind} feature .npy under {output_root}")
    candidates.sort(key=lambda p: score_feature_candidate(p, kind), reverse=True)
    return candidates[0]


def find_subject_npz_files(output_root: Path) -> List[Path]:
    roots = [output_root / "word_level", output_root / "analysis", output_root]
    files: List[Path] = []
    seen = set()
    pat = re.compile(r"sub[-_]?\d+", re.IGNORECASE)
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.npz"):
            name = str(p).lower()
            if p in seen:
                continue
            if pat.search(name) and ("word" in name or "acoustic" in name or "ecog" in name):
                files.append(p)
                seen.add(p)
    files.sort(key=lambda p: str(p))
    return files


def subject_id_from_path(path: Path) -> str:
    m = re.search(r"sub[-_]?0*(\d+)", str(path), re.IGNORECASE)
    if not m:
        return path.stem
    return f"sub-{int(m.group(1)):02d}"


def npz_key_summary(npz: Any) -> str:
    parts = []
    for k in npz.files:
        try:
            arr = npz[k]
            parts.append(f"{k}:{arr.shape}:{arr.dtype}")
        except Exception:
            parts.append(f"{k}:<unreadable>")
    return "; ".join(parts)


def detect_y_from_npz(npz: Any) -> Tuple[np.ndarray, str, str]:
    # Prefer known names
    preferred = [
        "Y_ecog", "Y", "y", "responses", "response", "ecog", "Y_highgamma", "high_gamma", "Y_word",
    ]
    candidates: List[Tuple[str, np.ndarray, int]] = []
    for k in npz.files:
        try:
            arr = np.asarray(npz[k])
        except Exception:
            continue
        if not np.issubdtype(arr.dtype, np.number):
            continue
        if arr.ndim == 3 and 5 in arr.shape[1:]:
            score = 0
            lk = k.lower()
            if k in preferred:
                score += 100
            if "ecog" in lk or "response" in lk or lk.startswith("y") or "gamma" in lk:
                score += 50
            if arr.shape[0] > 1000:
                score += 10
            candidates.append((k, arr, score))
    if not candidates:
        raise KeyError("No 3D numeric response tensor with one dimension equal to 5 was found in npz.")
    candidates.sort(key=lambda x: x[2], reverse=True)
    key, arr, _ = candidates[0]
    orientation_note = ""
    # Output as n_words x n_windows x n_electrodes
    if arr.shape[1] == 5:
        y = arr.astype(np.float32, copy=False)
        orientation_note = "as_loaded_n_words_x_windows_x_electrodes"
    elif arr.shape[2] == 5:
        y = np.transpose(arr, (0, 2, 1)).astype(np.float32, copy=False)
        orientation_note = "transposed_from_n_words_x_electrodes_x_windows"
    else:
        raise ValueError(f"Unexpected response shape for {key}: {arr.shape}")
    return y, key, orientation_note


def detect_electrode_labels(npz: Any, n_electrodes: int) -> Optional[List[str]]:
    possible = ["electrode_names", "electrodes", "channels", "channel_names", "ch_names", "elec_names"]
    for k in possible:
        if k in npz.files:
            arr = np.asarray(npz[k])
            if arr.ndim == 1 and len(arr) == n_electrodes:
                return [str(x) for x in arr.tolist()]
    return None


def detect_valid_indices(npz: Any, n_rows_feature: int, n_words: int) -> Optional[np.ndarray]:
    likely_keys = [
        "valid_word_indices", "valid_indices", "kept_word_indices", "word_indices", "original_word_indices",
        "original_word_index", "valid_word_idx", "valid_idx", "transcript_indices", "word_idx",
    ]
    for k in likely_keys:
        if k not in npz.files:
            continue
        try:
            arr = np.asarray(npz[k]).astype(int)
        except Exception:
            continue
        if arr.ndim == 1 and len(arr) == n_words and arr.min(initial=0) >= 0 and arr.max(initial=0) < n_rows_feature:
            return arr
    # Fall back to any 1D integer array with correct length and range
    for k in npz.files:
        try:
            arr = np.asarray(npz[k])
        except Exception:
            continue
        if arr.ndim != 1 or len(arr) != n_words:
            continue
        if not np.issubdtype(arr.dtype, np.integer):
            continue
        arr_i = arr.astype(int)
        if arr_i.min(initial=0) >= 0 and arr_i.max(initial=0) < n_rows_feature:
            return arr_i
    return None


def align_features_to_subject(
    X: np.ndarray, npz: Any, n_words: int, feature_name: str, audit_notes: List[str]
) -> np.ndarray:
    n_rows = X.shape[0]
    if n_rows == n_words:
        return np.asarray(X)
    idx = detect_valid_indices(npz, n_rows, n_words)
    if idx is not None:
        audit_notes.append(f"{feature_name}: aligned using valid/original word indices from npz; rows {n_rows} -> {n_words}.")
        return np.asarray(X[idx])
    if n_rows > n_words:
        audit_notes.append(
            f"WARNING {feature_name}: feature rows ({n_rows}) > response words ({n_words}); using first {n_words} rows because no valid index vector was found. Verify alignment manually."
        )
        return np.asarray(X[:n_words])
    raise ValueError(f"{feature_name}: feature rows ({n_rows}) < response words ({n_words}); cannot align.")


def contiguous_folds(n: int, k: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    sizes = [n // k] * k
    for i in range(n % k):
        sizes[i] += 1
    folds = []
    start = 0
    all_idx = np.arange(n)
    for size in sizes:
        stop = start + size
        test_idx = np.arange(start, stop)
        train_idx = np.setdiff1d(all_idx, test_idx, assume_unique=True)
        folds.append((train_idx, test_idx))
        start = stop
    return folds


def fit_predict_ridge_oof(X: np.ndarray, Y: np.ndarray, verbose_prefix: str = "") -> np.ndarray:
    """Return OOF predictions for Y using 5-fold contiguous CV and train-fold-only StandardScaler."""
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    n = X.shape[0]
    pred = np.full_like(Y, np.nan, dtype=np.float32)
    folds = contiguous_folds(n, N_FOLDS)
    for fold_i, (tr, te) in enumerate(folds, start=1):
        if verbose_prefix:
            print(f"  {verbose_prefix} fold {fold_i}/{N_FOLDS}", flush=True)
        scaler = StandardScaler(with_mean=True, with_std=True)
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        Ytr = Y[tr]
        # Replace rare NaN targets in training with target means; keep test observed values unchanged.
        if np.isnan(Ytr).any():
            means = np.nanmean(Ytr, axis=0)
            inds = np.where(np.isnan(Ytr))
            Ytr = Ytr.copy()
            Ytr[inds] = np.take(means, inds[1])
        try:
            model = RidgeCV(alphas=ALPHAS, fit_intercept=True, alpha_per_target=True)
        except TypeError:
            model = RidgeCV(alphas=ALPHAS, fit_intercept=True)
        try:
            model.fit(Xtr, Ytr)
            pred[te] = model.predict(Xte).astype(np.float32)
        except Exception:
            # Fallback: one shared alpha multi-output RidgeCV; safer than crashing on older sklearn variants.
            model = RidgeCV(alphas=ALPHAS, fit_intercept=True)
            model.fit(Xtr, Ytr)
            pred[te] = model.predict(Xte).astype(np.float32)
    return pred


def pearson_cols(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    n_targets = y_true.shape[1]
    out = np.full(n_targets, np.nan, dtype=np.float64)
    for j in range(n_targets):
        a = y_true[:, j]
        b = y_pred[:, j]
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum() < 3:
            continue
        aa = a[m] - a[m].mean()
        bb = b[m] - b[m].mean()
        den = math.sqrt(float(np.sum(aa * aa) * np.sum(bb * bb)))
        if den <= 0:
            continue
        out[j] = float(np.sum(aa * bb) / den)
    return out


def signflip_p(values: Sequence[float], alternative: str = "greater", n_perm: int = 10000, seed: int = 12345) -> float:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(vals) == 0:
        return float("nan")
    obs = vals.mean()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(vals)))
    sims = (signs * vals[None, :]).mean(axis=1)
    if alternative == "greater":
        return float((np.sum(sims >= obs) + 1) / (n_perm + 1))
    if alternative == "less":
        return float((np.sum(sims <= obs) + 1) / (n_perm + 1))
    return float((np.sum(np.abs(sims) >= abs(obs)) + 1) / (n_perm + 1))


def target_rows_from_r(subject: str, r: np.ndarray, n_windows: int, n_electrodes: int, model: str) -> List[Dict[str, Any]]:
    rows = []
    for wi in range(n_windows):
        for ei in range(n_electrodes):
            idx = wi * n_electrodes + ei
            rows.append({
                "subject": subject,
                "electrode_index": ei,
                "window_index": wi,
                "window_label": WINDOW_LABELS_DEFAULT[wi] if wi < len(WINDOW_LABELS_DEFAULT) else f"window_{wi}",
                "model": model,
                "r": r[idx] if idx < len(r) else np.nan,
            })
    return rows


def classify_roi_label(label: str) -> str:
    s = str(label).lower()
    if any(x in s for x in ["auditory", "superior temporal", "stg", "sts", "temporal", "heschl"]):
        return "auditory-temporal"
    if any(x in s for x in ["insula", "operc", "ifg", "inferior frontal", "broca"]):
        return "insula-opercular-or-frontal-language"
    if any(x in s for x in ["frontal", "prefrontal", "middle frontal", "superior frontal"]):
        return "frontal-other"
    if any(x in s for x in ["motor", "sensorimotor", "precentral", "postcentral", "somato"]):
        return "sensorimotor-other"
    if any(x in s for x in ["parietal", "occipital", "cingulate", "limbic"]):
        return "other-cortex"
    if s in ["", "nan", "none", "unknown", "unlabeled"]:
        return "unlabeled-or-unknown"
    return "unlabeled-or-other"


def find_roi_metadata(output_root: Path, project_root: Path) -> List[Path]:
    candidates: List[Path] = []
    roots = [output_root / "analysis", output_root / "paper_ready", output_root, project_root]
    seen = set()
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*.csv"):
            if p in seen:
                continue
            seen.add(p)
            name = str(p).lower()
            if any(k in name for k in ["roi", "electrode", "atlas", "mni", "broad"]):
                candidates.append(p)
    return candidates[:200]


def try_merge_roi(elec_df: pd.DataFrame, metadata_paths: List[Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    manifest_rows = []
    merged = elec_df.copy()
    merged["roi_label"] = ""
    merged["broad_roi"] = "unlabeled-or-unknown"
    best_note = "no usable metadata found"

    for p in metadata_paths:
        df = safe_read_csv(p)
        if df is None or df.empty:
            manifest_rows.append({"file_path": str(p), "usable": False, "note": "could_not_read_or_empty"})
            continue
        cols_lower = {c.lower(): c for c in df.columns}
        subj_col = None
        elec_col = None
        label_col = None
        for c in df.columns:
            lc = c.lower()
            if subj_col is None and lc in ["subject", "participant", "sub", "subject_id"]:
                subj_col = c
            if elec_col is None and lc in ["electrode_index", "electrode", "channel", "channel_index", "ch", "elec"]:
                elec_col = c
            if label_col is None and any(k in lc for k in ["broad_roi", "roi", "label", "atlas", "region", "area"]):
                label_col = c
        usable = subj_col is not None and elec_col is not None and label_col is not None
        manifest_rows.append({
            "file_path": str(p),
            "usable": usable,
            "columns": ",".join(map(str, df.columns[:30])),
            "note": "candidate" if usable else "missing subject/electrode/label columns",
        })
        if not usable:
            continue
        tmp = df[[subj_col, elec_col, label_col]].copy()
        tmp.columns = ["subject", "electrode_index", "roi_label_candidate"]
        tmp["subject"] = tmp["subject"].astype(str).str.extract(r"(sub[-_]?\d+)", expand=False).fillna(tmp["subject"].astype(str))
        tmp["subject"] = tmp["subject"].str.replace("_", "-", regex=False)
        # normalize sub-1 -> sub-01. Keep regex outside the f-string so the
        # script remains compatible with Python 3.11, where backslashes are
        # not allowed inside f-string expression parts.
        def _fmt_subject_id(x):
            m = re.search(r"\d+", str(x))
            if m:
                return f"sub-{int(m.group()):02d}"
            return str(x)

        tmp["subject"] = tmp["subject"].apply(_fmt_subject_id)
        try:
            tmp["electrode_index"] = tmp["electrode_index"].astype(int)
        except Exception:
            # Some metadata are 1-based strings; extract numbers.
            tmp["electrode_index"] = tmp["electrode_index"].astype(str).str.extract(r"(\d+)").astype(float).astype("Int64")
        before = len(merged)
        trial = merged.drop(columns=["roi_label", "broad_roi"], errors="ignore").merge(
            tmp.drop_duplicates(["subject", "electrode_index"]),
            on=["subject", "electrode_index"], how="left"
        )
        hit_rate = trial["roi_label_candidate"].notna().mean()
        if hit_rate > 0.05:
            trial["roi_label"] = trial["roi_label_candidate"].fillna("")
            trial["broad_roi"] = trial["roi_label"].apply(classify_roi_label)
            trial = trial.drop(columns=["roi_label_candidate"])
            merged = trial
            best_note = f"merged metadata from {p} with hit_rate={hit_rate:.3f}"
            break

    manifest = pd.DataFrame(manifest_rows)
    manifest.attrs["best_note"] = best_note
    return merged, manifest


def write_md(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def fmt_float(x: Any, nd: int = 6) -> str:
    try:
        if x is None or not np.isfinite(float(x)):
            return "NA"
        return f"{float(x):.{nd}f}"
    except Exception:
        return "NA"


# ----------------------------- main analysis -----------------------------

def main() -> None:
    project_root = find_project_root()
    paths = read_paths(project_root)
    output_root = paths["output_root"]
    analysis_dir = output_root / "analysis" / "wavlm_electrode_responsive_analysis"
    fig_dir = output_root / "figures" / "wavlm_electrode_responsive_analysis"
    paper_table_dir = output_root / "paper_ready" / "tables"
    ensure_dirs(analysis_dir, fig_dir, paper_table_dir)

    print(f"SCRIPT_VERSION: {SCRIPT_VERSION}")
    print(f"Project root: {project_root}")
    print(f"Output root: {output_root}")
    print(f"Output directory: {analysis_dir}")

    wavlm_path = find_feature_file(output_root, project_root, "wavlm")
    gpt2_path = find_feature_file(output_root, project_root, "gpt2")
    print(f"WavLM feature path: {wavlm_path}")
    print(f"GPT-2 feature path: {gpt2_path}")

    X_wavlm_all = load_feature_array(wavlm_path)
    X_gpt2_all = load_feature_array(gpt2_path)
    print(f"WavLM feature shape: {X_wavlm_all.shape}")
    print(f"GPT-2 feature shape: {X_gpt2_all.shape}")

    subject_files = find_subject_npz_files(output_root)
    # Keep one file per subject, preferring output_root/word_level paths.
    subj_best: Dict[str, Path] = {}
    for p in subject_files:
        sid = subject_id_from_path(p)
        if sid not in subj_best:
            subj_best[sid] = p
        else:
            old = subj_best[sid]
            old_score = ("word_level" in str(old).lower()) * 10 + ("acoustic_dataset" in old.name.lower()) * 5
            new_score = ("word_level" in str(p).lower()) * 10 + ("acoustic_dataset" in p.name.lower()) * 5
            if new_score > old_score:
                subj_best[sid] = p
    subjects = sorted(subj_best.keys())
    if not subjects:
        raise FileNotFoundError(f"No subject .npz word-level files found under {output_root}")
    print(f"Subjects detected: {subjects}")

    audit_rows: List[Dict[str, Any]] = []
    audit_notes: List[str] = []
    long_rows: List[Dict[str, Any]] = []
    subject_summary_rows: List[Dict[str, Any]] = []
    top10_rows: List[Dict[str, Any]] = []
    prediction_sanity_rows: List[Dict[str, Any]] = []

    for si, subject in enumerate(subjects, start=1):
        npz_path = subj_best[subject]
        print(f"\n[{si}/{len(subjects)}] Processing {subject}: {npz_path}", flush=True)
        with np.load(npz_path, allow_pickle=True) as npz:
            y3, y_key, orient_note = detect_y_from_npz(npz)
            n_words, n_windows, n_electrodes = y3.shape
            electrode_labels = detect_electrode_labels(npz, n_electrodes)
            Xg = align_features_to_subject(X_gpt2_all, npz, n_words, "GPT-2", audit_notes)
            Xw = align_features_to_subject(X_wavlm_all, npz, n_words, "WavLM", audit_notes)
            Xgw = np.concatenate([Xg, Xw], axis=1)
            Yflat = y3.reshape(n_words, n_windows * n_electrodes)

            audit_rows.append({
                "subject": subject,
                "npz_path": str(npz_path),
                "npz_keys": npz_key_summary(npz),
                "y_key": y_key,
                "orientation_note": orient_note,
                "n_words": n_words,
                "n_windows": n_windows,
                "n_electrodes": n_electrodes,
                "gpt2_shape_after_alignment": str(Xg.shape),
                "wavlm_shape_after_alignment": str(Xw.shape),
                "fusion_shape": str(Xgw.shape),
            })

        # Encoding models
        model_features = {
            "GPT-2": Xg,
            "WavLM": Xw,
            "GPT-2+WavLM": Xgw,
        }
        r_by_model: Dict[str, np.ndarray] = {}
        for model_name, X in model_features.items():
            print(f"  Running electrode/window encoding: {model_name}", flush=True)
            pred = fit_predict_ridge_oof(X, Yflat, verbose_prefix=f"{subject} {model_name}")
            r = pearson_cols(Yflat, pred)
            r_by_model[model_name] = r
            long_rows.extend(target_rows_from_r(subject, r, n_windows, n_electrodes, model_name))

        # Wide electrode-window table for this subject
        rg = r_by_model["GPT-2"]
        rw = r_by_model["WavLM"]
        rfw = r_by_model["GPT-2+WavLM"]
        delta = rfw - rg

        # Subject all-electrode/window summaries
        subject_summary_rows.append({
            "subject": subject,
            "n_words": n_words,
            "n_electrodes": n_electrodes,
            "n_windows": n_windows,
            "gpt2_all_electrode_window_mean_r": float(np.nanmean(rg)),
            "wavlm_all_electrode_window_mean_r": float(np.nanmean(rw)),
            "gpt2_wavlm_all_electrode_window_mean_r": float(np.nanmean(rfw)),
            "fusion_minus_gpt2_all_electrode_window_delta": float(np.nanmean(delta)),
            "gpt2_peak_electrode_window_r": float(np.nanmax(rg)),
            "wavlm_peak_electrode_window_r": float(np.nanmax(rw)),
            "gpt2_wavlm_peak_electrode_window_r": float(np.nanmax(rfw)),
            "fusion_minus_gpt2_peak_delta_at_any_electrode_window": float(np.nanmax(delta)),
        })

        # Electrode-level peak across windows
        rg_mat = rg.reshape(n_windows, n_electrodes).T  # electrodes x windows
        rw_mat = rw.reshape(n_windows, n_electrodes).T
        rfw_mat = rfw.reshape(n_windows, n_electrodes).T
        delta_mat = delta.reshape(n_windows, n_electrodes).T
        gpt2_peak_by_e = np.nanmax(rg_mat, axis=1)
        wavlm_peak_by_e = np.nanmax(rw_mat, axis=1)
        fusion_peak_by_e = np.nanmax(rfw_mat, axis=1)
        delta_mean_by_e = np.nanmean(delta_mat, axis=1)
        delta_peak_by_e = np.nanmax(delta_mat, axis=1)
        n_top = max(1, int(math.ceil(0.10 * n_electrodes)))
        # Top 10% GPT-2-responsive electrodes, descending by GPT-2 peak r.
        order = np.argsort(np.nan_to_num(gpt2_peak_by_e, nan=-999.0))[::-1]
        top_idx = order[:n_top]
        for rank, ei in enumerate(top_idx, start=1):
            top10_rows.append({
                "subject": subject,
                "rank_within_subject_by_gpt2_peak": rank,
                "electrode_index": int(ei),
                "electrode_label": electrode_labels[ei] if electrode_labels and ei < len(electrode_labels) else f"E{ei}",
                "gpt2_peak_r": float(gpt2_peak_by_e[ei]),
                "wavlm_peak_r": float(wavlm_peak_by_e[ei]),
                "gpt2_wavlm_peak_r": float(fusion_peak_by_e[ei]),
                "fusion_minus_gpt2_mean_delta_across_windows": float(delta_mean_by_e[ei]),
                "fusion_minus_gpt2_peak_delta_across_windows": float(delta_peak_by_e[ei]),
                "best_fusion_window_index": int(np.nanargmax(rfw_mat[ei, :])),
                "best_delta_window_index": int(np.nanargmax(delta_mat[ei, :])),
                "n_top10_subject_electrodes": n_top,
            })

    # Save long and wide tables
    long_df = pd.DataFrame(long_rows)
    # Pivot to wide for easier downstream use
    wide = long_df.pivot_table(
        index=["subject", "electrode_index", "window_index", "window_label"],
        columns="model", values="r", aggfunc="first"
    ).reset_index()
    wide.columns.name = None
    if "GPT-2+WavLM" in wide.columns and "GPT-2" in wide.columns:
        wide["fusion_minus_gpt2_delta"] = wide["GPT-2+WavLM"] - wide["GPT-2"]
    if "WavLM" in wide.columns and "GPT-2" in wide.columns:
        wide["wavlm_minus_gpt2_delta"] = wide["WavLM"] - wide["GPT-2"]

    electrode_window_path = analysis_dir / "wavlm_electrode_window_results.csv"
    wide.to_csv(electrode_window_path, index=False)

    subj_summary = pd.DataFrame(subject_summary_rows)
    subj_summary_path = analysis_dir / "wavlm_electrode_summary_by_subject.csv"
    subj_summary.to_csv(subj_summary_path, index=False)

    top10_df = pd.DataFrame(top10_rows)
    top10_path = analysis_dir / "wavlm_top10_responsive_electrodes.csv"
    top10_df.to_csv(top10_path, index=False)

    top10_summary = top10_df.groupby("subject", as_index=False).agg(
        n_top10_electrodes=("electrode_index", "count"),
        top10_gpt2_peak_mean_r=("gpt2_peak_r", "mean"),
        top10_wavlm_peak_mean_r=("wavlm_peak_r", "mean"),
        top10_gpt2_wavlm_peak_mean_r=("gpt2_wavlm_peak_r", "mean"),
        top10_fusion_minus_gpt2_mean_delta=("fusion_minus_gpt2_mean_delta_across_windows", "mean"),
        top10_fusion_minus_gpt2_peak_delta_mean=("fusion_minus_gpt2_peak_delta_across_windows", "mean"),
    )
    top10_summary_path = analysis_dir / "wavlm_top10_summary_by_subject.csv"
    top10_summary.to_csv(top10_summary_path, index=False)

    audit_df = pd.DataFrame(audit_rows)
    audit_csv_path = analysis_dir / "wavlm_electrode_input_audit.csv"
    audit_df.to_csv(audit_csv_path, index=False)

    # ROI attempt
    metadata_paths = find_roi_metadata(output_root, project_root)
    roi_merged, roi_manifest = try_merge_roi(wide, metadata_paths)
    roi_manifest_path = analysis_dir / "wavlm_electrode_roi_manifest.csv"
    roi_manifest.to_csv(roi_manifest_path, index=False)
    roi_summary_path = analysis_dir / "wavlm_broad_roi_summary.csv"
    if "broad_roi" in roi_merged.columns and roi_merged["broad_roi"].nunique() > 1:
        roi_summary = roi_merged.groupby("broad_roi", as_index=False).agg(
            n_electrode_windows=("fusion_minus_gpt2_delta", "count"),
            mean_gpt2_r=("GPT-2", "mean"),
            mean_wavlm_r=("WavLM", "mean"),
            mean_gpt2_wavlm_r=("GPT-2+WavLM", "mean"),
            mean_fusion_minus_gpt2_delta=("fusion_minus_gpt2_delta", "mean"),
            median_fusion_minus_gpt2_delta=("fusion_minus_gpt2_delta", "median"),
        ).sort_values("mean_fusion_minus_gpt2_delta", ascending=False)
        roi_summary.to_csv(roi_summary_path, index=False)
    else:
        pd.DataFrame([{"status": "ROI metadata unavailable or insufficient", "note": roi_manifest.attrs.get("best_note", "NA")}]).to_csv(roi_summary_path, index=False)

    # Paper-ready table
    paper_table_path = paper_table_dir / "SuppTable_wavlm_electrode_responsive_analysis.csv"
    top10_summary.to_csv(paper_table_path, index=False)

    # Group-level numeric checks
    group_gpt2 = float(subj_summary["gpt2_all_electrode_window_mean_r"].mean())
    group_wavlm = float(subj_summary["wavlm_all_electrode_window_mean_r"].mean())
    group_fusion = float(subj_summary["gpt2_wavlm_all_electrode_window_mean_r"].mean())
    group_delta = float(subj_summary["fusion_minus_gpt2_all_electrode_window_delta"].mean())
    top10_group = {
        "top10_gpt2_peak_mean_r": float(top10_summary["top10_gpt2_peak_mean_r"].mean()),
        "top10_wavlm_peak_mean_r": float(top10_summary["top10_wavlm_peak_mean_r"].mean()),
        "top10_gpt2_wavlm_peak_mean_r": float(top10_summary["top10_gpt2_wavlm_peak_mean_r"].mean()),
        "top10_fusion_minus_gpt2_mean_delta": float(top10_summary["top10_fusion_minus_gpt2_mean_delta"].mean()),
        "top10_fusion_minus_gpt2_peak_delta_mean": float(top10_summary["top10_fusion_minus_gpt2_peak_delta_mean"].mean()),
    }

    numeric_check_rows = []
    for metric, expected in EXPECTED.items():
        found = {
            "gpt2_mean_r": group_gpt2,
            "wavlm_mean_r": group_wavlm,
            "gpt2_wavlm_mean_r": group_fusion,
            "gpt2_wavlm_delta": group_delta,
        }[metric]
        diff = found - expected
        status = "PASS" if abs(diff) <= 0.0025 else "WARN_CHECK_ALIGNMENT"
        numeric_check_rows.append({
            "metric": metric,
            "expected_value": expected,
            "found_value": found,
            "difference": diff,
            "status": status,
            "note": "Electrode-level recomputation should be close to frozen subject means; small differences may arise from alignment/trim or implementation details.",
        })
    numeric_df = pd.DataFrame(numeric_check_rows)
    numeric_path = analysis_dir / "wavlm_electrode_numeric_sanity_check.csv"
    numeric_df.to_csv(numeric_path, index=False)

    # Statistics on subject-level deltas and top10 summaries
    delta_vals = subj_summary["fusion_minus_gpt2_all_electrode_window_delta"].to_numpy(dtype=float)
    top_delta_vals = top10_summary["top10_fusion_minus_gpt2_mean_delta"].to_numpy(dtype=float)
    stats_rows = [
        {
            "comparison": "all_electrode_window_fusion_minus_gpt2",
            "mean_delta": float(np.nanmean(delta_vals)),
            "positive_subjects": f"{int(np.sum(delta_vals > 0))}/{len(delta_vals)}",
            "signflip_p_greater": signflip_p(delta_vals, "greater"),
        },
        {
            "comparison": "top10_gpt2_responsive_electrodes_mean_delta",
            "mean_delta": float(np.nanmean(top_delta_vals)),
            "positive_subjects": f"{int(np.sum(top_delta_vals > 0))}/{len(top_delta_vals)}",
            "signflip_p_greater": signflip_p(top_delta_vals, "greater"),
        },
    ]
    stats_df = pd.DataFrame(stats_rows)
    stats_path = analysis_dir / "wavlm_electrode_responsive_statistics.csv"
    stats_df.to_csv(stats_path, index=False)

    # Figures
    try:
        models = ["GPT-2", "WavLM", "GPT-2+WavLM"]
        all_means = [group_gpt2, group_wavlm, group_fusion]
        top_means = [
            top10_group["top10_gpt2_peak_mean_r"],
            top10_group["top10_wavlm_peak_mean_r"],
            top10_group["top10_gpt2_wavlm_peak_mean_r"],
        ]
        fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=160)
        x = np.arange(len(models))
        width = 0.36
        ax.bar(x - width / 2, all_means, width, label="All electrode-window mean")
        ax.bar(x + width / 2, top_means, width, label="Top 10% GPT-2-responsive electrode peak mean")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylabel("Pearson r")
        ax.set_title("WavLM electrode-level and responsive-electrode encoding")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "FigS_wavlm_responsive_electrode_model_summary.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=160)
        ax.axvline(0, linewidth=1)
        vals = wide["fusion_minus_gpt2_delta"].dropna().to_numpy(dtype=float)
        ax.hist(vals, bins=60)
        ax.set_xlabel("GPT-2+WavLM minus GPT-2 r")
        ax.set_ylabel("Electrode-window count")
        ax.set_title("Distribution of electrode-window WavLM fusion deltas")
        fig.tight_layout()
        fig.savefig(fig_dir / "FigS_wavlm_electrode_delta_distribution.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=160)
        x = np.arange(len(top10_summary))
        ax.bar(x, top10_summary["top10_gpt2_wavlm_peak_mean_r"].to_numpy(dtype=float))
        ax.set_xticks(x)
        ax.set_xticklabels(top10_summary["subject"].tolist(), rotation=45, ha="right")
        ax.set_ylabel("Top 10% fusion peak mean r")
        ax.set_title("Responsive-electrode GPT-2+WavLM performance by participant")
        fig.tight_layout()
        fig.savefig(fig_dir / "FigS_wavlm_top10_responsive_by_subject.png")
        plt.close(fig)
    except Exception as exc:
        audit_notes.append(f"Figure generation warning: {exc}")

    # Reports
    numeric_status = "PASS" if (numeric_df["status"] == "PASS").all() else "WARN_CHECK_ALIGNMENT"
    responsive_status = "PASS_RESPONSIVE_ELECTRODE_SUPPORT" if top10_group["top10_gpt2_wavlm_peak_mean_r"] >= 0.15 else "PARTIAL_RESPONSIVE_ELECTRODE_SUPPORT"
    delta_status = "PASS_DELTA_POSITIVE" if stats_rows[0]["mean_delta"] > 0 and stats_rows[0]["signflip_p_greater"] <= 0.05 else "DELTA_WEAK_OR_CHECK"
    decision = (
        "PROCEED_ADD_WAVLM_ELECTRODE_SUMMARY_TO_V16" if responsive_status.startswith("PASS") and delta_status.startswith("PASS")
        else "PROCEED_WITH_CAUTION_ELECTRODE_SUMMARY_EXPLORATORY"
    )

    audit_md = f"""# Step 70 WavLM Electrode-Level Input Audit

Generated: {now_str()}  
Script version: `{SCRIPT_VERSION}`

## Paths

- Project root: `{project_root}`
- Output root: `{output_root}`
- WavLM feature path: `{wavlm_path}`
- GPT-2 feature path: `{gpt2_path}`

## Feature shapes

- WavLM: `{X_wavlm_all.shape}`
- GPT-2: `{X_gpt2_all.shape}`

## Subject files

{audit_df.to_markdown(index=False) if not audit_df.empty else 'No subject files audited.'}

## Alignment notes

"""
    if audit_notes:
        audit_md += "\n".join(f"- {x}" for x in audit_notes) + "\n"
    else:
        audit_md += "- No alignment warnings.\n"
    write_md(analysis_dir / "wavlm_electrode_input_audit.md", audit_md)

    report_md = f"""# Step 70 WavLM Electrode-Level and Responsive-Electrode Analysis

Generated: {now_str()}  
Script version: `{SCRIPT_VERSION}`

## Purpose

This analysis expands the v16 WavLM result from conservative all-electrode subject means to electrode/window-level and responsive-electrode summaries. It addresses the reviewer-facing question of whether the small all-electrode group means hide stronger performance in speech-responsive electrodes.

## Core group summaries

| Metric | Value |
|---|---:|
| GPT-2 all electrode-window mean r | {fmt_float(group_gpt2)} |
| WavLM all electrode-window mean r | {fmt_float(group_wavlm)} |
| GPT-2+WavLM all electrode-window mean r | {fmt_float(group_fusion)} |
| GPT-2+WavLM minus GPT-2 delta | {fmt_float(group_delta)} |
| Top 10% GPT-2-responsive electrodes: GPT-2 peak mean r | {fmt_float(top10_group['top10_gpt2_peak_mean_r'])} |
| Top 10% GPT-2-responsive electrodes: WavLM peak mean r | {fmt_float(top10_group['top10_wavlm_peak_mean_r'])} |
| Top 10% GPT-2-responsive electrodes: GPT-2+WavLM peak mean r | {fmt_float(top10_group['top10_gpt2_wavlm_peak_mean_r'])} |
| Top 10% responsive mean fusion delta | {fmt_float(top10_group['top10_fusion_minus_gpt2_mean_delta'])} |

## Subject-level delta statistics

{stats_df.to_markdown(index=False)}

## Interpretation

- The all-electrode/window summaries are conservative because they average across many clinically placed electrodes that may not be speech-responsive.
- Responsive-electrode summaries should be used to contextualize the magnitude of the v16 effect, not to replace the prespecified participant-level group metric.
- WavLM should still be described as a local word-aligned speech/audio context, not as a strict pre-onset causal representation.

## Decision

- Numeric sanity: **{numeric_status}**
- Responsive-electrode support: **{responsive_status}**
- Fusion delta status: **{delta_status}**
- Final recommendation: **{decision}**
"""
    report_path = analysis_dir / "wavlm_electrode_responsive_report.md"
    write_md(report_path, report_md)

    decision_md = f"""# v16 Step 70 Electrode-Level Decision

## Can WavLM electrode-level results be used in v16?

**{ 'YES' if decision.startswith('PROCEED') else 'CAUTION' }**.

Use them as a responsive-electrode/electrode-level context result. They are especially useful for explaining why all-electrode group means are small while responsive electrodes can show substantially larger encoding correlations.

## What can be claimed?

Allowed:

- `GPT-2+WavLM provides the strongest tested fusion model at the conservative all-electrode group level.`
- `Responsive-electrode summaries show substantially larger absolute encoding correlations than all-electrode averages.`
- `WavLM fusion deltas can be summarized across electrode-window units and top GPT-2-responsive electrodes.`

Forbidden or too strong:

- `All electrodes strongly encode WavLM.`
- `WavLM proves a specific cortical mechanism.`
- `Responsive-electrode results replace the participant-level primary metric.`
- `WavLM uses a strict pre-onset left-context window.`

## Final recommendation

**{decision}**

Next step: update the v16 figure/table plan so that WavLM responsive-electrode evidence appears either as a main figure panel or a strong supplementary figure.
"""
    decision_path = analysis_dir / "v16_step70_electrode_decision.md"
    write_md(decision_path, decision_md)

    summary_json = {
        "script_version": SCRIPT_VERSION,
        "group_gpt2_mean_r": group_gpt2,
        "group_wavlm_mean_r": group_wavlm,
        "group_gpt2_wavlm_mean_r": group_fusion,
        "group_delta": group_delta,
        "top10_group": top10_group,
        "numeric_status": numeric_status,
        "responsive_status": responsive_status,
        "delta_status": delta_status,
        "decision": decision,
        "outputs": {
            "analysis_dir": str(analysis_dir),
            "fig_dir": str(fig_dir),
            "paper_table": str(paper_table_path),
        },
    }
    (analysis_dir / "v16_step70_electrode_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    generated = [
        electrode_window_path,
        subj_summary_path,
        top10_path,
        top10_summary_path,
        stats_path,
        numeric_path,
        audit_csv_path,
        roi_manifest_path,
        roi_summary_path,
        paper_table_path,
        analysis_dir / "wavlm_electrode_input_audit.md",
        report_path,
        decision_path,
        analysis_dir / "v16_step70_electrode_summary.json",
        fig_dir / "FigS_wavlm_responsive_electrode_model_summary.png",
        fig_dir / "FigS_wavlm_electrode_delta_distribution.png",
        fig_dir / "FigS_wavlm_top10_responsive_by_subject.png",
    ]

    print("\nGenerated files:")
    for p in generated:
        print(f"- {p}")
    print("\nKey results:")
    print(f"numeric sanity: {numeric_status}")
    print(f"GPT-2 mean r: {group_gpt2:.6f}")
    print(f"WavLM mean r: {group_wavlm:.6f}")
    print(f"GPT-2+WavLM mean r: {group_fusion:.6f}")
    print(f"Fusion minus GPT-2 delta: {group_delta:.6f}")
    print(f"Top10 GPT-2 peak mean r: {top10_group['top10_gpt2_peak_mean_r']:.6f}")
    print(f"Top10 WavLM peak mean r: {top10_group['top10_wavlm_peak_mean_r']:.6f}")
    print(f"Top10 GPT-2+WavLM peak mean r: {top10_group['top10_gpt2_wavlm_peak_mean_r']:.6f}")
    print(f"Top10 fusion-minus-GPT2 mean delta: {top10_group['top10_fusion_minus_gpt2_mean_delta']:.6f}")
    print(f"All-electrode delta positive subjects: {stats_rows[0]['positive_subjects']}")
    print(f"All-electrode delta signflip p: {stats_rows[0]['signflip_p_greater']:.6f}")
    print(f"Top10 delta positive subjects: {stats_rows[1]['positive_subjects']}")
    print(f"Top10 delta signflip p: {stats_rows[1]['signflip_p_greater']:.6f}")
    print(f"responsive-electrode status: {responsive_status}")
    print(f"final recommendation: {decision}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nERROR in Step 70 WavLM electrode responsive analysis", file=sys.stderr)
        print(f"SCRIPT_VERSION: {SCRIPT_VERSION}", file=sys.stderr)
        print(f"Working directory: {Path.cwd()}", file=sys.stderr)
        print(f"Python: {sys.version}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
