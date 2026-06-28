# PodcastECoG Speech Representation Benchmark

This repository contains public analysis scripts, derived summary tables, and
figure source files supporting a PodcastECoG speech encoding manuscript.

The repository is intentionally lightweight:

- Raw ECoG data are **not** distributed here. Obtain the PodcastECoG dataset
  from the original data release and cite the original dataset paper.
- Large intermediate feature matrices are **not** uploaded because of storage
  constraints and model/data licensing considerations.
- Model weights are **not** uploaded. Scripts use public model identifiers such
  as GPT-2, WavLM-large, CLAP-family models, Wav2Vec2, and Llama 3.1 where
  relevant.
- No Hugging Face token, API key, raw audio, raw ECoG file, or private local
  path should be committed to this repository.

## Main analyses

The package includes scripts and summary outputs for:

- GPT-2 transcript baseline analyses.
- WavLM-large speech representation and GPT-2+WavLM fusion analyses.
- CLAP-family audio-text complementarity analyses.
- Wav2Vec2 legacy speech-control summaries.
- Llama 3.1 boundary analyses.
- WavLM temporal-shift controls.
- Acoustic-control analyses.
- Exploratory high-error analyses.
- WavLM layer probe.
- Electrode-stratified WavLM gain analysis.
- Paper figure/table generation.

## Basic reproduction outline

1. Download the public PodcastECoG dataset from the original data release.
2. Create a local config from `configs/paths.template.yaml`.
3. Install dependencies with `pip install -r requirements.txt`.
4. Run analysis scripts from `scripts/` as needed.

This repository does **not** promise one-command full reproduction of all raw
feature extraction, because several analyses depend on large intermediate
feature matrices and public model downloads. The included scripts, derived
summary outputs, and figure/table source files are intended to support
transparent inspection and partial reproduction of the reported analyses.

## Repository layout

- `scripts/`: public-safe analysis and figure/table scripts.
- `configs/`: path configuration template.
- `paper_figures/`: final and supplementary figure files.
- `paper_tables/`: main paper tables.
- `supplementary_tables/`: supplementary CSV/XLSX tables.
- `analysis_outputs/`: small summary CSV/MD outputs.
- `docs/`: availability and citation notes.

## Citation

If you use this repository, please cite the associated manuscript and the
original PodcastECoG dataset release. See `docs/CITATION_NOTE.md`.
