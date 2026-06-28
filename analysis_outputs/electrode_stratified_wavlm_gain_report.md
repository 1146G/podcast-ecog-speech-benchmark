# Electrode-stratified WavLM gain analysis

Input file: `<project_root>\outputs\analysis\wavlm_electrode_responsive_analysis\wavlm_electrode_window_results.csv`

This analysis uses existing electrode/window encoding results only. It does not refit models, extract features, modify raw data, modify manuscripts, or generate DOCX/PDF files.

## Definition

- GPT-2 responsiveness: per-electrode maximum GPT-2 Pearson r across response windows within each subject.
- WavLM gain: per-electrode maximum GPT-2+WavLM Pearson r minus per-electrode maximum GPT-2 Pearson r.
- Stratification: within each subject, electrodes were sorted by GPT-2 responsiveness and split into Bottom 25%, Middle 50%, and Top 25%.

## Stratum summary

| stratum    |   n_subjects |   total_electrodes |   mean_electrode_count |   gpt2_mean_r |   gpt2_wavlm_mean_r |   wavlm_gain_delta_r |   subject_level_mean_delta |   positive_subjects | positive_subjects_label   |   signflip_p_greater |
|:-----------|-------------:|-------------------:|-----------------------:|--------------:|--------------------:|---------------------:|---------------------------:|--------------------:|:--------------------------|---------------------:|
| Top 25%    |            9 |                313 |                34.7778 |    0.154662   |           0.184131  |          0.0294687   |                0.0294687   |                   9 | 9/9                       |           0.00119988 |
| Middle 50% |            9 |                642 |                71.3333 |    0.0330973  |           0.0334728 |          0.000375524 |                0.000375524 |                   5 | 5/9                       |           0.337566   |
| Bottom 25% |            9 |                313 |                34.7778 |    0.00657696 |           0.0111201 |          0.00454309  |                0.00454309  |                   9 | 9/9                       |           0.00119988 |

## Responsiveness vs gain

- Pooled Pearson r: `0.709472`, p = `1.25587e-194`
- Pooled Spearman rho: `0.253851`, p = `4.26018e-20`

## Core interpretation

- Top 25% electrodes: mean WavLM gain delta r = `0.029469`, positive subjects = `9/9`, sign-flip p = `0.00119988`.
- Middle 50% electrodes: mean WavLM gain delta r = `0.000376`, positive subjects = `5/9`, sign-flip p = `0.337566`.
- Bottom 25% electrodes: mean WavLM gain delta r = `0.004543`, positive subjects = `9/9`, sign-flip p = `0.00119988`.

The stratified pattern helps explain why all-electrode averages are modest: WavLM fusion gains are larger among electrodes that are already more responsive to the GPT-2 transcript baseline.
