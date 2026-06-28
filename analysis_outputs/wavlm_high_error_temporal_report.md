# Step 68 WavLM high-error temporal profile report

This analysis tests whether the WavLM residual gain beyond GPT-2 is larger on responses that GPT-2 predicts poorly. High- and low-error words are defined from GPT-2 out-of-fold errors on a selection subset of GPT-2-responsive electrodes, and WavLM benefits are evaluated on disjoint test electrodes.

## Final decision

- High-error temporal status: `PARTIAL_POSITIVE_BUT_NOT_STRONGLY_SIGNIFICANT`
- Final recommendation: `PROCEED_WITH_CAUTION_REPORT_AS_EXPLORATORY`
- Aggregate high-error WavLM benefit: `0.012436` (7/9 positive, p `0.307`)
- Aggregate high-minus-low WavLM difference: `0.050669` (9/9 positive, p `0.005099`)
- Aggregate acoustic-controlled high-error WavLM benefit: `0.011663` (7/9 positive, p `0.3215`)
- Strongest high-minus-low window: `0.8_1.0s` (delta `0.065747`)
- FDR-supported high-minus-low windows: `0.0_0.2s;0.2_0.4s;0.4_0.6s;0.6_0.8s;0.8_1.0s`

## Window-level statistics

| condition | condition_label | mean_delta | median_delta | sem_delta | positive_subjects | n_subjects | paired_t_p | wilcoxon_p | signflip_permutation_p | window_id | window_label | metric | fdr_p_across_window_conditions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| acoustic_controlled_high_error_wavlm_benefit | Acoustic-controlled high-error WavLM benefit | 0.007565 | 0.0108638 | 0.00660744 | 7 | 9 | 0.285337 | 0.203125 | 0.263174 | 0 | 0.0_0.2s | relative_mse_improvement | 0.358873 |
| acoustic_controlled_high_error_wavlm_benefit | Acoustic-controlled high-error WavLM benefit | 0.00862953 | 0.0218506 | 0.0127001 | 7 | 9 | 0.516004 | 0.203125 | 0.538146 | 1 | 0.2_0.4s | relative_mse_improvement | 0.552945 |
| acoustic_controlled_high_error_wavlm_benefit | Acoustic-controlled high-error WavLM benefit | 0.0136153 | 0.0300889 | 0.0141842 | 7 | 9 | 0.365219 | 0.164062 | 0.362664 | 2 | 0.4_0.6s | relative_mse_improvement | 0.450073 |
| acoustic_controlled_high_error_wavlm_benefit | Acoustic-controlled high-error WavLM benefit | 0.0179756 | 0.026821 | 0.0101983 | 7 | 9 | 0.115985 | 0.128906 | 0.123988 | 3 | 0.6_0.8s | relative_mse_improvement | 0.174358 |
| acoustic_controlled_high_error_wavlm_benefit | Acoustic-controlled high-error WavLM benefit | 0.0105297 | 0.0232126 | 0.0123729 | 7 | 9 | 0.419494 | 0.203125 | 0.423958 | 4 | 0.8_1.0s | relative_mse_improvement | 0.481114 |
| acoustic_controlled_high_vs_low_difference | Acoustic-controlled high - low WavLM benefit | 0.0282331 | 0.0297646 | 0.00689453 | 9 | 9 | 0.00346156 | 0.00390625 | 0.0039996 | 0 | 0.0_0.2s | relative_mse_improvement_difference | 0.0143423 |
| acoustic_controlled_high_vs_low_difference | Acoustic-controlled high - low WavLM benefit | 0.0372705 | 0.0431339 | 0.0119332 | 7 | 9 | 0.0141588 | 0.0195312 | 0.0150985 | 1 | 0.2_0.4s | relative_mse_improvement_difference | 0.0239976 |
| acoustic_controlled_high_vs_low_difference | Acoustic-controlled high - low WavLM benefit | 0.0534354 | 0.0536941 | 0.0108465 | 9 | 9 | 0.00115453 | 0.00390625 | 0.0039996 | 2 | 0.4_0.6s | relative_mse_improvement_difference | 0.0143423 |
| acoustic_controlled_high_vs_low_difference | Acoustic-controlled high - low WavLM benefit | 0.060942 | 0.0607796 | 0.00986298 | 9 | 9 | 0.000265481 | 0.00390625 | 0.0039996 | 3 | 0.6_0.8s | relative_mse_improvement_difference | 0.0143423 |
| acoustic_controlled_high_vs_low_difference | Acoustic-controlled high - low WavLM benefit | 0.0616602 | 0.0600857 | 0.0110288 | 9 | 9 | 0.000515729 | 0.00390625 | 0.0039996 | 4 | 0.8_1.0s | relative_mse_improvement_difference | 0.0143423 |
| acoustic_controlled_low_error_wavlm_benefit | Acoustic-controlled low-error WavLM benefit | -0.0206681 | -0.0191353 | 0.00668868 | 2 | 9 | 0.0148891 | 0.0195312 | 0.0159984 | 0 | 0.0_0.2s | relative_mse_improvement | 0.0239976 |
| acoustic_controlled_low_error_wavlm_benefit | Acoustic-controlled low-error WavLM benefit | -0.028641 | -0.0225454 | 0.00910693 | 1 | 9 | 0.0137022 | 0.0078125 | 0.00869913 | 1 | 0.2_0.4s | relative_mse_improvement | 0.0156584 |
| acoustic_controlled_low_error_wavlm_benefit | Acoustic-controlled low-error WavLM benefit | -0.0398201 | -0.0354454 | 0.0111336 | 1 | 9 | 0.00722419 | 0.0078125 | 0.00869913 | 2 | 0.4_0.6s | relative_mse_improvement | 0.0156584 |
| acoustic_controlled_low_error_wavlm_benefit | Acoustic-controlled low-error WavLM benefit | -0.0429664 | -0.0410155 | 0.00853344 | 0 | 9 | 0.0010078 | 0.00390625 | 0.00309969 | 3 | 0.6_0.8s | relative_mse_improvement | 0.0143423 |
| acoustic_controlled_low_error_wavlm_benefit | Acoustic-controlled low-error WavLM benefit | -0.0511305 | -0.0384485 | 0.0115388 | 0 | 9 | 0.00219354 | 0.00390625 | 0.00309969 | 4 | 0.8_1.0s | relative_mse_improvement | 0.0143423 |
| high_error_wavlm_benefit | High-error WavLM benefit | 0.00722151 | 0.0101377 | 0.00645251 | 7 | 9 | 0.295539 | 0.25 | 0.29937 | 0 | 0.0_0.2s | relative_mse_improvement | 0.396225 |
| high_error_wavlm_benefit | High-error WavLM benefit | 0.00868337 | 0.0249207 | 0.0127808 | 7 | 9 | 0.516053 | 0.203125 | 0.552945 | 1 | 0.2_0.4s | relative_mse_improvement | 0.552945 |
| high_error_wavlm_benefit | High-error WavLM benefit | 0.0139908 | 0.032567 | 0.014248 | 7 | 9 | 0.354884 | 0.164062 | 0.376562 | 2 | 0.4_0.6s | relative_mse_improvement | 0.450073 |
| high_error_wavlm_benefit | High-error WavLM benefit | 0.0200474 | 0.02976 | 0.0107853 | 7 | 9 | 0.100119 | 0.128906 | 0.10339 | 3 | 0.6_0.8s | relative_mse_improvement | 0.150082 |
| high_error_wavlm_benefit | High-error WavLM benefit | 0.0122376 | 0.0299872 | 0.0132886 | 7 | 9 | 0.384027 | 0.164062 | 0.380062 | 4 | 0.8_1.0s | relative_mse_improvement | 0.450073 |
| high_vs_low_wavlm_difference | High - low WavLM benefit | 0.0299086 | 0.0324044 | 0.00726709 | 9 | 9 | 0.00336447 | 0.00390625 | 0.00509949 | 0 | 0.0_0.2s | relative_mse_improvement_difference | 0.0143423 |
| high_vs_low_wavlm_difference | High - low WavLM benefit | 0.0387991 | 0.0473004 | 0.0115907 | 7 | 9 | 0.0101187 | 0.0195312 | 0.0159984 | 1 | 0.2_0.4s | relative_mse_improvement_difference | 0.0239976 |
| high_vs_low_wavlm_difference | High - low WavLM benefit | 0.0554687 | 0.0546786 | 0.0113086 | 9 | 9 | 0.00118628 | 0.00390625 | 0.00509949 | 2 | 0.4_0.6s | relative_mse_improvement_difference | 0.0143423 |
| high_vs_low_wavlm_difference | High - low WavLM benefit | 0.0634197 | 0.0651267 | 0.0101494 | 9 | 9 | 0.000246078 | 0.00390625 | 0.00509949 | 3 | 0.6_0.8s | relative_mse_improvement_difference | 0.0143423 |
| high_vs_low_wavlm_difference | High - low WavLM benefit | 0.0657471 | 0.0653498 | 0.0118664 | 9 | 9 | 0.000546961 | 0.00390625 | 0.00509949 | 4 | 0.8_1.0s | relative_mse_improvement_difference | 0.0143423 |
| low_error_wavlm_benefit | Low-error WavLM benefit | -0.022687 | -0.022521 | 0.00668101 | 0 | 9 | 0.00941948 | 0.00390625 | 0.00419958 | 0 | 0.0_0.2s | relative_mse_improvement | 0.0143423 |
| low_error_wavlm_benefit | Low-error WavLM benefit | -0.0301157 | -0.0237639 | 0.00933912 | 1 | 9 | 0.0121535 | 0.0078125 | 0.00789921 | 1 | 0.2_0.4s | relative_mse_improvement | 0.015455 |
| low_error_wavlm_benefit | Low-error WavLM benefit | -0.0414778 | -0.0400982 | 0.0112701 | 1 | 9 | 0.00621612 | 0.0078125 | 0.00789921 | 2 | 0.4_0.6s | relative_mse_improvement | 0.015455 |
| low_error_wavlm_benefit | Low-error WavLM benefit | -0.0433723 | -0.0415765 | 0.00847934 | 0 | 9 | 0.000912732 | 0.00390625 | 0.00419958 | 3 | 0.6_0.8s | relative_mse_improvement | 0.0143423 |
| low_error_wavlm_benefit | Low-error WavLM benefit | -0.0535095 | -0.0404285 | 0.0121145 | 0 | 9 | 0.00223546 | 0.00390625 | 0.00419958 | 4 | 0.8_1.0s | relative_mse_improvement | 0.0143423 |
| raw_high_error_wavlm_improvement | Raw high-error WavLM MSE improvement | 0.00752804 | 1.59903e-14 | 0.00752804 | 8 | 9 | 0.346594 | 0.0078125 | 0.00739926 | 0 | 0.0_0.2s | raw_mse_improvement | 0.015455 |
| raw_high_error_wavlm_improvement | Raw high-error WavLM MSE improvement | 0.013585 | 5.28504e-14 | 0.013585 | 8 | 9 | 0.346594 | 0.0117188 | 0.010499 | 1 | 0.2_0.4s | raw_mse_improvement | 0.0174983 |
| raw_high_error_wavlm_improvement | Raw high-error WavLM MSE improvement | 0.0140318 | 1.04799e-13 | 0.0140318 | 8 | 9 | 0.346594 | 0.0078125 | 0.00739926 | 2 | 0.4_0.6s | raw_mse_improvement | 0.015455 |
| raw_high_error_wavlm_improvement | Raw high-error WavLM MSE improvement | 0.0166601 | 1.12506e-13 | 0.0166601 | 8 | 9 | 0.346594 | 0.0117188 | 0.010499 | 3 | 0.6_0.8s | raw_mse_improvement | 0.0174983 |
| raw_high_error_wavlm_improvement | Raw high-error WavLM MSE improvement | 0.0154417 | 1.2608e-13 | 0.0154417 | 8 | 9 | 0.346594 | 0.0078125 | 0.00739926 | 4 | 0.8_1.0s | raw_mse_improvement | 0.015455 |
| raw_high_vs_low_wavlm_difference | Raw high - low WavLM MSE improvement | 0.00663642 | 1.26578e-14 | 0.00663642 | 9 | 9 | 0.346594 | 0.00390625 | 0.0039996 | 0 | 0.0_0.2s | raw_mse_improvement_difference | 0.0143423 |
| raw_high_vs_low_wavlm_difference | Raw high - low WavLM MSE improvement | 0.00932575 | 3.12246e-14 | 0.00932575 | 8 | 9 | 0.346594 | 0.0078125 | 0.00739926 | 1 | 0.2_0.4s | raw_mse_improvement_difference | 0.015455 |
| raw_high_vs_low_wavlm_difference | Raw high - low WavLM MSE improvement | 0.0115054 | 7.77142e-14 | 0.0115054 | 9 | 9 | 0.346594 | 0.00390625 | 0.0039996 | 2 | 0.4_0.6s | raw_mse_improvement_difference | 0.0143423 |
| raw_high_vs_low_wavlm_difference | Raw high - low WavLM MSE improvement | 0.0150748 | 1.02583e-13 | 0.0150748 | 8 | 9 | 0.346594 | 0.0078125 | 0.00739926 | 3 | 0.6_0.8s | raw_mse_improvement_difference | 0.015455 |
| raw_high_vs_low_wavlm_difference | Raw high - low WavLM MSE improvement | 0.0142165 | 1.19868e-13 | 0.0142165 | 9 | 9 | 0.346594 | 0.00390625 | 0.0039996 | 4 | 0.8_1.0s | raw_mse_improvement_difference | 0.0143423 |
| raw_low_error_wavlm_improvement | Raw low-error WavLM MSE improvement | 0.000891617 | -4.97889e-16 | 0.000891617 | 4 | 9 | 0.346594 | 0.910156 | 0.544146 | 0 | 0.0_0.2s | raw_mse_improvement | 0.552945 |
| raw_low_error_wavlm_improvement | Raw low-error WavLM MSE improvement | 0.00425924 | 2.77848e-16 | 0.00425924 | 5 | 9 | 0.346594 | 0.570312 | 0.340066 | 1 | 0.2_0.4s | raw_mse_improvement | 0.437228 |
| raw_low_error_wavlm_improvement | Raw low-error WavLM MSE improvement | 0.00252638 | -2.68266e-15 | 0.00252638 | 4 | 9 | 0.346594 | 0.910156 | 0.427657 | 2 | 0.4_0.6s | raw_mse_improvement | 0.481114 |
| raw_low_error_wavlm_improvement | Raw low-error WavLM MSE improvement | 0.00158528 | -4.43337e-15 | 0.00158528 | 3 | 9 | 0.346594 | 1 | 0.459354 | 3 | 0.6_0.8s | raw_mse_improvement | 0.504169 |
| raw_low_error_wavlm_improvement | Raw low-error WavLM MSE improvement | 0.00122521 | -4.98438e-15 | 0.00122521 | 3 | 9 | 0.346594 | 0.820312 | 0.522848 | 4 | 0.8_1.0s | raw_mse_improvement | 0.552945 |

## Aggregate statistics across windows

| condition | condition_label | mean_delta | median_delta | sem_delta | positive_subjects | n_subjects | paired_t_p | wilcoxon_p | signflip_permutation_p | metric | fdr_p_across_aggregate_conditions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| acoustic_controlled_high_error_wavlm_benefit | Acoustic-controlled high-error WavLM benefit | 0.011663 | 0.0245733 | 0.0110624 | 7 | 9 | 0.322546 | 0.203125 | 0.321468 | relative_mse_improvement | 0.361651 |
| acoustic_controlled_high_vs_low_difference | Acoustic-controlled high - low WavLM benefit | 0.0483082 | 0.0487113 | 0.00951432 | 9 | 9 | 0.000956175 | 0.00390625 | 0.0039996 | relative_mse_improvement_difference | 0.00917908 |
| acoustic_controlled_low_error_wavlm_benefit | Acoustic-controlled low-error WavLM benefit | -0.0366452 | -0.0314177 | 0.00911996 | 0 | 9 | 0.00385115 | 0.00390625 | 0.00309969 | relative_mse_improvement | 0.00917908 |
| high_error_wavlm_benefit | High-error WavLM benefit | 0.0124361 | 0.0261673 | 0.0113329 | 7 | 9 | 0.304418 | 0.203125 | 0.306969 | relative_mse_improvement | 0.361651 |
| high_vs_low_wavlm_difference | High - low WavLM benefit | 0.0506686 | 0.0527096 | 0.00980518 | 9 | 9 | 0.000855716 | 0.00390625 | 0.00509949 | relative_mse_improvement_difference | 0.00917908 |
| low_error_wavlm_benefit | Low-error WavLM benefit | -0.0382325 | -0.0347216 | 0.00926996 | 0 | 9 | 0.00332426 | 0.00390625 | 0.00419958 | relative_mse_improvement | 0.00917908 |
| raw_high_error_wavlm_improvement | Raw high-error WavLM MSE improvement | 0.0134493 | 8.24453e-14 | 0.0134493 | 8 | 9 | 0.346594 | 0.0078125 | 0.00739926 | raw_mse_improvement | 0.0110989 |
| raw_high_vs_low_wavlm_difference | Raw high - low WavLM MSE improvement | 0.0113518 | 6.68139e-14 | 0.0113518 | 9 | 9 | 0.346594 | 0.00390625 | 0.0039996 | raw_mse_improvement_difference | 0.00917908 |
| raw_low_error_wavlm_improvement | Raw low-error WavLM MSE improvement | 0.00209754 | -2.46409e-15 | 0.00209754 | 4 | 9 | 0.346594 | 1 | 0.459054 | raw_mse_improvement | 0.459054 |

## Figures

- `<project_root>\outputs\figures\wavlm_high_error_temporal_profile\FigS_wavlm_high_error_temporal_profile.png`
- `<project_root>\outputs\figures\wavlm_high_error_temporal_profile\FigS_wavlm_high_error_high_minus_low.png`
- `<project_root>\outputs\figures\wavlm_high_error_temporal_profile\FigS_wavlm_high_error_aggregate.png`

## Interpretation guardrails

- A positive high-error benefit supports the idea that WavLM explains GPT-2 residual responses.
- A positive high-minus-low effect supports selectivity for GPT-2 difficult responses.
- This analysis is still not a direct mechanism proof; it should be interpreted together with temporal shift and acoustic-control results.
- WavLM features should continue to be described as local word-aligned speech/audio context, not strict pre-onset left context.
