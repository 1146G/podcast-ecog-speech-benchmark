# Step 67 WavLM acoustic control

## Purpose

This control tests whether the GPT-2+WavLM residual gain remains after adding low-level acoustic features to the baseline. The key contrast is GPT-2+Acoustic+WavLM minus GPT-2+Acoustic.

## Key results

- Acoustic-control status: `PASS_WAVLM_REMAINS_AFTER_ACOUSTIC_CONTROL`.
- GPT-2 group mean r: `0.033781`.
- GPT-2+Acoustic group mean r: `0.034930`.
- GPT-2+WavLM group mean r: `0.041967`.
- GPT-2+Acoustic+WavLM group mean r: `0.042574`.
- Direct WavLM fusion delta over GPT-2: `0.008186`; positive `8/9`; sign-flip p `0.00789921`.
- Acoustic delta over GPT-2: `0.001150`; positive `7/9`; sign-flip p `0.0315968`.
- Core WavLM-after-acoustic delta: `0.007643`; positive `8/9`; sign-flip p `0.0079992`; FDR p `0.013332`.
- Triple delta over GPT-2: `0.008793`; positive `8/9`; sign-flip p `0.00739926`.
- Final recommendation: `PROCEED_WAVLM_ACOUSTIC_CONTROL_SUPPORTED_PENDING_HIGH_ERROR_PROFILE`.

## Subject-level statistics

| contrast | mean_delta | sem_delta | positive_subjects | n_subjects | paired_t_p | wilcoxon_p | signflip_permutation_p | fdr_p_across_core_deltas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| delta_gpt2_acoustic_over_gpt2 | 0.0011496 | 0.000396658 | 7 | 9 | 0.0199465 | 0.0390625 | 0.0315968 | 0.0315968 |
| delta_gpt2_wavlm_over_gpt2 | 0.00818645 | 0.00144856 | 8 | 9 | 0.000480617 | 0.0078125 | 0.00789921 | 0.013332 |
| delta_wavlm_over_gpt2_acoustic | 0.00764347 | 0.00121814 | 8 | 9 | 0.000239232 | 0.0078125 | 0.0079992 | 0.013332 |
| delta_acoustic_over_gpt2_wavlm | 0.000606608 | 0.000188216 | 7 | 9 | 0.0121855 | 0.0273438 | 0.0213979 | 0.0267473 |
| delta_triple_over_gpt2 | 0.00879306 | 0.00159224 | 8 | 9 | 0.000558775 | 0.0078125 | 0.00739926 | 0.013332 |

## Window-level summary

| window_index | window_name | acoustic_mean_r | wavlm_mean_r | gpt2_mean_r | gpt2_acoustic_mean_r | gpt2_wavlm_mean_r | gpt2_acoustic_wavlm_mean_r | delta_gpt2_acoustic_over_gpt2 | delta_gpt2_acoustic_over_gpt2_positive_subjects | delta_gpt2_wavlm_over_gpt2 | delta_gpt2_wavlm_over_gpt2_positive_subjects | delta_wavlm_over_gpt2_acoustic | delta_wavlm_over_gpt2_acoustic_positive_subjects | delta_acoustic_over_gpt2_wavlm | delta_acoustic_over_gpt2_wavlm_positive_subjects | delta_triple_over_gpt2 | delta_triple_over_gpt2_positive_subjects |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0_0.2s | 0.00882814 | 0.0251186 | 0.0202907 | 0.0228565 | 0.0271404 | 0.0291818 | 0.00256575 | 8 | 0.00684967 | 8 | 0.0063253 | 8 | 0.00204138 | 8 | 0.00889105 | 8 |
| 1 | 0.2_0.4s | 0.00826548 | 0.0368842 | 0.0328852 | 0.0341761 | 0.0417775 | 0.0427631 | 0.0012909 | 7 | 0.00889227 | 9 | 0.00858693 | 9 | 0.000985572 | 7 | 0.00987784 | 9 |
| 2 | 0.4_0.6s | 0.00820945 | 0.0407365 | 0.0386791 | 0.038752 | 0.0469933 | 0.0467359 | 7.28237e-05 | 5 | 0.00831418 | 9 | 0.0079839 | 9 | -0.000257456 | 5 | 0.00805673 | 9 |
| 3 | 0.6_0.8s | 0.0117435 | 0.0398674 | 0.0384691 | 0.0390692 | 0.0464858 | 0.0464586 | 0.000600118 | 7 | 0.0080167 | 8 | 0.00738936 | 8 | -2.72185e-05 | 4 | 0.00798948 | 8 |
| 4 | 0.8_1.0s | 0.0150541 | 0.0399492 | 0.0385795 | 0.0397979 | 0.0474389 | 0.0477297 | 0.00121838 | 7 | 0.00885945 | 8 | 0.00793183 | 9 | 0.000290756 | 5 | 0.00915021 | 9 |

## Interpretation guardrails

- A positive WavLM-after-acoustic delta supports WavLM information beyond the low-level acoustic feature set used here.
- This does not prove a specific mechanism such as prosody, phonetics, or speech rate in isolation.
- Step 64c still restricts wording to local word-aligned speech/audio context, not strict pre-onset causal context.
- Step 68 high-error temporal profiling remains pending.
