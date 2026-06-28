# Step 66 WavLM temporal-shift control

## Purpose

This analysis tests whether the GPT-2+WavLM residual gain depends on local word-audio alignment. WavLM feature rows are shifted relative to transcript words while the ECoG responses and GPT-2 features remain fixed. The GPT-2 baseline is rerun on the same shift-trimmed word set.

## Key results

- Alignment status: `PASS_ALIGNMENT_SUPPORT`.
- Peak status: `SHIFT0_IS_GROUP_MAX`.
- Shift 0 delta over trimmed GPT-2: `0.008041`; positive subjects `8/9`; sign-flip p `0.00849915`.
- Strongest tested shift: `+0` words; delta `0.008041`.
- Shift 0 minus far-shift mean (±10/±20): `0.012296`; positive subjects `8/9`; sign-flip p `0.0079992`.
- Final recommendation: `PROCEED_WAVLM_ALIGNMENT_SUPPORTED_PENDING_ACOUSTIC_AND_HIGH_ERROR_CONTROLS`.

## Per-shift statistics

| shift_words | wavlm_shift_single_mean_r | gpt2_wavlm_shift_mean_r | group_delta_over_gpt2_trimmed | positive_subjects | n_subjects | n_valid_words_after_trim | paired_t_p | wilcoxon_p | signflip_permutation_p | fdr_p_across_shifts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| -20 | -0.000545735 | 0.0304836 | -0.00314173 | 1 | 9 | 5094 | 0.0107049 | 0.0390625 | 0.0224978 | 0.0309344 |
| -10 | -0.00339423 | 0.0288859 | -0.00473948 | 0 | 9 | 5094 | 8.19313e-05 | 0.00390625 | 0.00339966 | 0.0120988 |
| -5 | 0.00170514 | 0.0308182 | -0.00280717 | 2 | 9 | 5094 | 0.00809013 | 0.0195312 | 0.0168983 | 0.0270259 |
| -2 | 0.0134347 | 0.0328729 | -0.000752458 | 5 | 9 | 5094 | 0.466605 | 1 | 0.492051 | 0.541256 |
| -1 | 0.030161 | 0.0377788 | 0.00415352 | 9 | 9 | 5094 | 0.00172284 | 0.00390625 | 0.00439956 | 0.0120988 |
| 0 | 0.0362635 | 0.0416659 | 0.0080406 | 8 | 9 | 5094 | 0.000628007 | 0.0078125 | 0.00849915 | 0.0186981 |
| 1 | 0.0257854 | 0.0368304 | 0.00320505 | 8 | 9 | 5094 | 0.00966134 | 0.0195312 | 0.0171983 | 0.0270259 |
| 2 | 0.0205887 | 0.0352559 | 0.00163053 | 7 | 9 | 5094 | 0.114117 | 0.164062 | 0.116588 | 0.142497 |
| 5 | 0.0078632 | 0.0329071 | -0.00071827 | 2 | 9 | 5094 | 0.654383 | 0.164062 | 0.692831 | 0.692831 |
| 10 | -0.0016395 | 0.0296957 | -0.0039296 | 0 | 9 | 5094 | 5.54451e-06 | 0.00390625 | 0.00379962 | 0.0120988 |
| 20 | -0.00333787 | 0.028416 | -0.00520935 | 0 | 9 | 5094 | 9.66291e-05 | 0.00390625 | 0.00439956 | 0.0120988 |

## Alignment contrasts

| contrast | mean_delta | positive_subjects | n_subjects | paired_t_p | wilcoxon_p | signflip_permutation_p |
| --- | --- | --- | --- | --- | --- | --- |
| shift0_minus_far_mean_abs10_abs20 | 0.0122956 | 8 | 9 | 0.000150003 | 0.0078125 | 0.0079992 |
| shift0_minus_near_mean_abs1_abs2 | 0.00598144 | 9 | 9 | 0.000786278 | 0.00390625 | 0.00329967 |
| shift0_is_subject_best_shift_count | 0.888889 | 8 | 9 |  |  |  |

## Interpretation guardrails

- A zero or near-zero peak supports local word-audio alignment, but does not prove millisecond-precise timing.
- Because Step 64c allowed only `local word-aligned speech/audio context`, this result should not be described as strict pre-onset causal evidence.
- If far shifts remain similarly strong, WavLM should be treated cautiously until additional leakage/alignment controls are reviewed.
