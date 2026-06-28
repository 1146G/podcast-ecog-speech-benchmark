# Exploratory WavLM-large layer probe

This is an internal sanity check only. It tests two pre-specified layers rather than scanning all layers.

- Model: `microsoft/wavlm-large`
- Tested layers: `[6, 12]`
- Existing final-layer reference is included for context when available.
- Layer indexing: `hidden_states[0]` is the convolutional/embedding output; `hidden_states[layer]` is the 1-based transformer layer output.
- Pooling: mean over valid time frames within the same word-aligned audio clips used by the current WavLM analysis.
- Attempts: `['extracted_layer_06', 'extracted_layer_12']`

## Group summary

| feature_name                        | layer    |   n_subjects |   group_mean_r |   group_median_r |   group_sem_r |   group_mean_max_r |   group_mean_top10_channel_max_r |
|:------------------------------------|:---------|-------------:|---------------:|-----------------:|--------------:|-------------------:|---------------------------------:|
| gpt2_plus_wavlm_large_final_layer24 | final/24 |            9 |      0.0419672 |        0.043755  |    0.00690643 |           0.463096 |                         0.292389 |
| gpt2_plus_wavlm_large_layer06       | 6        |            9 |      0.0385288 |        0.0408178 |    0.00668379 |           0.435844 |                         0.27469  |
| gpt2_plus_wavlm_large_layer12       | 12       |            9 |      0.0421274 |        0.0446033 |    0.00653955 |           0.463146 |                         0.291975 |
| wavlm_large_final_layer24           | final/24 |            9 |      0.0365112 |        0.0367546 |    0.00625146 |           0.44421  |                         0.274068 |
| wavlm_large_layer06                 | 6        |            9 |      0.028759  |        0.0298446 |    0.00528688 |           0.396272 |                         0.233001 |
| wavlm_large_layer12                 | 12       |            9 |      0.0368193 |        0.0378014 |    0.00567118 |           0.442662 |                         0.269919 |

- Best WavLM-only among these rows: `wavlm_large_layer12` with group mean r = `0.036819`.
- Best GPT-2+WavLM fusion among these rows: `gpt2_plus_wavlm_large_layer12` with group mean r = `0.042127`.

## Interpretation guardrail

Do not replace the current manuscript result with a best layer based on this exploratory probe without a separate layer-selection control or a full layer-profile correction. If useful, this can be reported only as supplementary robustness/exploration.