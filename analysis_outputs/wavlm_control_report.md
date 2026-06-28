# WavLM control report

- Selected model: `microsoft/wavlm-large`.
- WavLM group mean r: `0.036511`.
- GPT-2+WavLM group mean r: `0.041967`; delta over GPT-2 `0.008186`.
- CLAP minus WavLM high-error benefit: `-0.014832`.

## Statistics

| comparison                       |    mean_a |    mean_b |   mean_delta |   positive_subjects |   n_subjects |   paired_t_p |   wilcoxon_p |   signflip_permutation_p |      fdr_p |
|:---------------------------------|----------:|----------:|-------------:|--------------------:|-------------:|-------------:|-------------:|-------------------------:|-----------:|
| WavLM vs Acoustic                | 0.0365112 | 0.0104201 |   0.0260911  |                   9 |            9 |  3.52802e-05 |   0.00390625 |               0.00269973 | 0.0040496  |
| WavLM vs Wav2Vec2                | 0.0365112 | 0.019486  |   0.0170251  |                   9 |            9 |  1.11371e-05 |   0.00390625 |               0.00269973 | 0.0040496  |
| WavLM vs CLAP1.0                 | 0.0365112 | 0.0261713 |   0.0103399  |                   9 |            9 |  4.1602e-05  |   0.00390625 |               0.00269973 | 0.0040496  |
| GPT-2+WavLM vs GPT-2             | 0.0419672 | 0.0337807 |   0.00818645 |                   8 |            9 |  0.000480617 |   0.0078125  |               0.00689931 | 0.00827917 |
| GPT-2+CLAP1.0 vs GPT-2+WavLM     | 0.0373311 | 0.0419672 |  -0.00463606 |                   0 |            9 |  0.000202354 |   0.00390625 |               0.00269973 | 0.0040496  |
| CLAP vs WavLM high-error benefit | 0.0118246 | 0.0266563 |  -0.0148317  |                   2 |            9 |  0.0304412   |   0.0546875  |               0.0438956  | 0.0438956  |

## Interpretation

WavLM also provided complementary information, indicating that part of the CLAP1.0 effect may reflect stronger speech representations rather than audio-text alignment alone.
