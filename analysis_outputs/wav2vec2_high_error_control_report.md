# Wav2Vec2 high-error control

Primary metric: relative MSE improvement on held-out test electrodes for words selected as high-error using disjoint GPT-2 selection electrodes.

- Mean CLAP high-error benefit across windows: `0.005585`.
- Mean Wav2Vec2 high-error benefit across windows: `-0.001916`.
- Mean CLAP minus Wav2Vec2 high-error difference: `0.007502`.
- Windows where CLAP exceeds Wav2Vec2 with sign-flip p < .05: `['0.0_0.2s', '0.2_0.4s', '0.4_0.6s', '0.6_0.8s', '0.8_1.0s']`.
- If Wav2Vec2 remains weak while CLAP is positive, the result supports a distinctive contribution from audio-text aligned representations. If Wav2Vec2 matches CLAP, the claim should broaden to real-audio speech representation complementarity.

## Statistics

|   window_id | window_label   | condition                      |   mean_delta |   sem_delta |   positive_subjects |   n_subjects |   paired_t_p |   wilcoxon_p |   signflip_permutation_p |
|------------:|:---------------|:-------------------------------|-------------:|------------:|--------------------:|-------------:|-------------:|-------------:|-------------------------:|
|           0 | 0.0_0.2s       | clap_high_error_benefit        |  0.00309573  | 0.0023655   |                   6 |            9 |  0.226979    |   0.203125   |               0.220978   |
|           0 | 0.0_0.2s       | clap_high_minus_low            |  0.0147461   | 0.00402869  |                   9 |            9 |  0.00639866  |   0.00390625 |               0.00349965 |
|           0 | 0.0_0.2s       | clap_minus_wav2vec2_high_error |  0.00617125  | 0.000969863 |                   9 |            9 |  0.000217559 |   0.00390625 |               0.00349965 |
|           0 | 0.0_0.2s       | wav2vec2_high_error_benefit    | -0.00307552  | 0.00231868  |                   4 |            9 |  0.221317    |   0.425781   |               0.229577   |
|           0 | 0.0_0.2s       | wav2vec2_high_minus_low        |  0.012481    | 0.00222752  |                   9 |            9 |  0.000508395 |   0.00390625 |               0.00349965 |
|           1 | 0.2_0.4s       | clap_high_error_benefit        |  0.00445806  | 0.00440333  |                   7 |            9 |  0.340971    |   0.25       |               0.327167   |
|           1 | 0.2_0.4s       | clap_high_minus_low            |  0.0218076   | 0.00738407  |                   7 |            9 |  0.0183321   |   0.0195312  |               0.0158984  |
|           1 | 0.2_0.4s       | clap_minus_wav2vec2_high_error |  0.00479458  | 0.00135755  |                   8 |            9 |  0.00771168  |   0.0195312  |               0.0169983  |
|           1 | 0.2_0.4s       | wav2vec2_high_error_benefit    | -0.000336515 | 0.00318171  |                   5 |            9 |  0.918372    |   0.910156   |               0.946205   |
|           1 | 0.2_0.4s       | wav2vec2_high_minus_low        |  0.0229066   | 0.00533611  |                   9 |            9 |  0.00264148  |   0.00390625 |               0.00349965 |
|           2 | 0.4_0.6s       | clap_high_error_benefit        |  0.00590358  | 0.0037845   |                   7 |            9 |  0.157395    |   0.164062   |               0.156384   |
|           2 | 0.4_0.6s       | clap_high_minus_low            |  0.026825    | 0.00736989  |                   9 |            9 |  0.00659082  |   0.00390625 |               0.00349965 |
|           2 | 0.4_0.6s       | clap_minus_wav2vec2_high_error |  0.0078799   | 0.00155558  |                   9 |            9 |  0.000970305 |   0.00390625 |               0.00349965 |
|           2 | 0.4_0.6s       | wav2vec2_high_error_benefit    | -0.00197632  | 0.00405344  |                   5 |            9 |  0.638937    |   0.820312   |               0.815318   |
|           2 | 0.4_0.6s       | wav2vec2_high_minus_low        |  0.0210928   | 0.00446997  |                   9 |            9 |  0.00150453  |   0.00390625 |               0.00349965 |
|           3 | 0.6_0.8s       | clap_high_error_benefit        |  0.00691407  | 0.00310879  |                   7 |            9 |  0.0568231   |   0.0742188  |               0.0624938  |
|           3 | 0.6_0.8s       | clap_high_minus_low            |  0.0331357   | 0.0111404   |                   9 |            9 |  0.0177524   |   0.00390625 |               0.00349965 |
|           3 | 0.6_0.8s       | clap_minus_wav2vec2_high_error |  0.00894089  | 0.00251912  |                   8 |            9 |  0.00751806  |   0.0078125  |               0.00759924 |
|           3 | 0.6_0.8s       | wav2vec2_high_error_benefit    | -0.00202683  | 0.00351183  |                   5 |            9 |  0.579718    |   0.734375   |               0.565143   |
|           3 | 0.6_0.8s       | wav2vec2_high_minus_low        |  0.0241599   | 0.00563448  |                   9 |            9 |  0.00265903  |   0.00390625 |               0.00349965 |
|           4 | 0.8_1.0s       | clap_high_error_benefit        |  0.00755477  | 0.00359555  |                   7 |            9 |  0.0688147   |   0.128906   |               0.0836916  |
|           4 | 0.8_1.0s       | clap_high_minus_low            |  0.033598    | 0.0102056   |                   9 |            9 |  0.0109872   |   0.00390625 |               0.00349965 |
|           4 | 0.8_1.0s       | clap_minus_wav2vec2_high_error |  0.00972133  | 0.00196005  |                   9 |            9 |  0.00110726  |   0.00390625 |               0.00349965 |
|           4 | 0.8_1.0s       | wav2vec2_high_error_benefit    | -0.00216655  | 0.00306744  |                   4 |            9 |  0.500048    |   0.734375   |               0.589541   |
|           4 | 0.8_1.0s       | wav2vec2_high_minus_low        |  0.0284737   | 0.00838419  |                   9 |            9 |  0.00941441  |   0.00390625 |               0.00349965 |

## Warnings

No missing inputs.
