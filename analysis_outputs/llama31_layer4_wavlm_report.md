# Step 72 Llama3.1 layer4 + WavLM fusion check

## Purpose

This supplementary check asks whether WavLM-large also provides residual gain beyond an alternative contemporary decoder-LM transcript representation, Llama-3.1-8B layer 4 mean pooling. It does not replace the v16 GPT-2/WavLM mainline.

## Core results

| model        |   group_mean_r |   group_sem | role                                  | interpretation                                                                                 |
|:-------------|---------------:|------------:|:--------------------------------------|:-----------------------------------------------------------------------------------------------|
| Llama4       |      0.0258132 |  0.00450422 | alternative transcript representation | Contemporary decoder-LM layer4 representation; not a stronger text baseline than GPT-2 here.   |
| WavLM        |      0.0365112 |  0.00625146 | speech/audio representation           | Strong speech representation using existing WavLM-large features.                              |
| Llama4+WavLM |      0.0361026 |  0.00590289 | supplementary fusion check            | Tests whether WavLM complementarity extends beyond GPT-2 to an alternative transcript feature. |
| GPT2         |      0.0337807 |  0.00584027 | v16 text baseline                     | Primary text-only baseline used in the v16 mainline.                                           |
| GPT2+WavLM   |      0.0419672 |  0.00690643 | v16 main fusion model                 | Primary v16 fusion result; not replaced by this supplementary check.                           |

## Delta statistics

| comparison                    |   mean_delta |   positive_subjects |   n_subjects |   signflip_p | interpretation                                                                       |
|:------------------------------|-------------:|--------------------:|-------------:|-------------:|:-------------------------------------------------------------------------------------|
| Llama4+WavLM_minus_Llama4     |   0.0102894  |                   8 |            9 |   0.00309969 | WavLM residual gain beyond the alternative Llama3.1 layer4 transcript representation |
| GPT2+WavLM_minus_GPT2         |   0.00818645 |                   8 |            9 |   0.00309969 | Reference v16 mainline WavLM gain over GPT-2                                         |
| Llama4_minus_GPT2             |  -0.00796754 |                   0 |            9 |   1          | Boundary condition: Llama3.1 layer4 does not replace GPT-2 if negative               |
| Llama4+WavLM_minus_GPT2+WavLM |  -0.00586458 |                   0 |            9 |   1          | Direct comparison of alternative fusion with the v16 GPT-2+WavLM mainline            |

## Interpretation

- Llama4+WavLM minus Llama4: mean delta `0.010289`, positive subjects `8/9`, sign-flip p `0.003100`.
- GPT-2+WavLM minus GPT-2 reference delta: `0.008186`.
- Llama4 minus GPT-2: `-0.007968`. This should be described as a boundary condition, not as a stronger text baseline.
- Llama4+WavLM minus GPT-2+WavLM: `-0.005865`.

## Writing recommendation

- Place this result in Supplementary as a robustness / boundary-condition analysis.
- Safe wording: WavLM also provides residual gain beyond an alternative Llama3.1 layer-4 transcript representation if the Llama4+WavLM delta is positive in most participants.
- Do not claim that Llama3.1 outperforms GPT-2, that Llama3.1 is a stronger text baseline, or that this replaces the v16 GPT-2+WavLM result.