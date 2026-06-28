# v16 Final Claim Hierarchy

## Strongest claim

WavLM-large, a local word-aligned speech/audio representation, provides the strongest tested residual gain beyond GPT-2 for PodcastECoG encoding.

## Main-text claims

- GPT-2 remains the primary transcript-only baseline.
- WavLM-large improves GPT-2 at the participant-level all-electrode metric: delta `0.008186`, 8/9 participants, FDR `p=0.008279`.
- WavLM control analyses support local word-audio alignment and contribution beyond low-level acoustic features.
- Responsive-electrode summaries show larger absolute correlations and contextualize the conservative all-electrode means.

## Supplementary claims

- Llama3.1 layer4 is an alternative contemporary decoder-LM transcript representation, not a stronger text baseline.
- WavLM also improves Llama3.1 layer4: delta `0.010289`, 8/9 participants, signflip `p=0.003100`.
- CLAP-family audio-text models show smaller reliable complementarity.
- High-error temporal analyses are exploratory / partial.

## Forbidden claims

- Do not write that Llama3.1 outperforms GPT-2.
- Do not write that Llama3.1 is a stronger text baseline.
- Do not write strict pre-onset causal WavLM context.
- Do not write that WavLM high-error improvement alone is significant.
- Do not recommend HuBERT, Whisper, Mistral, Qwen, or additional model expansion for this version.