# From SFT to RLHF on human preferences

[Read the research note](paper/Switch.pdf) · [Validation](out/dev.csv) · [Locked decision](out/decision.json) · [Held-out scores](out/test.csv) · [Batch checks](out/rfperm.csv)

The question at each checkpoint is whether a single additional block of 128 prompts should be supervised with existing winning summaries, used for policy optimization with a separately learned human-preference reward, or deferred. The experiment is a local fork from a common SFT trajectory. The RL branch never consumes the winner of the current update block. No retraining decision uses test-set accuracy. Neither task directly measures fresh human judgments of new text.

## Reproduction on a clean Ubuntu 24.04 CPU instance

From this repository root on the experiment branch run

```bash
bash switch/run.sh
bash switch/verify.sh
(cd switch/out && sha256sum -c SHA256SUMS)
```

The second step installs R dependencies and the unchanged local RFPerm R package in an isolated library. The first step creates a Python venv, verifies two public comparison files and five public model assets, and fits the reward model, a supervised adapter and local policy forks. A full run requires disk space for the environment and several GB of RAM. Computation time and session metadata vary by machine. A clean session uses no tokens or paid inference. The original preference files, generated text, caches, intermediate weights and author or worker IDs stay off the branch. Recreate the paper from the saved results with two pdflatex passes on paper/Switch.tex. The tables in the note summarize the recorded run.

## Files and choices

- features.py uses a salted deterministic order and the first usable comparison per ID. The official comparison parquet revision is a4d82a1068e43c8edee69c452a7e763722bd5496. The exact Pythia checkpoint is cf967c0a9a04383db6f7b1108d86b2962634b4ac. See out/sources.sha256 for verification. For each eligible post use the first 30 and final context tokens with a TL;DR marker for a total of 64. Use the first 16 tokens of both candidates. The archived rating is a judgment on the full pair. Worker, policy, note and confidence fields never enter the predictor. Cached features are computed with frozen weights. Only the RM training block determines the scaler and token partition.
- train.py uses a fixed SFT path. At 128, 256, 512 and 1024 viewed examples each of two policies is copied. Each update resets AdamW and processes sixteen batches of eight prompts. The same posts go to both arms within each fork. Later checkpoints follow supervised updates. Independent rollout seeds are averaged within each post for generation, with no extra effective test cases. One exact expectation suffices for the finite choice action. The full-vocabulary probability calculation serves as an independent check of the compressed adapter.
- The local training gate requires the lower confidence bound of the human preference accuracy difference to exceed 0.01 vs supervised updating and 0 vs freezing. The approximate paired normal bound uses 0.05 / 16 per one-sided contrast across two tasks, four checkpoints and two comparisons. For generation, mean preferred-prefix negative log likelihood may rise by at most 0.05 nats per token vs SFT. These margins are exploratory operating assumptions. The decision is serialized and hashed before held-out scoring. The held-out intervals are descriptive, pointwise 95% intervals. plus and minus count posts where seed-averaged credit increases and decreases.
- monitor.R calls RFPerm::permTest_ with a sign-aligned upper tail, 9,999 sampled permutations and ties included. Reference and incoming losses are computed before the next update. An increase flags a batch for investigation. It does not select a policy. The R checks reconstruct the aggregate comparisons from the per-post traces.
- out/rollouts.csv stores counts and reward summaries only. out/timing.csv records elapsed time inside the update functions, excluding shared downloads, feature extraction and reward training. The two arms have matched prompt counts and optimizer steps, with different runtime and label requirements.

## Follow-up

After the original test, the next 1,400 eligible valid2 posts were reserved for two planned choice contrasts. The earlier 2,400 and all training and development prompts stayed in the exclusion sets. Run `bash switch/confirm.sh` from the repository root to reproduce the check separately. The script creates working copies under replica, keeps the original run intact, checks validation decisions, then compares 256 and 512 against both alternatives. See [paired counts](replica/out/confirmation.csv) and [all descriptive scores](replica/out/test.csv). The two studies reuse training data, so their rollout counts should not be added as independent generations.

## Sources

[OpenAI feedback data and splits](https://github.com/openai/summarize-from-feedback#human-feedback-data) · [OpenAI license](https://github.com/openai/summarize-from-feedback/blob/master/LICENSE) · [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) · [RLOO background](https://arxiv.org/abs/2402.14740)
