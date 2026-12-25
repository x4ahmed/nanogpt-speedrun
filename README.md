# NanoGPT speedrun

I tested two ways to train a GPT-2–class model faster on **8 × NVIDIA H100** GPUs. One reduces how many candidate tokens the model scores. The other shortens how far three attention layers look back. Both met the [NanoGPT Track 1](https://github.com/KellerJordan/modded-nanogpt) target of **3.28 or lower** on FineWeb.

| Contribution | Mean training time | Time saved | Mean validation loss |
| :--- | ---: | ---: | ---: |
| [Stratified sampled softmax · #403](https://github.com/KellerJordan/modded-nanogpt/pull/403) | 40.235 → **39.702 s** | **1.32%** | 3.27608 → 3.27670 |
| [Shorter attention windows · #418](https://github.com/KellerJordan/modded-nanogpt/pull/418) | 40.443 → **40.004 s** | **1.09%** | 3.27558 → 3.27648 |

Each row compares [record 92](https://github.com/KellerJordan/modded-nanogpt/pull/360) with one change. I interleaved baseline and modified runs on the same node within each experiment. All 45 runs count. The two savings were measured separately and cannot be added.

## 1. Score fewer tokens at the widest steps

During steps 965–1,106, the baseline scores **24,576** possible outputs per row. I split the loss calculation into three chunks so each can keep every target token within a smaller budget. Each chunk scores **8,192** outputs. The first 6,144 include all targets and frequent tokens. Another 2,048 are sampled and weighted to represent the remaining vocabulary.

![Each row scores one third as many outputs. Across 18 modified and 9 baseline runs, mean training time fell by 0.533 seconds.](docs/figures/softmax.png)

[PR #403](https://github.com/KellerJordan/modded-nanogpt/pull/403) · [Sampling code](https://github.com/x4ahmed/nanogpt-speedrun/blob/8cc2da958893ce754a16dc0c09ff4efc1f4cc119/track_1_short/stratified_softmax.py) · [Method, logs and reproduction](https://github.com/x4ahmed/nanogpt-speedrun/tree/8cc2da958893ce754a16dc0c09ff4efc1f4cc119/records/track_1_short/2026-11-15_StratifiedSoftmaxTail)

## 2. Shorten attention where it stays local

On the RTX 5090, I found that layers **0, 2 and 5** placed 85–89% of their attention within the most recent 64 tokens. I limited those layers to **64 tokens** for the first 1,107 steps, then widened the window to **128** for the final 87 steps and validation. Every other layer kept its original window.

![The baseline window grows to 384 tokens. Capping it at 64 then 128 saved 0.439 seconds on average across 12 modified and 6 baseline runs.](docs/figures/attention.png)

[PR #418](https://github.com/KellerJordan/modded-nanogpt/pull/418) · [Window schedule](https://github.com/x4ahmed/nanogpt-speedrun/blob/60482403f0a93c285d8e133c853e6b186c9818fc/track_1_short/config.py) · [Method, logs and reproduction](https://github.com/x4ahmed/nanogpt-speedrun/tree/60482403f0a93c285d8e133c853e6b186c9818fc/records/track_1_short/2026-12-06_PairedWindowScheduleOn92)

## Explore the experiments

`main` keeps the RTX 5090 research code and indexes the experiment histories. To reproduce an H100 result, use the linked version for that experiment. The [figure script](docs/figures/figures.py) reads the original logs from Git history.

[RTX 5090 softmax trials](docs/vocab-prune.md) · [Architecture experiments](docs/phase4.md) · [All branches](https://github.com/x4ahmed/nanogpt-speedrun/branches/all)

Research by [Ahmed Mohamed](https://github.com/x4ahmed), built on [Keller Jordan and contributors’ modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). [Original README](README.upstream.md) · [MIT license](LICENSE)
