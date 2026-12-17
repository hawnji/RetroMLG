# Training comparison on Windows with an RTX 4090

Continuous with CUDA averaged **660 steps/s**, up 19.3% over Standard with CUDA and 89.7% over Standard on CPU. Smooth on CPU cut time lost to long display gaps by 78% at a 5.6% throughput cost. Smooth keeps standard PPO update timing. Continuous can use a policy one batch behind and is experimental.

| Device | Mode | Steps/s | Change vs same-device Standard | Longest gap (ms) | Excess (s) | Evaluation reward |
|---|---|---:|---:|---:|---:|---:|
| CPU | standard | 347.9 | 0.0% | 408 | 4.228 | -9.11 |
| CPU | smooth | 328.3 | -5.6% | 256 | 0.914 | -9.11 |
| CPU | continuous | 546.6 | 57.1% | 42 | 0.000 | -5.56 |
| CUDA | standard | 553.4 | 0.0% | 80 | 0.000 | -8.33 |
| CUDA | smooth | 548.3 | -0.9% | 36 | 0.000 | -8.33 |
| CUDA | continuous | 660.0 | 19.3% | 43 | 0.000 | -5.56 |

Each cell averages three runs. Longest gap averages the maximum interval between gameplay draws in each run. Excess sums the portion of each interval over 100 ms. These exclude time before the first and after the last gameplay draw. SDL used a dummy display with a 30 fps cap. These measure delivery to the viewer, not physical screen refresh or input latency. Buffered playback can lag live play.

| Device | Mode | CPU % | Process tree RAM (MiB) | GPU % | VRAM (GiB) |
|---|---|---:|---:|---:|---:|
| CPU | standard | 11.5 | 2877 | 5.3 | 2.29 |
| CPU | smooth | 14.8 | 2884 | 8.4 | 2.34 |
| CPU | continuous | 18.0 | 2913 | 5.4 | 2.27 |
| CUDA | standard | 10.0 | 2843 | 28.7 | 2.31 |
| CUDA | smooth | 10.1 | 2844 | 27.0 | 2.32 |
| CUDA | continuous | 12.0 | 2856 | 13.4 | 2.27 |

CPU, GPU and VRAM readings include other applications. Summed resident memory may count shared pages multiple times. Sampling approximately every 0.7 seconds can miss peaks.

## Method

Run `python -m src.tools.benchmark --out benchmark-results` in a CUDA-enabled source environment with Airstriker available. Append `--devices cpu` for CPU only. Use a fresh output directory for each comparison. [All 18 measurements](benchmark-0.3.0.csv) include per-seed evaluation returns.

- Airstriker on Genesis, Level1, PyTorch 2.9.1+cu128 for both devices, two CPU threads, recording off, live viewer enabled.
- One warmup per device. Rotate mode order across seeds 11, 22 and 33. Each run collects 4,096 steps across two emulators, 128 steps each per batch, 16 batches with four PPO epochs each. The updates column counts epochs. Timing includes the last learner update and excludes environment creation and final serialization.
- Each saved policy played three stochastic evaluation episodes on CPU with seeds 70–72 and a 1,200-step limit. Higher reward is better. All means were negative. This short test shows throughput and playback behavior. Establishing a learning advantage would require longer runs across multiple games and more seeds.
