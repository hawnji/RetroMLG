## Choose your Windows download

- **CPU** — Download `RetroMLG-windows.zip` and extract it to a writable folder.
- **NVIDIA CUDA** — Download every `RetroMLG-CUDA.7z.00*` part into the same folder. Use 7-Zip to extract the **.001** file. Keep all the parts together until extraction finishes.

Open **RetroMLG.exe** inside the extracted folder. Keep your previous installation until you have backed up your runs, ROMs, custom games and states.

## What's new in 0.3.0

- A simpler game library, setup wizard and save manager with backups and checkpoint branching.
- Choose a saved starting point or play to a position and press F5 before training.
- Standard training remains the default. Smooth buffers playback. Continuous (beta) learns in the background while the next batch plays.
- Guided goals, milestone rewards, a 30-second scoring test and progress reports. In Teach by playing, press F6 to mark the start and F7 to finish.
- Live CPU, RAM, GPU and VRAM graphs, training speed and improved graph window handling.

Continuous on an RTX 4090 averaged 660 steps/s in short Airstriker tests, 19% faster than Standard on the same GPU. The policy can lag one batch. Longer runs are needed to compare learning quality. [Benchmark and methodology](https://github.com/hawnji/RetroMLG/blob/v0.3.0/docs/benchmark-0.3.0.md)
