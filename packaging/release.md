## Choose your Windows download

- **CPU** — Download `RetroMLG-windows.zip` and extract it to a writable folder.

Open **RetroMLG.exe** inside the extracted folder. Keep your previous installation until you have backed up your runs, ROMs, custom games and states.

## What's new in 0.5.0

**Platformer** trains a separate AI to run and jump. Choose a primary starting save and optionally add difficult sections for practice. Existing AI saves keep their original controls.

- Check rewards against idle, random, running and jumping trials before training.
- Reward new ground and checkpoints, detect repeated loops, and retry after death or five seconds without progress.
- Increase exploration on plateaus and recover the best tested policy after sustained regression.
- Compare distance, idle time, deaths and completions in Progress. Find the strongest evaluated save under Manage saves.

Use the platform game on the combination cartridge. Other games need compatible controls, a calibrated world X value and lives. See the [benchmark and limitations](https://github.com/hawnji/RetroMLG/blob/v0.5.0/docs/platformer-0.5.0.md).

This release includes the Windows CPU build.
