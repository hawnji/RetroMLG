RetroMLG for Windows
====================

Double-click RetroMLG.exe. Pick a game, then Train, Watch agent, or Play yourself.

- Airstriker (Genesis) works out of the box: its ROM is free and included.
- Other games need your own ROM: put the file in the roms folder, click "Import ROMs...",
  and choose that folder. The file must be the exact dump Stable-Retro expects
  (e.g. "Super Mario Bros. (World)" for SuperMarioBros-Nes).
- Training output goes to runs\<game>\<time>\. "Stop all" stops training and saves the model.
- Best runs are saved as MP4 (or GIF) in runs\<game>\<time>\videos\ while training and
  watching. Change or turn it off with "Record best runs" on the Train and Watch tabs.
  "RetroMLG.exe video-test" writes a test video if you want to check the encoder.
- Add games by putting new config files in configs\<console>\ (see the project README).

Command line (same flags as the Python modules):
    RetroMLG.exe train --config nes/SuperMarioBros-Nes --n-envs 8 --watch
    RetroMLG.exe play --run runs/SuperMarioBros-Nes/<time> --speed 2
    RetroMLG.exe manual --config genesis/Airstriker-Genesis
    RetroMLG.exe import roms
Output from command-line runs is appended to retromlg.log next to the exe.

Keep the whole folder together: RetroMLG.exe needs the _internal folder beside it.
