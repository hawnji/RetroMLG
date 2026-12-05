RetroMLG for Windows
====================

Double-click RetroMLG.exe. Everything is done with buttons; hover over any setting (or its (?))
for an explanation.
The first time, a welcome screen explains the buttons and offers the New game wizard or a free
demo game. "Help (F1)" (bottom row) lists every hotkey and shows the version number; mention it
when you report a problem. If something goes wrong, a popup says what happened and how to fix it
("Copy details" copies the technical part).

New game?  Click "New game wizard..." (top right). It walks you through:
  1. Add the game: pick your ROM file (or drag it onto the window).
  2. Where each try starts: play, press F5 at the spot, close the game.
  3. Rewards: set them up, or skip and let the AI learn by curiosity.
  4. Start training.

The main window
- Game: pick what to play. "Add ROMs..." adds games from ROM files or .zips; you can also drag
  ROM files onto the window, or onto RetroMLG.exe itself. The exact original dump of a known game
  (e.g. "Super Mario Bros. (World)") comes with a ready-made setup. Any other version (another region,
  a multicart, a hack) is added as a custom game: it starts at power-on and has no rewards yet, so make
  a start state with F5 and use curiosity or Edit rewards. A popup explains the steps.
- Edit rewards...: what the AI gets points for and when a try ends, as a form. "Find values by
  playing..." opens the game with the RAM inspector to find lives/score/position (F8 sends them back).
  "Find rewards for me..." does that for you: play a minute (or let it press random buttons), then tick
  the score, progress and lives it found, or click "Pick for me". "Find rewards by itself" on the Train
  tab does the same automatically before training a game that has no rewards yet.
- Start at: the game's normal start, a level, or a save state you made with F5 while playing.
- Train tab: pick a Preset (Quick test, Normal run, Watch it learn, Overnight training) or set things
  yourself, then Start training. "More options" has the fine-tuning settings. "Continue from" keeps
  training an earlier run. "Save as preset..." keeps your own settings for next time.
- Watch agent tab: pick a trained run and checkpoint, then Watch. Graphs shows reward over time.
- Play yourself tab: play the game. F5 save state, F9 load it, F2 RAM inspector, F1 show values.
- Stop all: stops everything; training saves the AI first.
- RetroMLG remembers your last settings for each game (in launcher_settings.json).

Where things are saved
- Training runs: runs\<game>\<time>\ (best-run videos in its videos folder). "Open runs folder".
- Custom games (ROMs added without a ready-made setup): custom_games\<game>\. Delete a folder there
  to remove that game.
- Save states: states\<game>\. Game settings and rewards: configs\<console>\<game>.json.

Command line (optional): "Show command" on each tab shows the exact command a button runs, e.g.
    RetroMLG.exe train --config nes/SuperMarioBros-Nes --n-envs 8 --watch
Output from command-line runs is appended to retromlg.log next to the exe.

Keep the whole folder together: RetroMLG.exe needs the _internal folder beside it.
