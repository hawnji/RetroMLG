RetroMLG for Windows
====================

Double-click RetroMLG.exe and choose Airstriker to try the included game.
Use Add game for your ROMs or ZIP files. Press F1 for keyboard controls.

Play game    Enter starts, arrows move, Z and X are action buttons.
Train new AI or Continue AI
             Pick a saved position or play to a new starting point. Press F5 in the game
             to save and return. Confirm the position before training. Esc cancels capture.
             Start with Balanced and 10 minutes. Space pauses training, Esc hides the live view.
             The timer keeps counting during pauses. Save and stop finishes early.
Manage saves Rename and pin AIs, watch checkpoints, branch from an earlier save or back up a run.
             Extract your own ZIP under runs/ without replacing any existing game/run folders.
             Keep your game files separately. The launcher remembers names and pins locally.
Performance  Click any meter for 1, 5 or 15 minutes of hardware readings and training speed.
             Live progress opens charts for reward and attempt length.
Watch AI     Pick a saved AI to watch it play. Progress shows its training history.
AI goals     Choose scoring, exploration or a guided target. Use Smart Scan for new games.
             In Teach by playing press F6 at the start and F7 at the finish. Pick a changed
             value and check the target. Test for 30 seconds, then Apply goal.
             Progress shows completion rate, best progress and fastest finish.
Standard     Wait for each learning update (default).
Smooth       Buffer the picture while learning. Playback can lag the game.
Continuous   Play while learning from the last batch. Experimental, can change learning quality.
Platformer   Start a separate rightward running and jumping AI. Choose the main starting
             save and optional practice saves. Check and train tests movement before training.
             See Progress for distance and failures. Find Best tested under Manage saves.
Advanced     Open the full controls and logs. Simple mode returns to your games.

The top bar shows usage across the computer. N/A means the driver cannot report a reading.
Auto device uses NVIDIA CUDA when the build and driver support it, otherwise CPU.
Other applications can also use the GPU.
Light uses one player and skips video recording. Balanced uses up to four players.
Maximum uses up to 16 players. These presets estimate capacity and do not impose hard limits.

New game?  Click "Setup wizard". It walks you through:
  1. Add the game: pick your ROM file (or drag it onto the window).
  2. Where each try starts: play, press F5 at the spot, close the game.
  3. Rewards: set them up, or skip and let the AI learn by curiosity.
  4. Start training.

Advanced mode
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
