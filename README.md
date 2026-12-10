# RetroMLG

Reinforcement-learning agents for retro consoles (NES, Game Boy, SNES, Genesis) via
[Stable-Retro](https://github.com/Farama-Foundation/stable-retro) + Stable-Baselines3 PPO, plus a manual play mode.
Agent and human play through the same env layer, and rewards come from per-game JSON configs.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -r requirements.txt
pytest -q          # runs fully without any ROM (uses Airstriker, a free ROM bundled with Stable-Retro)
```

## Windows app (no Python needed)

Download `RetroMLG-windows.zip` from the latest GitHub Release (or, within a day of a manual
**windows-exe** run, from that run's Artifacts; they are deleted after 1 day to save GitHub storage), unzip it anywhere, and double-click `RetroMLG.exe`. From source, `python -m src.app`
opens the same launcher. Everything works from buttons; hover over any setting for help.

- **New game wizard...**: add a ROM, make a starting save state, set up rewards (or skip and use curiosity),
  start training.
- **Add ROMs...** (or drag ROM files / zips onto the window or onto `RetroMLG.exe`): imports them and says per
  file whether it matched.
- **Edit rewards...**: a form for the game's config: RAM values (with *Find values by playing...*, which opens
  the RAM inspector), reward rules in plain words ("When lives goes down: -25 points"), end-of-try conditions,
  curiosity. Saves `configs/<console>/<Game>.json` (keeps a `.bak` of the original).
  *Find rewards for me...* spots the score, progress and lives itself (see "Reward finder" below).
- **Train / Watch agent / Play yourself** tabs expose every command-line option, with built-in presets
  (*Quick test*, *Normal run*, *Watch it learn*, *Overnight training*; *Watch best*, *Fast replay*...) and
  *Save as preset...* for your own. Rarely-needed options sit under *More options*. *Show command* shows the
  exact command a button runs.
- Settings are remembered per game in `launcher_settings.json` (gitignored).
- **Look** (bottom right): *Arcade night* (default), *Console shell* or *Studio*. Switches right away and is
  remembered. Fonts ship in `src/ui/fonts` (SIL Open Font License); colours live in `src/ui/theme.py`.
- **First start**: a welcome screen explains the buttons and offers the wizard or the free Airstriker demo
  (Help → About → *Show the welcome screen again* brings it back).
- **Help (F1)**: getting started, every hotkey (training/watch windows, Play yourself, RAM inspector) and the
  version. The version also shows in the title bar and bottom-right corner.
- **Errors** pop up in plain words with a fix tip and, where it helps, a fix button (*Add ROMs...* for a
  missing ROM); *Show details* / *Copy details* has the technical part (`src/ui/errors.py`).

Releases: bump `VERSION` in `src/version.py`, then push a matching tag (`v0.2.0`). The exe shows the tag, or
"0.1.0 (test build abc1234)" for on-demand builds.

`configs/`, `roms/`, `runs/` and `states/` sit next to the exe. The same commands work from a terminal:
`RetroMLG.exe train --config nes/SuperMarioBros-Nes --n-envs 8 --watch` (also `play`, `manual`, `import`,
`graphs`, and `ui-test`, which opens every launcher window once as a smoke test).

Stable-Retro has no Windows wheels, so CI cross-compiles one with MinGW
(`packaging/build_stable_retro_wheel.sh`), then `packaging/build_windows.ps1` runs PyInstaller with CPU-only
PyTorch. Push a `v*` tag to attach the zip to a release.

## ROMs

ROMs aren't included. In the launcher click **Add ROMs...** (or drag files onto it). From a terminal, files or
folders both work:

```bash
python -m src.tools.import_roms roms/
```

Stable-Retro matches them by SHA-1: the exact dump it expects (e.g. *Super Mario Bros. (World)* for
`SuperMarioBros-Nes-v0`) comes with its RAM map and scenario. **Any other ROM** of a supported console
(another region, a multicart like *Super Mario Bros. + Duck Hunt*, a hack, homebrew) is added as a
*custom game* in `custom_games/<Name>-<Console>-v0/` (next to the exe in the Windows build). It plays and
trains straight away, but boots from power-on and has no rewards: make a start state (F5), then use
curiosity or set up rewards with the RAM inspector. If the file name looks like a known game that has a
config, the launcher offers to copy its rewards (only useful if the RAM layout matches: check with F1).

## Train

```bash
# Milestone game: Super Mario Bros (NES), 8 emulators in parallel, live tiled view
python -m src.agents.train --config nes/SuperMarioBros-Nes --n-envs 8 --timesteps 2000000 --watch

# No ROM needed: Airstriker (Genesis)
python -m src.agents.train --config genesis/Airstriker-Genesis --n-envs 4 --timesteps 200000 --watch
```

- `--n-envs 1..16` parallel emulators (one process each). More envs = more steps/second, up to your CPU core count.
- `--watch` shows every env tiled in one window. Keys: `SPACE` pause, `H` hide screens (full speed), `V` cycle views, `ESC` close the window (training keeps going).
- `--view grid|spotlight|solo`: `spotlight` shows the best running instance (highest score this episode) large with the rest small beside it; `solo` shows only that one.
- `--reset-mode continuous|sync`: `continuous` (default) restarts each instance as soon as it fails. `sync` lets every instance play until it fails (finished ones wait, greyed out), then restarts them all together. Waiting instances' idle steps are dropped from the PPO update (logged as `rollout/trained_fraction`), so sync mode doesn't pollute training, but it does spend some steps idle.
- `--record mp4|gif|both|off` (default `mp4`): each time an episode beats the best return so far, it is saved as a video in `runs/<game>/<time>/videos/best_<step>_R<return>.mp4`, at real-time speed and 2x size. Only the newest 5 are kept (`--record-keep N`, 0 keeps all). Encoding runs in the background with the ffmpeg that ships in `imageio-ffmpeg`, so nothing else needs installing. GIFs are capped at 15 fps and get large for long episodes.
- Training always runs as fast as the CPU allows; `--watch-fps` only caps redraws. `--frame-skip N` makes each agent action cover more frames.
- Ctrl+C saves and exits.

### Resume

```bash
python -m src.agents.train --resume runs/SuperMarioBros-Nes/<timestamp> --timesteps 500000   # 500k MORE steps
python -m src.agents.train --resume runs/SuperMarioBros-Nes/<timestamp> --checkpoint 300000
python -m src.agents.train --resume path/to/any_model.zip --config nes/SuperMarioBros-Nes
```

Resuming a run's latest model keeps going in the same run dir: step count, checkpoints and graphs continue
(a resumed session logs to `monitor/resume-<time>/` and `logs/progress-resume-<time>.csv`). Resuming an older
checkpoint branches into a new run dir (its `args.json` records `resumed_from`), so the original run stays intact.
`--n-envs`, `--view`, `--reset-mode` and `--watch` can differ from the original session.

### Curiosity (games without a reward config)

Any game you've imported can train before you write a config: use `retro:<StableRetroId>`. With no reward
rules, training switches on curiosity (Random Network Distillation): the agent is rewarded for reaching
screens it hasn't seen much, and an episode ends when Stable-Retro's built-in scenario says game over.

```bash
python -m src.agents.train --config retro:Airstriker-Genesis-v0 --n-envs 4 --watch   # untuned game
python -m src.agents.train --config nes/SuperMarioBros-Nes --curiosity mix             # config reward + novelty
```

- `--curiosity auto|off|mix|only`: `auto` (default) is `only` for games without reward rules and `off` otherwise. Or set `"reward": {"curiosity": "mix"}` in a config.
- `--curiosity-coef` scales the novelty bonus (default 1). The bonus is normalised, so 0.1 to 1 works for most games in `mix`.
- `monitor/` and `rollout/ep_rew_mean` still log the game's own config reward, so you can see whether exploring helps. The novelty side is logged as `rnd/int`, `rnd/int_raw` and `rnd/loss`; its state is saved as `rnd.pt` and reloaded by `--resume`.
- The launcher lists imported games without a config as `retro:...` and has a Curiosity option on the Train tab.

### Reward finder (score, progress and lives found for you)

`src/rewards/auto_find.py` records the game's RAM every frame, either while you play (*Play to show it*) or
while random buttons are pressed (*Let it explore by itself*), plus a short run with no buttons pressed so values
that change on their own (timers) are left out. It then ranks:

- **score**: only ever goes up, in round jumps (10, 50, 200), also as decimal digits per byte (`d6`);
- **progress**: keeps reaching new highs while a direction is held and goes on for screens; a page + position
  pair like Mario's `x_page * 256 + x_screen` is found by matching the page's +1 with the position wrapping;
- **lives**: a small number that drops by exactly 1 a few times (bonus when the game ends at its lowest or the
  player is sent back at the same moment). Countdowns that tick at a fixed rate are left out;
- **level** (never picked automatically): goes up by exactly 1 a few times and stays.

Suggest and confirm: the launcher shows each guess with a graph and how sure it is; tick and *Add ticked
rewards*. Fully automatic: *Pick for me*, the wizard's "find rewards by itself" choice, or `train --auto-rewards`
(only for a game with no reward rules). Automatic picks are marked `"auto": true` and use the `record` op
(points only for beating this try's best, clipped per step), so going back and forth can't be farmed, and
curiosity is set to `mix` in case a guess is wrong. On Airstriker, the user's Mario and Sonic, random play
alone finds the same score/lives/position addresses as the hand-made configs (Mario: `0x07DD d6`, `0x075A`,
and the camera's or Mario's page + x; Sonic: `0xD008` x and `0xFE26` score).

```bash
python -m src.app find-rewards --config nes/SuperMarioBros-Nes                  # suggestions only
python -m src.app find-rewards --config nes/SuperMarioBros-Nes --apply auto     # and write the sure ones
python -m src.agents.train --config retro:Airstriker-Genesis-v0 --auto-rewards
```

Outputs go to `runs/<game>/<timestamp>/`: `config.json` (snapshot), `args.json`, `monitor/` (per-env episode CSVs),
`logs/` (progress.csv + TensorBoard: `tensorboard --logdir runs`), `checkpoints/`, `final_model.zip`.

## Watch a trained agent

```bash
python -m src.agents.play --run runs/SuperMarioBros-Nes/<timestamp> --n-envs 4 --speed 2
```

`--speed 1` is real time, `0` uncapped. In the window: `+`/`-` change speed, `0` uncapped, `SPACE` pause, `V` cycle views.
`--view`, `--reset-mode` and `--record` work as in training (Watch videos are saved in the run's `videos/` folder as `watch_<time>_...`) (e.g. `--n-envs 9 --view spotlight --reset-mode sync`).
`--checkpoint 300000` watches the checkpoint at (or just below) that step count, `--checkpoint final` the final
model; the default is the most trained one. `--list` prints every saved model of the run.

## Training graphs

```bash
python -m src.tools.graphs --run runs/SuperMarioBros-Nes/<timestamp>          # live window
python -m src.tools.graphs --run runs/SuperMarioBros-Nes/<timestamp> --text   # summary in the terminal
```

Episode reward and episode length over timesteps (faint dots = single episodes, line = rolling average),
refreshed every 2 s while the run trains, with resumed sessions marked. Hover for values. It reads the run's
monitor CSVs and needs only tkinter, so it works in the exe too. Source installs also get TensorBoard logs
(losses, entropy etc.): `tensorboard --logdir runs`.

## Manual mode

```bash
python -m src.manual.manual_play --config nes/SuperMarioBros-Nes
```

Arrows = D-pad, `Z` = B, `X` = A, `Enter` = START, `Right Shift` = SELECT/MODE (`C`, `A/S/D`, `Q/W` for C, Y/X/Z, L/R).
`R` reset, `SPACE` pause, `+`/`-`/`0` speed, `F1` toggle live RAM vars. The overlay shows the same reward the agent gets,
so it's the quickest way to check a reward config.

### Save states: start training at a specific level or section

Play to the spot you want, press `F5`: it's saved as `states/<game>/save-01.state` (then `save-02`, ...; rename
the files freely). `F9` jumps back to your last save. Then start from it:

```bash
python -m src.agents.train --config nes/SuperMarioBros-Nes --state save-01          # every episode starts there
python -m src.agents.train --config nes/SuperMarioBros-Nes --state save-01,Level2-1 # random pick per episode
python -m src.agents.play  --run runs/SuperMarioBros-Nes/<timestamp> --state save-02
python -m src.manual.manual_play --config nes/SuperMarioBros-Nes --state save-01
```

A name can be your own save, a state that ships with the game (`Level2-1`, ...) or a path to a `.state` file. To make it
the default, set `"state"` in the config (a name or a list). Training copies your own states into the run folder, so a
run stays watchable if you delete or rename them. In the launcher, pick it under **Save state**.

### RAM inspector: find addresses for a new game's reward config

```bash
python -m src.manual.manual_play --config <console>/<Game> --inspect     # or press F2 while playing
```

A cheat-search side panel. `F3` starts a search over all RAM; then after something happens in the game, narrow the
candidates: `1` unchanged, `2` changed, `3` increased, `4` decreased, `5` up by 1, `6` down by 1, `7` equals a value
you type. Example, lives: `F3`, lose a life, `4`; play on safely, `1`; repeat. `F4` switches between 1-byte and
2-byte values (console byte order). `PgUp`/`PgDn` select, `F7` adds the selection to the watch list (type a name),
`Tab` switches to the watch list (`Del` removes), and `F8` writes the watch list into the config's `ram.vars`
(the original is kept as `<config>.json.bak` the first time). Then add `reward`/`done` rules for them. Addresses
already account for `byteswap16`, and the game is frozen while you type.

## Adding a game

Create `configs/<console>/<Game>.json`. `game` is the Stable-Retro id (`python -c "import stable_retro; print(stable_retro.data.list_games())"`).

```jsonc
{
  "game": "SuperMarioBros-Nes-v0", "console": "nes", "state": "Level1-1",
  "frame_skip": 4, "max_episode_steps": 2500,
  "actions": [[], ["RIGHT"], ["RIGHT", "A"]],           // discrete button combos the agent picks from
  "ram": {
    "byteswap16": false,                                // true for Genesis
    "vars": {"x_page": {"address": "0x6D", "type": "u1"}, "x_screen": {"address": "0x86", "type": "u1"},
             "time": {"address": "0x7F8", "type": "d3"}},   // numpy dtype, or dN = N one-digit bytes
    "derived": {"x_pos": {"x_page": 256, "x_screen": 1}}     // weighted sum
  },
  "reward": {"step_penalty": 0.01, "rules": [
    {"var": "x_pos", "op": "delta", "scale": 0.1, "clip": [-0.5, 0.5]},
    {"var": "lives", "op": "decrease", "reward": -15}
  ]},
  "done": {"any": [{"var": "lives", "op": "decrease"}]},
  "train": {"n_steps": 512, "learning_rate": 2.5e-4}      // PPO overrides
}
```

Rule ops: `delta`, `record` (points past this try's best), `increase`, `decrease`, `eq ne lt le gt ge` (with
`value`), `in` (with `values`).

## Layout

```
src/env/base_env.py        console-agnostic Gymnasium env + Backend interface
src/env/retro_backend.py   Stable-Retro backend (raw emulator only)
src/env/pyboy_backend.py   planned
src/env/vec.py             1..16 parallel envs
src/rewards/from_ram.py    reward/done from RAM rules
src/rewards/curiosity.py   RND curiosity bonus (VecEnv wrapper)
src/rewards/auto_find.py   reward finder: guesses score/progress/lives from recorded RAM
src/tools/find_rewards.py  `find-rewards` command (random exploration + analysis)
src/agents/train.py        PPO training
src/agents/play.py         run a trained agent
src/runs.py                run dirs: saved models/checkpoints, episode history
src/tools/graphs.py        live training graphs (tkinter)
src/manual/manual_play.py  human control
src/manual/viewer.py       tiled pygame viewer
src/manual/inspector.py    RAM inspector panel (manual mode)
src/tools/ram_search.py    cheat-search logic + export to config
src/env/states.py          save states (states/<game>/*.state)
src/app.py                 launcher window + exe entry point
packaging/                 Windows exe build (PyInstaller)
configs/<console>/         per-game configs
```

## Roadmap

PyBoy Game Boy backend, DQN option, more games.
