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

Download `RetroMLG-windows.zip` from the latest **windows-exe** workflow run (Actions tab → run → Artifacts),
or from a GitHub Release, unzip it anywhere, and double-click `RetroMLG.exe`. The launcher has Train /
Watch agent / Play yourself tabs, an Import ROMs button and a Stop button (training saves its model first).
`configs/`, `roms/` and `runs/` sit next to the exe. The same commands work from a terminal:
`RetroMLG.exe train --config nes/SuperMarioBros-Nes --n-envs 8 --watch` (also `play`, `manual`, `import`).
From source, `python -m src.app` opens the same launcher.

Stable-Retro has no Windows wheels, so CI cross-compiles one with MinGW
(`packaging/build_stable_retro_wheel.sh`), then `packaging/build_windows.ps1` runs PyInstaller with CPU-only
PyTorch. Push a `v*` tag to attach the zip to a release.

## ROMs

ROMs aren't included. Put your own legally-owned ROM files in `roms/` and import them:

```bash
python -m src.tools.import_roms roms/
```

Stable-Retro matches them by SHA-1, so the file must be the exact dump it expects
(e.g. *Super Mario Bros. (World)* for `SuperMarioBros-Nes-v0`).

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
- `--resume runs/.../final_model.zip` continues a run. Ctrl+C saves and exits.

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

Outputs go to `runs/<game>/<timestamp>/`: `config.json` (snapshot), `args.json`, `monitor/` (per-env episode CSVs),
`logs/` (progress.csv + TensorBoard: `tensorboard --logdir runs`), `checkpoints/`, `final_model.zip`.

## Watch a trained agent

```bash
python -m src.agents.play --run runs/SuperMarioBros-Nes/<timestamp> --n-envs 4 --speed 2
```

`--speed 1` is real time, `0` uncapped. In the window: `+`/`-` change speed, `0` uncapped, `SPACE` pause, `V` cycle views.
`--view`, `--reset-mode` and `--record` work as in training (Watch videos are saved in the run's `videos/` folder as `watch_<time>_...`) (e.g. `--n-envs 9 --view spotlight --reset-mode sync`).

## Manual mode

```bash
python -m src.manual.manual_play --config nes/SuperMarioBros-Nes
```

Arrows = D-pad, `Z` = B, `X` = A, `Enter` = START, `Right Shift` = SELECT/MODE (`C`, `A/S/D`, `Q/W` for C, Y/X/Z, L/R).
`R` reset, `SPACE` pause, `+`/`-`/`0` speed, `F1` toggle live RAM vars. The overlay shows the same reward the agent gets,
so it's the quickest way to check a reward config.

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

Rule ops: `delta`, `increase`, `decrease`, `eq ne lt le gt ge` (with `value`), `in` (with `values`).

## Layout

```
src/env/base_env.py        console-agnostic Gymnasium env + Backend interface
src/env/retro_backend.py   Stable-Retro backend (raw emulator only)
src/env/pyboy_backend.py   planned
src/env/vec.py             1..16 parallel envs
src/rewards/from_ram.py    reward/done from RAM rules
src/rewards/curiosity.py   RND curiosity bonus (VecEnv wrapper)
src/agents/train.py        PPO training
src/agents/play.py         run a trained agent
src/manual/manual_play.py  human control
src/manual/viewer.py       tiled pygame viewer
src/app.py                 launcher window + exe entry point
packaging/                 Windows exe build (PyInstaller)
configs/<console>/         per-game configs
```

## Roadmap

PyBoy Game Boy backend, DQN option, more games.
