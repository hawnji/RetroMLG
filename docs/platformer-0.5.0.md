# Platformer comparison in RetroMLG 0.5.0

The new policy traveled **130% farther on average** from the same starting save. It stalled less often and died more often. Neither policy finished the level. At 100,000 training steps each, the new policy traveled 141% farther.

| Policy | Steps | Mean pixels | Median | Farthest | Stalls | Deaths | Finishes | Mean time without progress |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original checkpoint | 100,000 | 266.8 | 241 | 555 | 20 | 12 | 0 | 11.29 s |
| Platformer checkpoint | 100,000 | 643.2 | 653 | 1,210 | 8 | 24 | 0 | 2.46 s |
| Original final | 2,729,356 | 341.5 | 249.5 | 683 | 18 | 14 | 0 | 6.67 s |
| Platformer final | 262,144 | 786.1 | 674.5 | 1,976 | 5 | 27 | 0 | 2.94 s |

Each row represents 32 stochastic attempts from the same byte-verified save in the NES combination cartridge's first platform level. [Attempt measurements](platformer-0.5.0.csv) include the ending reason and elapsed time. Eight of the new final attempts reached 1,000 pixels. None of the original final attempts did. Deaths before 300 pixels fell from 13 to 9. Death and stall are competing endings. Getting past an early obstacle exposes the player to later hazards.

## Method and limits

Both models were replayed on CPU with their native controller layouts, four frames per decision, and sampling seeds 1000–1031. Distance counts new ground after gaining control. Each evaluation stops at first detected death, flag, five seconds without new ground or 4,500 decisions. No-progress time counts frames after the first half second of each pause. The original training chart counted multi-life timeouts and used a different score. The comparison uses fresh replays with a common endpoint.

The new training used Standard PPO, eight CPU environments, seed 0, 256 steps per rollout per environment and no practice saves, recording or live view. It ran for 514 seconds at about 510 steps/s. The original training used multiple sessions and settings. The checkpoint comparison matches step counts but does not isolate the individual effects of controls, scoring or PPO changes. These are repeated plays of one training run per setup, on one save.

The best policy on four selection seeds (71–74) was saved at 147,456 steps. Three consecutive checks below 80% of its score triggered recovery at steps 196,608 and 262,144. The final weights therefore match the protected policy. The best selection mean was 1,242 pixels, considerably higher than the independent evaluation. In one greedy replay per model the two final policies reached only 254 and 271 pixels respectively. Keep stochastic play enabled for the behavior measured in the table.

## Repeating the comparison

Use your own installed game, trusted model and starting save. Run this command separately for each model and change the output name.

```powershell
python -m src.tools.platform_eval --model PATH_TO_MODEL.zip --state PATH_TO_SAVE.state --out evaluation.json --count 32
```

The repository includes summary measurements only. Game files, starting saves and trained policies stay local.
