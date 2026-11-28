# Learned service-network edits

For each proposed edit the actor estimates travel from every visible station to each destination shape. Direct travel includes part of the train headway. Transferring between lines adds another wait. The descriptors measure changes in accessibility and capacity, with separate terms for waiting passengers and stations under pressure. A bounded catalog samples insertions, replacements, reversals, line creation, and fleet moves, including a new line and its train as a single command.

A linear critic starts at zero. It compares alternate edits in copies of the public observation with a common, independently drawn demand stream. Each comparison simulates 1,800 ticks and rewards passengers delivered, with penalties for overcrowding. The critic fits differences within each group, so an easy location cannot make every edit look good. A second linear model reranks the critic estimate and service changes. Mirrored perturbations of its weights play whole games on the same pair of training seeds. Only the final passenger counts select the next generation. The deployed model uses the visible map, its trained weights, and the public route preview.

## London Normal under rules v2

The published checkpoint used 12 sequential critic-fitting games followed by eight generations of 14 policies on two seeds each. The pilot used 300 ticks per decision and could try up to four suggestions before advancing the clock. Its mean on 16 development games was 306.1875. The production agent submits one proposal per decision and uses the engine's refusal feedback for future decisions.

| Frozen evaluation | Games | Mean delivered | Median | Range |
| --- | ---: | ---: | ---: | ---: |
| Production development, seeds 850001–850016 | 16 | 256.0625 | 257.5 | 121–446 |
| Independent confirmation, seeds 870001–870032 | 32 | 276.875 | 300.5 | 136–417 |
| Fixed certification, seeds 890001–890032 | 32 | 254.25 | 272 | 76–355 |
| Original London policy, same certification games and engine | 32 | 126.625 | 133 | 57–223 |

All games reached terminal overcrowding. On the 32 certification seeds the actor delivered 127.625 additional passengers per game on average and won 31 paired games. The original actor had SHA-256 `a98ea085fccbee103b008d3e6540c442d3a22ec3c188ee3286a6176c747daeb7`. The v2 export had SHA-256 `84ddbcee0bf1774db2e0cbfe5add3933d89251f9bbdd82e6b267b9792cd242b8`. [Weights](../../models/london-afterstate-v2.pt) · [Individual certification scores](afterstate-london-v2.json)

## Transfer to corrected London Normal rules v3

The v3 export retains every learned coefficient of the v2 actor. Its rules version identifies the corrected Normal-mode demand used for these games. The original policy was also evaluated with its weights held fixed on this engine.

| Frozen evaluation | Games | Mean delivered | Median | Range |
| --- | ---: | ---: | ---: | ---: |
| Production development, seeds 850001–850016 | 16 | 362.6875 | 370.5 | 104–593 |
| Independent confirmation, seeds 870001–870032 | 32 | 370.5 | 399 | 94–536 |
| Fixed certification, seeds 890001–890032 | 32 | 335.4375 | 372.5 | 99–506 |
| Original London policy, same certification games and engine | 32 | 140.8125 | 142 | 54–319 |

All games reached terminal overcrowding. The transferred actor beat the original on every certification seed, averaging 194.625 additional passengers. Its SHA-256 is `552a0b84173bbacb260884cb2ac3097960f3c5b5910ee694ebbf1aab456fffdd`. [Weights](../../models/london-afterstate.pt) · [Individual certification scores](afterstate-london-v3.json)

The desktop agent service loads the v3 actor with this command.

```sh
cargo run --locked -- --agent-model models/london-afterstate.pt --agent-city London
```

## Reconstructing occupied tracks

A train that is still moving along a removed rail can keep its tunnel occupied. On the 16 v3 development recordings, the public geometry preview left 209 refusals among 1,553 proposals. Independently reconstructing the public train poses detected all 204 tunnel refusals. The reconstruction also excluded 11 of 1,344 accepted commands. The five remaining refusals involved pending train movements.

With `--verify-occupied-tracks`, the actor submits the four highest ranked candidates that pass the geometry preview to the same public reconstruction. It returns the first candidate that passes the game's command validator. The preview advances zero ticks and uses its own deterministic hypothesis seed. On the same 16 development seeds, the eight-generation actor improved from 362.6875 to 436.25 passengers and the simulator refused four proposals. At 300 ticks per decision the median of the per-game p95 decision times was 43.9 ms on the development machine.

With `--verify-occupied-tracks --occupancy-shortlist 0`, the reconstructed simulator tests candidates in ranked order until one passes. In a London development game at a 60-tick decision interval, all 143 waits selected by the four-candidate preview had a feasible command further down the ranking. Expanding the search raised that seed from 35 to 700. Across the 16 development seeds the mean rose from 694.8125 to 761.3125 with the same weights.

## Running the training pipeline

The regular training pipeline uses one public proposal per decision during data collection as well as evaluation. The first 12 episodes fit the rollout critic. Each subsequent group of 28 episodes completes one actor generation. Run directories support resuming in either phase.

```sh
uv run --no-sync minimetro-agent train --algorithm afterstate --city London --episodes 236 --workers 2 --simulation-workers 2 --run-dir artifacts/agents/afterstate
uv run --no-sync minimetro-agent export-policy artifacts/agents/afterstate artifacts/agents/afterstate-policy.pt
```

A fresh v3 run with seed 508, 236 London games and 5,178,818 real simulation ticks finished at 280.625 on the 16 development seeds. The mean on the first eight development games was 339.375 after the 12 critic-fitting games, 198.875 after 68 games, 288.625 after 124 and 239.875 after 236. Each point evaluates the frozen actor on the same seeds.
