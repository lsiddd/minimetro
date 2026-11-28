# Learning to play Mini Metro from passenger deliveries

The exported London policy delivered **137.5 passengers per game** across 64 unseen Normal-mode seeds. The strongest hand-written reference delivered 96.1. The paired difference was **41.4 passengers** with a 95% bootstrap interval of [22.3, 59.7]. The actor and references played all 64 seeds at the same decision interval and simulation horizon.

The selected model was **CEM, route features, seed 42**, using the weights saved at training game 960 of 2,000. The model and checkpoint were selected using validation scores. Its weights were trained from scratch using delivered passengers as the reward. Action descriptors, geometric estimates and feedback are computed from public information. The action preference is learned.

This report records the archived rules-v2 policy. The current London benchmark uses the corrected Normal-mode demand and directed train dispatch. [Archived policy](../models/london-normal-v2.pt) · [Original scores and settings](rl-evaluation.json) · [Current results](london-rl-experiments.md)

## London test results

| Policy | Mean passengers | Median | Games at cap | Refused decisions |
| --- | --- | --- | --- | --- |
| CEM, route features, seed 42 | 137.5 | 140.5 | 0 | 50.3% |
| Recurrent PPO, seed 42 | 102.4 | 99.0 | 0 | 51.7% |
| CEM, seed 29 | 132.4 | 128.5 | 0 | 24.6% |
| CEM, seed 113 | 127.8 | 126.0 | 0 | 70.4% |
| CEM, seed 42 | 87.6 | 81.0 | 0 | 67.9% |
| Feasible coverage heuristic | 96.1 | 106.0 | 0 | 28.1% |
| Coverage heuristic | 53.3 | 41.5 | 0 | 68.6% |
| Random atomic actions | 42.1 | 39.5 | 0 | 38.5% |
| Recurrent PPO before training | 14.6 | 14.5 | 0 | 1.0% |
| CEM before training | 4.6 | 5.0 | 0 | 0.0% |

The selected actor beat the feasible heuristic on 47 seeds and scored lower on 17. The heuristic references choose individual edits and the random reference samples individual commands. Learned agents can propose multi-command edits or choose how many decision intervals to wait. The untrained controls use the same architecture and command catalog as their trained counterparts.

## Training and model selection

| Training run | Games played | Games at selected checkpoint | Mean on common validation set | Selection statistic |
| --- | --- | --- | --- | --- |
| Recurrent PPO, seed 42 | 960 | 768 | 97.9 | 89.8 |
| CEM, seed 29 | 2,000 | 1,280 | 122.4 | 113.5 |
| CEM, seed 113 | 2,000 | 1,920 | 121.4 | 112.7 |
| CEM, seed 42 | 1,600 | 1,600 | 98.1 | 87.7 |
| CEM, route features, seed 42 | 2,000 | 960 | 145.5 | 132.2 |

![CEM validation score by training episode for three random seeds and the additional public route features](rl-learning.png)

The five runs played 8,560 training episodes and advanced the simulation 115,191,218 ticks. Within each CEM generation, all 20 candidates played the same two seeds. Repeated games on a seed are counted as separate episodes.

The graph shows the mean of the same 16 validation games at each saved evaluation. Paired seed-42 curves show the two feature sets. The other two CEM curves were collected before refused options began ending at the next decision interval. The recurrent PPO training curve used 12 validation seeds. The selection table reevaluates every finalist on all 16 using the final collector.

## Transfer to other cities

The frozen London weights and the feasible heuristic played 16 unseen seeds in each city. City-specific rules and upgrades were active. Intervals below are separate per-city estimates. The actor delivered more passengers on average in all seven cities. The 95% interval excluded zero in Osaka, Lisbon, New York and Shanghai. It included zero in Paris, Lagos and the Procedural map.

| City | London-trained actor | Feasible heuristic | Paired difference | 95% interval | Actor games at cap |
| --- | --- | --- | --- | --- | --- |
| Paris | 63.2 | 60.9 | 2.3 | [-8.8, 14.6] | 0 |
| Osaka | 170.2 | 106.6 | 63.6 | [47.0, 79.6] | 0 |
| Lisbon | 76.4 | 55.5 | 20.9 | [15.4, 26.6] | 0 |
| NewYork | 88.1 | 69.2 | 18.8 | [0.4, 36.2] | 0 |
| Shanghai | 72.2 | 59.4 | 12.8 | [2.9, 22.8] | 0 |
| Lagos | 76.5 | 73.9 | 2.6 | [-5.6, 10.4] | 0 |
| Procedural | 88.6 | 72.2 | 16.3 | [-0.6, 33.5] | 0 |

## Desktop deployment checks

Using the shipped actor over the desktop Unix socket, all 285 responses matched an independently loaded in-process policy on seed 801337. Polling at regular 60-tick boundaries produced 164 passengers. This exercises request framing, action confirmation, holds and real game commands.

A separate host advanced the actual game at 60 Hz during inference with a 200 ms deadline. Before the fix, the public revision changed as the camera zoomed. The host discarded 320 decisions and scored 33 on seed 801337. Each discarded response was compatible with the public state at the actual application tick when the trace was replayed. The corrected host scored 144 on that seed, recorded 0 stale responses and made 319 requests. Geometry, stock and topology changes still invalidate an incompatible response.

| Wall-clock seed | Learned actor | Feasible heuristic | Stale actor responses | Actor deadline misses |
| --- | --- | --- | --- | --- |
| 801337 | 144 | 117 | 0 | 0 |
| 814021 | 135 | 43 | 0 | 0 |
| 814022 | 213 | 36 | 0 | 0 |
| 814023 | 128 | 99 | 0 | 0 |
| 814024 | 130 | 139 | 0 | 0 |

The rendered desktop game also launched through its production `--agent-model` entry point with the exported weights. By tick 1150, the game had reported 5 accepted edits and delivered 1 passenger. This short smoke test used the Metal renderer and the wheel-installed service.

Seed 801337 diagnosed the original defect. The four additional seeds were reserved before the corrected runs. Their means were 151.5 passengers for the learned actor and 79.2 for the feasible heuristic. Wall-clock results depend on host load and response timing. The 64-seed fixed-tick benchmark above measures playing strength under repeatable conditions.

## Reproduce the run

From the repository root, install the pinned dependencies, start a fresh run, and compare its validation winner on the held-out seeds.

```sh
uv sync --frozen --python 3.11 --extra dev
uv run --no-sync minimetro-agent train --algorithm cem --route-context \
  --run-dir artifacts/agents/reproduce-london --city London --seed 42 \
  --episodes 2000 --workers 20 --threads 1 --simulation-workers 4 \
  --decision-ticks 300 --max-ticks 36000 --episode-retention 4 \
  --validation-every 160 --validation-episodes 16
uv run --no-sync minimetro-agent evaluate --checkpoint artifacts/agents/reproduce-london/best.pt \
  --seeds 730001:730065 --max-ticks 36000 --run-dir artifacts/agents/reproduce-policy-test
uv run --no-sync minimetro-agent evaluate --agent feasible_heuristic --city London \
  --decision-ticks 300 --max-ticks 36000 --seeds 730001:730065 --run-dir artifacts/agents/reproduce-reference
uv run --no-sync minimetro-agent compare artifacts/agents/reproduce-reference \
  artifacts/agents/reproduce-policy-test --objective score_at_horizon
```

To repeat the transfer and live checks with the shipped weights, run

```sh
uv run --no-sync minimetro-agent evaluate --checkpoint models/london-normal-v2.pt --city Osaka --seeds 740001:740017 --max-ticks 36000 --run-dir artifacts/agents/reproduce-osaka
uv run --no-sync minimetro-agent evaluate --checkpoint models/london-normal-v2.pt --realtime --budget-ms 200 --seeds 814021:814025 --max-ticks 36000 --run-dir artifacts/agents/reproduce-wallclock
```

An independent run from zero weights in a clean wheel installation reproduced all 127 weights bit for bit at episode 960. The two runs also matched on all 16 validation scores and 12,752,916 consumed simulation ticks.

SHA-256 of the shipped inference checkpoint is `a98ea085fccbee103b008d3e6540c442d3a22ec3c188ee3286a6176c747daeb7`. The separate training checkpoint digest and full hyperparameters are included in the results JSON.

## Evaluation protocol

Each decision uses the public view of a seeded city and the commands the game accepts from a human player. The score is the number of delivered passengers. A game ends at overcrowding or 36,000 simulation ticks, whichever comes first. The fixed-tick benchmark requests a decision every 300 ticks. A plan can hold for multiple intervals, and public events can interrupt it. All runs use Normal mode.

Each training run selects its best saved checkpoint on validation. The three CEM training seeds were 29, 113 and 42. Seed 42 was also used for the experiment that added route features and for recurrent PPO. The first two CEM runs and the PPO run began during the audit. The final evaluation uses the current simulator and collector for every learned checkpoint. For the last selection, each checkpoint was played again on the same 16 London validation seeds, 910001–910016. The selection statistic was the mean passenger score minus one quarter of its population standard deviation.

The selected weights were exported before testing. A later deployment fix also corrected the benchmark heuristic’s refusal history during camera zoom. All scores and intervals reported for that heuristic were collected again after the fix, using the same seeds and frozen actor. London test seeds 730001–730064 and transfer seeds 740001–740016 are disjoint from validation and from every training episode. Each London row uses the same 64 city layouts and demand streams. The paired confidence interval resamples whole seeds 2,000 times with bootstrap seed 0. It describes variation across games for the frozen weights. Training-seed sensitivity is shown separately by the independently trained runs.

## What changed in the audit

| Area | Defect and correction |
| --- | --- |
| Public observations and actions | Offscreen stops could be dropped from routes and produce fictitious edges or tunnel costs. The simulator preserves their station IDs. Features represent the visible route segments and distinguish Osaka's upgrade offers. |
| Learning | PPO lost its policy gradient on constant-advantage batches and could exceed its minibatch limit. The update now preserves the gradient and reconstructs recurrent state under the current parameters. World-model replay counts transitions actually retained for learning. |
| Collection and deployment | The collector, replayed transitions and socket service disagreed on action outcomes and holds. Learned policies share the episode state that records a choice, confirms it and temporarily excludes a refused command. A refused option releases its slot at the next collection interval. The standard grammar reserves multi-interval holds for waiting. Regression coverage also exercises longer user-defined edit options. |
| Checkpoints and experiments | Finite runs now validate the last batch. A resume verifies log prefixes and the committed checkpoint. Reopening a finished run preserves the existing checkpoint. Comparisons record incompatible conditions and incomplete evaluations. |
| Cost and reproducibility | Native geometry computation reuses public crossings and reprices the edited lines. Compact recordings preserve the observations and commands for playback. Full behavior likelihoods and candidate catalogs can be recorded on request. |
| Map support | Native training, fixed-seed evaluation and desktop playback use the selected city. Regression tests reproduce all eight cities from their seeds, commands and recorded observations. |

The action catalog deliberately bounds the number of candidate edits at each decision. Approximate river and crossing features can disagree with the authoritative geometry when stations are offscreen or trains occupy a retired track. The game can therefore refuse an agent's proposal. The reported rejection rates include those attempts.

On retained rollout traces, 582 of 710 edits rejected for invalid geometry had a visible straight-segment crossing. The same feature was present on 38 of 398 accepted edits. The actor learns a coefficient for this approximate signal. In a local CPU benchmark of public catalogs with 192 candidates and 30 stations, caching the map intersection tests reduced repeated preparation from 38.03 ms to 5.48 ms. In recorded 7–10-station states, computing the four optional route inputs added 0.04–0.49 ms per catalog of 96–192 candidates.

## Repository verification

The final code passed 417 Python tests, 456 Rust tests and 18 script tests on macOS arm64 with Python 3.11. Ruff, mypy, Clippy, Rust formatting, the lockfile check and the repository's architecture checks passed. A clean environment installed a wheel built from the source distribution, trained a CEM run in Osaka, exported its actor and evaluated the exported file. The PPO simulator smoke test also completed collection, an update, resume and checkpoint evaluation.
