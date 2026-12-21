# London Normal learning experiments

The targets are means of 1,000, 1,500 and 2,000 delivered passengers over the same 32 London Normal games. Certification uses seeds 890001 through 890032 inclusive. Each frozen policy plays from a fresh city to game over. A game that reaches the one-million-tick safety horizon invalidates the measurement. All seeds count, including immediate losses. Report the frozen checkpoint digest, mean, median, range, individual scores and decision interval.

The primary training objective is an attention-based neural policy learned by reinforcement learning from random initialization. The actor chooses both the command and its operands from the public map. Training may continue a checkpoint descended from that random initialization. Human demonstrations and the archived dispatcher supply neither actions nor weights. The results below distinguish pure PPO from experiments that also optimize the neural weights by population search.

New policies select parameters on separate development seeds (850001–850016). Seeds 870001–870032 are reserved for independent confirmation. Training receives public game observations and command outcomes. Seed identifiers and future demand stay outside the policy. The 2,000-passenger goal is an absolute benchmark.

The archived seed 42 result of 2,465 included 304 boardings on removed track under rules v4. The same frozen endpoint policy delivered 908 on this seed under the v5 rules. [Audit, original-game evidence and corrected video](experiments/london-seed42-retired-track.md)

For context, the original game's Steam London leaderboard had 1,224,931 entries on November 28, 2026. Its median was 1,041, its 75th percentile was 1,430, its 90th was 1,895 and its 95th was 2,261. Steam stores one entry per account on a leaderboard. A direct comparison of typical gameplay would require people to play the same seeds under the simulator protocol. [Sampled ranks and score queries](experiments/london-steam-2026-11-28.json) · [Official London leaderboard](https://steamcommunity.com/stats/287980/leaderboards/325559/) · [Steam leaderboard documentation](https://partner.steamgames.com/doc/features/leaderboards)

From the repository root, use an unused run directory to evaluate a frozen model. The archived general London policy ran its unchanged v3-trained weights under rules v5. The command below is for the historical v5 checkout. Rules v6 reject v5 checkpoint metadata. Results in the table below retain their original rules versions. The [seed 42 audit](experiments/london-seed42-retired-track.md) examines a separate endpoint-placement policy. Running the command again without `--evaluate` audits the stored run and its checkpoint.

```sh
uv run --no-sync python scripts/score_london.py artifacts/agents/london-benchmark --evaluate models/london-normal-v5.pt
```

| Experiment | Evidence and decision |
| --- | --- |
| Starting policy, commit `efe47bf`, rules v2 | 126.625 mean, 133 median, 57–223 range. The 32 games all reached game over. Model SHA-256 `a98ea085fccbee103b008d3e6540c442d3a22ec3c188ee3286a6176c747daeb7`. Under the corrected v3 Normal demand the same weights delivered 140.8125, median 142 and range 54–319. [Mode comparison](adr/0003-london-station-service.md) |
| Original policy specialized on seed 42, rules v2 | 2,100 population-search games raised the record from 61 to 239. Another 960 local perturbations reached 240. Continuing from those weights for another 240 games kept the best score at 240 after 3,300 training games. A fresh replay ended at tick 21,173 with the same score. |
| Public legality applied to the original weights | On 32 separate development games the refusal rate fell from 54.23% to 9.83%, while mean deliveries fell from 134.56 to 129.81. Preserve the original policy's behavior. Retrain policies that use this action mask. |
| Failure diagnosis | In the previous 64-game London benchmark, the highest-pressure station on the last observation had an operating train line in 40 games. Of those 40 stations, 37 were circles. More coverage alone cannot prevent these queues. |
| Counterfactual service-network planning | A regression model learned from simulated alternative route edits. With one proposal every 300 ticks its v2 certification mean was 254.25. On v3 the same weights delivered 335.4375, winning all 32 games against the original policy on v3. [Methods and scores](experiments/afterstate.md) |
| Static route layouts, rules v2 | The first learned network evaluator reached 198.25 on eight development games. Adding journey, headway and capacity estimates and a split-and-deploy option reached 302.125. In a losing game, long lines still left a served circle with 15 visible passengers. Public route estimates alone provided limited control over when a train would arrive. |
| Directed train dispatch specialized on seed 42, rules v2 | Starting at 423 with a population-trained general dispatcher, 256 full games at one decision per 180 ticks raised the score to 618. Candidate 229 first reached the score. Two fresh replays each ended at tick 31,078 with 618 delivered, 174 decisions and 20 refusals. The specialist weights are excluded from all multi-map benchmark submissions. |
| Same specialist transferred to rules v3 | Keeping the weights and 180-tick cadence fixed changed the seed-42 score from 618 to 722. Starting from 722, 128 training games on that map reached 866. Two fresh replays ended at tick 45,596 with 866 delivered. |
| Seed 42 at a 90-tick decision interval, rules v3 | A general dispatch model scored 1,107 before local tuning. Of 64 additional candidates trained solely on seed 42, candidate 23 reached 1,289. Two fresh replays and the regular evaluator reproduced the score at tick 55,258. The model chose 618 actions in each game. |
| Longer training on seed 42, rules v3 | The 60-tick service policy started at 1,506 deliveries. A population search on this map raised it to 1,652 in 144 candidates and 1,802 in 384. Candidate 338 first reached 1,802. Two native replays and two packaged public-API replays from a fresh city all ended at tick 65,859 after 1,098 decisions. Changing only the first divergent dispatch and then restoring the original weights raised 1,506 to 1,574. The specialist remains separate from the general benchmarks. [Learning curve and controlled replay](experiments/london-seed42-windows-v3.json) · [Frozen weights](../models/london-seed42-windows.json) |
| Directed dispatch, fixed v3 certification | From zero, 24 parameter vectors per generation played the same two fresh training maps, ranked by cumulative deliveries relative to the other vectors on each map. The deployed weights came from generation 13 on rules v2, after 624 training games and separate development runs. On six v3 development maps those same weights averaged 823.33 at 180 ticks between decisions and 1,280.83 at 60 ticks. The 60-tick policy reached 1,295.8125 on the 32 fixed games (median 1,376, range 187–1,981) and 1,235.6875 on 32 independent games (median 1,270, range 216–1,675). Every game reached terminal overcrowding. [Frozen model](../models/london-dispatch-1000.pt) · [Individual scores and settings](experiments/dispatch-london-v3.json) |
| Directed dispatch with visible occupied tunnels, rules v3 | When a train is visible on the only leg of a line, the preview retains its crossing during a proposed edit. With the same 33 weights and 60-tick interval, the official mean increased from 1,295.8125 to 1,401.6875 on 32 games (median 1,390, range 989–2,002). Seed 890028 reached 2,002. The independent mean increased from 1,235.6875 to 1,373.71875 on another 32 games. The paired 95% bootstrap interval for the mean gain was 19.249 to 210.970 passengers on the official games and 64.375 to 225.063 on the independent games. [Frozen optional profile](../models/london-dispatch-occupied.pt) · [Individual scores and paired comparisons](experiments/dispatch-occupied-london-v3.json) |
| Queue urgency and remaining capacity, rules v3 | Continued the population search from the 33-weight dispatcher. Twelve candidates played the same two fresh training maps. The elite-smoothed mean selected on separate development games disabled three-stop routes. Its 48 active coefficients rank two-stop services, vehicles, carriages and interchanges. The frozen policy averaged 1,583.4375 deliveries on the 32 official games (median 1,580.5, range 1,156–2,062) and 1,511 on the 32 independent games (median 1,515.5, range 1,154–1,769). All 64 ended at natural overcrowding. It improved on the occupied-tunnel policy on 32/32 official seeds and 29/32 independent seeds. [Frozen model](../models/london-dispatch-1500.pt) · [Individual scores, paired comparisons and training lineage](experiments/dispatch-urgency-london-v3.json) |
| Which urgency features helped | On eight fixed development maps, setting all 15 extra coefficients to zero gave a mean of 1,315.625. Enabling the service and vehicle features alone gave 1,393.25, the interchange features alone gave 1,372.625, and both together gave 1,431.75. With all features active, decisions every 45, 60 and 75 ticks yielded means of 1,499.9375, 1,519.0625 and 1,495.6875 on the full 16-map development panel. |
| Cache visible demand and vehicle availability per observation | Precomputing shape counts, unmet demand, trip lengths and nearby trains reproduced all 12,024 recorded decisions of the 33- and 48-weight policies. On the same public frames, process CPU time per decision fell 9.98% for the earlier actor and 8.35% for the current actor. [Timings and binary digests](experiments/dispatch-cache-v3.json) |
| Adaptive dispatch and equipment, rules v3 | A second population search learned when to attempt service and when to send a carriage or interchange along with a transport order. With the late-trained service coefficients and the new timing policy, the frozen 74-weight actor averaged 1,660.78125 on the 32 fixed games (median 1,669.5, range 1,282–2,090) and 1,711.09375 on the 32 independent games (median 1,740.5, range 1,248–2,357). All 64 reached natural overcrowding. On the 16 development games the same service weights averaged 1,593.9375 at fixed 60-tick intervals and 1,647.5 with adaptive service and equipment. [Frozen v3 model](../models/london-dispatch-adaptive-v3.pt) · [Individual scores and paired comparisons](experiments/dispatch-adaptive-london-v3.json) |
| Fixed weekly upgrade preferences | On eight new training maps, comparing all 24 priority orders preserved the learned order of tunnels, interchange, carriage, then line. Sharing identical action prefixes required 3,375,089 game ticks to produce 12,174,603 ticks of terminal trajectories across the 192 candidate-map pairs. |

The dispatcher considers moving a train on an existing line and drawing a two-stop shuttle with a train directed toward the pickup station. Alternatives include installing an interchange, allocating a carriage and waiting. The learned coefficients weigh the visible riders each route can serve, lengths, pressure, occupied seats, competing service and the latest accepted assignments. The live actor receives public command outcomes and acts with frozen weights. Training from zero with this action space is available through `minimetro-agent train --algorithm dispatch`.

Use `--algorithm dispatch --queue-urgency --occupied-tunnels --decision-ticks 60` to train a new 48-weight policy. A pickup gains a feature for how many riders it can board compared with the number needed to bring the queue back within its capacity. A nearly full ring increases the urgency signal sharply. The policy learns how to weigh both signals against the cost of diverting a train already carrying people.

Use `--algorithm dispatch --adaptive-dispatch --occupied-tunnels --decision-ticks 20` to train the adaptive actor from zero.

## London placement clock, rules v6

The frozen 76-parameter dispatcher averaged **808.625** deliveries under rules v5 and **769.90625** under v6 on the same 32 fixed London Normal seeds (890001–890032). Seed 42, excluded from both means, changed from 908 to 766. Each episode ended in overcrowding. The rule change corrects the initial boarding cycle of a locomotive placed partway along a track or at the far end. The weights and 20-tick decision cadence stayed fixed. Earlier v4 certification scores include boarding on retired tracks and cannot count toward the faithful London objective. [Per-seed scores, terminal ticks and checkpoint digest](experiments/london-placement-v6.json) and [original timing evidence](adr/0004-london-train-placement.md).

## Reusing exact river crossings during simulation

Consecutive network edits often recheck the same physical rail paths. A bounded cache compares the exact bits of the polyline and invalidates on changes to the river or island geometry. It caches only whether that path crosses water. Link identity, occupied rails, the tunnel budget and command validation keep their usual rules.

On six complete episodes with a fixed actor, total child-process CPU time fell from 19.64 to 12.30 seconds on macOS arm64 (37.4%). All 635 public observations and command outcomes matched byte for byte, including the terminal scores. This measures the selected workload. Training throughput also includes the neural network and optimizer. [Individual paired timings](experiments/london-tunnel-cache-v6.json). To reproduce the public trajectories, build `cargo build --release -p metro-sim --example london_public` and run `python3 scripts/verify_london_crossings.py target/release/examples/london_public`.

## Attention policies trained from scratch

The primary research track now uses learned self-attention over the visible station, line and train tokens, followed by neural pointer heads for the operands of each game command. Actor and critic start with random weights. Training uses self-play and the simulator's delivered-passenger reward. Potential shaping uses the visible queues and onboard passengers. No demonstration, old dispatcher action, seed ID or future arrival is supplied to the network. A frozen policy is scored on raw deliveries at natural game over. The fixed certification and independent seeds remain unchanged.

Two exploratory population searches under v6 were stopped to prioritize the neural experiments. The 42-weight route-insertion policy reached a development mean of 217.5 on four maps after 15 generations. On one 14-station map it built three routes of lengths 13, 14 and 13 and delivered 134 passengers. A 51-weight policy that could preserve the occupied segment reached 638.33 on six development seeds at generation 3. These are separate sets of development measurements. Neither model was released or submitted for certification.

The first 64-wide network has two Transformer encoder blocks, four attention heads per block and 142,609 trainable parameters. The actor points to operands of a command. The critic estimates future return from the shared encoder. PPO updates the query, key and value projections by backpropagation. Terminal evaluation uses the same frozen policy and command cadence as the collector. An optional public action mask records actual refusals and checks the geometry of proposed edits. An optional training experiment compares several independently sampled first actions from the same training checkpoint. It restores the original city and the sampling stream afterward. The deployed actor has no access to checkpoints or hypothetical futures.

We froze the unmasked policy after 40 updates and compared it with its random initialization on 32 separate diagnostic seeds (840001–840032). The trained model averaged **196.1875** deliveries and the initial greedy model scored zero. Replacing the encoder's learned attention distribution with uniform attention while preserving the value projections and the decoder gave **159.1875**. The trained encoder won 16 pairs, tied two and lost 14. The paired 95% bootstrap interval for its mean advantage was −21.94 to 102.78 passengers. This establishes a behavioral change on these seeds and leaves uncertainty about the magnitude and direction on unseen maps. In this checkpoint 65.5% of decisions were refused. These measurements do not reach the first milestone or supersede the earlier dispatcher. [Paired terminal scores and protocol](experiments/london-attention-diagnostic-v6.json).

The post-game auditor replayed the neural checkpoint's largest diagnostic score (812, seed 840018), its second largest (417, seed 840016) and the first diagnostic seed (88, seed 840001). It independently counted 1,733 boardings. On all 91,910 ticks, waiting and onboard passengers plus deliveries equaled the number generated, and the running score equaled the count of delivery events. No new rider boarded an inactive edge or a withdrawn physical rail, at a wrong origin or during the initial placement hold. These checks cover specific invariants and do not establish equivalence to the entire commercial game. [Reports and compressed input transcripts](experiments/london-v6-service-audit/summary.json).

Build the independent reader with `cargo build --release -p metro-sim --example london_audit`. Replay a stored game with `gzip -dc docs/experiments/london-v6-service-audit/840018.json.gz | target/release/examples/london_audit`. To capture fresh games of frozen weights, run `python scripts/audit_london_attention.py CHECKPOINT OUTPUT --seeds 840018,840016,840001`. The actor receives only public observations and command outcomes. The auditor reads a complete command transcript in a separate simulation and releases its report only after game over.

The production evaluator now runs each frozen city's network at its own tensor shape in evaluation mode, including inside a batch of simulators. On seed 850002, update 64 chose a different locomotive on the same public input at tick 38,400 in training and evaluation modes. The scores were 810 and 755. This was an inference reproducibility issue. The old figures report the trajectories actually played.

A calibrated policy can sample the neural softmax at a fixed temperature. Each city starts the same policy-specific random stream, independent of the simulation seed. Discarding a proposal leaves its draw unchanged. This scheme uses one complete episode per city. On the 16 development games, the 64th PPO update gave a mean of 373 with greedy decoding and 534.0625 at temperature 0.3. Applying the same temperature to update 72 gave 602.875, compared with 485.4375 for greedy decisions. Neither evaluation used the certification panel. [Per-seed scores, run settings and the differing decision](experiments/london-attention-decoding-v6.json).

The training experiment with four short counterfactual continuations reached 193.0 on six development games after 16 PPO updates. We stopped that run and reallocated the compute to refinement of the higher-scoring attention policy. All of those continuations used sampled actions from the network itself.

## Fleet accounting during neural policy evaluation

The second generation of a neural weight search issued 201 accepted locomotive placements on development city 850002, where it delivered 943 passengers. An independent replay observed 201 physical locomotive returns during that game. At most eight locomotives coexisted and the city owned at most eight. Every returned locomotive was empty, stationary at a platform and past the initial placement hold. A direct move between lines can keep the same locomotive entity and does not count as a return.

The auditor checks active and reserved locomotives and carriages against the fleet and counts the weekly grants separately. A regression fixture removes a locomotive between stations and creates a fleet deficit. Both violations prevent certification. [Recorded audit](experiments/london-v6-fleet-audit/850002.json) and [compressed commands](experiments/london-v6-fleet-audit/850002.json.gz).

## First frozen attention policy on the fixed panel

A randomly initialized, 142,609-parameter Transformer trained for 72 PPO updates (576 fresh games). A second RL stage perturbed 44 directions of the learned parameters. Those directions change the family bias, the pointer decoder and the query, key and value matrices in both spatial attention blocks. Candidates in each generation played the same two fresh training cities and were ranked by raw final deliveries. No human game, demonstration, old dispatcher output or handcrafted move score was used. On the 16 development maps, the parent averaged 602.875, generation 2 averaged 694.75 and generation 8 averaged 878.5. These maps include the six used for candidate selection.

Generation 6 was nominated on development results before its first official game. Its 32 terminal scores averaged **769.125**, with median **843** and range **202–1,066**. The independent replays checked **1,381,725 ticks**, **31,143 boardings** and **5,404 locomotive returns**. There were no failures of the recorded service, fleet or score checks. The prior dispatcher averaged 769.90625 on the identical maps and rules, with one command opportunity every 20 ticks. This neural agent acted every 100 ticks. The first target of 1,000 average deliveries remains open on this submission. The [score comparison](experiments/london-attention-cert-v6/g006/report.json), [individual audits](experiments/london-attention-cert-v6/g006/summary.json) and [pre-evaluation nomination](experiments/london-attention-cert-v6/g006/nomination.txt) document the result.

The [frozen checkpoint](../models/london-attention-v6-g006.pt) runs through the regular public and desktop agents. The [PPO parent](../models/london-attention-ppo72-v6.pt) and [directions and returns through generation 6](experiments/london-attention-cert-v6/g006/search-through-generation-6.json.gz) preserve the training lineage. The maintained implementation reconstructed every parameter of generations 1, 2, 4, 6 and 8 exactly from the parent and the recorded vectors on the original machine.

```sh
python scripts/search_london_attention.py models/london-attention-ppo72-v6.pt artifacts/agents/new-search --generations 6
python scripts/audit_london_attention.py models/london-attention-v6-g006.pt artifacts/agents/new-cert --seeds 890001:890033
```

Two alternatives were set aside. A 27,882-parameter neural model jointly ranked complete sampled commands and reached 258.5 on six development maps in its first 40 PPO updates. A separate masked pointer policy reached 676.83 on six maps at update 56. These runs used different actor architectures or training budgets. They do not isolate the causal effect of a mask or a joint decoder.

The frozen decoder now omits value estimation and the operands unused by the chosen command. It retains the reference logit normalization, number of random draws and evaluation mode. Across four complete development games every one of 1,792 action tensors matched the reference and every public command matched its prior recording. Decoder CPU time on those observations fell from 7.58 to 4.44 seconds (41.4%). A second measurement used the first four published certification transcripts without changing weights or commands. The full PPO decoder remains in use for sampling and gradients. [Timings and per-game comparisons](experiments/london-attention-decoder-cpu-v6.json).

To reproduce the second measurement, run `python scripts/benchmark_london_decisions.py models/london-attention-v6-g006.pt /tmp/london-decoder.json docs/experiments/london-attention-cert-v6/g006/{890001,890002,890003,890004}.json.gz`.

## Second certified attention policy

The generation-8 attention network averaged **901.34375** on all 32 fixed maps with an opportunity to act every 65 game ticks. Its median was 980.5 and its scores ranged from 225 to 1,299. Fourteen cities reached 1,000. Its predecessor averaged 769.125, a paired increase of 132.21875 per city. Both the weights and the decision interval changed between these two submissions. The independent auditor recorded 39,761 boardings, 8,406 locomotive returns and 1,495,515 game ticks without a service, inventory or score violation. The benchmark mean remains below 1,000. [Per-map reports](experiments/london-attention-cert-v6/g008-65/summary.json), [paired comparison](experiments/london-attention-cert-v6/g008-65/report.json) and [frozen checkpoint](../models/london-attention-g008-65-v6.pt).

On 16 development maps the same generation-8 weights scored 878.5 at 100 ticks and 996.125 at 65. On six development cities held out of the original weight search, mean scores for intervals of 28, 40, 65, 100 and 140 ticks were respectively 731.67, 785, 1,055.17, 640 and 616.33. Only the time between the actor's input opportunities changed. Simulation time, demand and vehicle speed stayed fixed. [Development records and nomination before scoring](experiments/london-attention-cert-v6/g008-65/nomination.json).

A public replay examined the final station pressure on the 16 development games at 65 ticks. Seven had one station with strictly highest final pressure. All seven were circles and the actor issued at least one accepted directed pickup there in the final 1,800 ticks. In six of those seven games, the station was on no active route at the last decision. The remaining nine maps had ties on the quantized pressure display. These observations motivate tests of service continuity and do not identify a unique failing station in the tied cases. [Recorded public ending measurements](experiments/london-attention-cert-v6/g008-65/development-endings.json).

## The first 1,000 average came from PPO alone

The spatial attention actor at update 120 scored **1,068.6875** raw deliveries on the 32 fixed London Normal maps under rules v6. The median was **1,153.5**, the range was **215–1,385** and **26 of 32** maps reached 1,000. The auditor checked 40,573 boardings and passenger conservation over 1,628,626 game ticks. There were no failures of the service, fleet or score checks. This clears the 1,000 target. The 1,500 and 2,000 targets remain open on this submission. The previous neural submission averaged 901.34375 on the identical maps.

This checkpoint comes directly from training the two-block, four-head, 142,609-parameter Transformer with clipped PPO. Its 120 updates used 960 distinct fresh training cities. The learnable query, key and value matrices received policy gradients. No demonstration or evolutionary fine-tuning entered this lineage. The 16-map development means were 1,111 at temperature 0.3 and 1,039.75 with greedy decoding. We froze the former configuration, with a policy-specific random stream independent of the map and a command opportunity every 100 ticks, before the official evaluation. The score contains only passengers delivered by natural game over.

The [playable policy](../models/london-attention-1000-v6.pt), [fixed-panel scores](experiments/london-attention-cert-v6/ppo120/panel.json), [nomination](experiments/london-attention-cert-v6/ppo120/nomination.json), [training curve and gradient norms](experiments/london-attention-cert-v6/ppo120/learning.json) and [per-game physical audits](experiments/london-attention-cert-v6/ppo120/summary.json) are preserved. Verify the panel with the command below. Append `--auditor target/release/examples/london_audit` to replay every tick again in the independent native verifier.

```sh
python scripts/score_london.py docs/experiments/london-attention-cert-v6/ppo120 --audited-attention models/london-attention-1000-v6.pt
```

## Which controls the certified actor used

We replayed every accepted and rejected command from the official PPO update-120 panel. Each new public observation agreed with the recorded score, tick and acceptance. The equipment was identified from the two offers that were visible **before** each choice.

| Control in the certified actor | Observed use over 32 complete London games |
| --- | --- |
| Weekly equipment | 179 choices. It picked carriages 88 times, two tunnels 63 times, an interchange 24 times and a new line four times. The actor chose tunnels on all 63 occasions they appeared. A new line appeared 115 times. The guaranteed weekly locomotive has a single-button receipt and supplies no strategic choice. |
| Extending routes | All 32 games had an accepted line with more than two stops. There were 1,581 accepted edits setting a line to at least three stops. The longest had seven on seed 890005. |
| Water crossings | The visible tunnel stock showed at least one allocation in every game. Drawing a physical route across water uses the available London tunnel budget. There is no separate bridge-placement order in this city. |
| Station and train upgrades | The actor issued 23 accepted station-interchange installations in 16 games and 15 accepted carriage attachments in 14 games. Selecting equipment and subsequently using it are separate decisions. |

The certified policy could extend an existing line from either end. Its deploy and move commands could only place a train on a two-stop line. If the two stations were part of a longer route, that combined order first replaced the route with the selected pair. All 11,110 accepted line edits bundled with a train command set exactly two stops. It had no dedicated action to insert a particular interior stop or close a loop. These are limitations of the neural action decoder. The game engine supports both. Experimental policies with additional controls are evaluated separately.

[Per-game controls, reward offers and first tunnel allocations](experiments/london-attention-cert-v6/ppo120/controls.json). Reproduce the report with the public runner.

```sh
python3 scripts/inspect_london_controls.py docs/experiments/london-attention-cert-v6/ppo120 target/release/examples/london_public controls.json
```

## Independent confirmation of the first milestone

The same frozen PPO update and policy random stream averaged **1,113.25** raw deliveries on 32 previously unused confirmation cities. The median was **1,125.5**, the range was **548–1,457** and **29 of 32** games reached 1,000. The independent native verifier checked 42,308 boardings and passenger conservation across 1,681,079 ticks. All recorded fleet, service and score checks passed.

The official panel remains 1,068.6875. Pooling both equally sized panels describes 64 complete games, with a mean of 1,090.96875 and 55 games at or above 1,000. The confirmation used the same checkpoint SHA-256 as the official submission. Its scores were unavailable during training and selection of this policy. [Confirmation scores](experiments/london-attention-cert-v6/ppo120/confirmation/panel.json) and [per-game audits](experiments/london-attention-cert-v6/ppo120/confirmation/summary.json).

```sh
python3 scripts/score_london.py docs/experiments/london-attention-cert-v6/ppo120/confirmation --audited-attention models/london-attention-1000-v6.pt --confirmation
```

## Faster simulation of trains finishing a withdrawn track

When a line is edited, a train already on a withdrawn rail must finish that physical segment. The simulator now reuses a previous water-crossing test for the exact same path geometry and terrain. Reservations and tunnel counts are still recomputed from the tracks and trains currently in use.

On six full development games from the frozen g008 actor, the public runner used 19.79 CPU seconds after this change, down from 29.09 (32.0%). All 4,511 public observations and command outcomes matched the old executable byte for byte, including all six natural game overs. The earlier set of 635 observations also reproduced. These timings cover the simulator and public output. Neural inference and training were outside the measurement. [Per-game measurements and digests](experiments/london-occupied-tunnel-cache-v6.json).

```sh
cargo build --release -p metro-sim --example london_public
python3 scripts/verify_london_crossings.py target/release/examples/london_public --occupied
```

## Development pilots after the first milestone

All figures here came from development cities. None qualifies as a new official score.

| Pilot | Comparison at its assigned training budget |
| --- | --- |
| PPO starting at natural prefixes of previous training games | Six-map mean rose from 858 to 960.5 in 16 updates. All prefix actions came from the earlier agent. The stronger spatial PPO actor averaged 1,111 across 16 maps. |
| Attention over individual rail segments | Six-map mean rose from 943.83 to 999.83 within 12 updates. The learned query, key and value projections all received nonzero policy gradients. |
| Attention over the 12 most recent public orders | Its best checkpoint through 12 updates averaged 1,003.8125 on 16 maps, against 996.125 for the same spatial parent. It won nine of the 16 pairs. The six-map mean of the selected checkpoint had been 1,042.67. |
| Neural pointers for five additional route edits | The best six-map mean in ten updates was 985.83, up from 970.5. The new choices included putting a train on an existing long line and inserting a station between two stops. |
| Auxiliary prediction of each station's upcoming pressure | At update six, the six-map mean reached 1,192.5. On all 16 maps it was 1,102.3125 against 1,111 for its spatial parent. A larger quick-screen score did not establish a broad gain. |

The pilots start from different RL checkpoints, so their changes only describe the particular runs. The broader results have priority over the six-map screens. [Paired development scores and pilot budgets](experiments/london-attention-development-pilots-v6.json).

## CPU cost of collecting actions and updating PPO

On 196 public frames from development city 850001, explicitly sampling the masked categorical distributions reduced CPU time for stochastic collection from 6.898 to 6.061 ms per batch of eight on this machine. Sampled actions, random-generator state, log probabilities, entropy and values were identical. For gradient updates we grouped the station, line and train tokens by similar sequence lengths within each optimizer minibatch. The decision heads still saw every row in its original order. The forward pass, clipped PPO loss and backward pass for batches of 128 went from 104.554 to 84.388 ms. The largest absolute parameter-gradient difference on the spatial actor was below 0.000001. Future optimization trajectories can differ because floating-point reductions change slightly.

These are five interleaved measurements of the indicated parts using one CPU thread. They exclude simulation, framing and the optimizer step. The frozen evaluation path did not change. [Benchmark inputs, timing distributions, reproducibility checks and scope](experiments/london-ppo-cpu-v6.json).

A further cache stored the exact water membership of individual rail vertices. All 4,511 public observations and command outcomes matched in the same six development games, but total CPU time only fell from 18.66 to 18.45 seconds in the paired run. We dropped that cache and retained the simpler whole-path implementation.

## Faster legality checks from public geometry

Public route previews now reuse water-intersection results for the same exact ordered polyline on the same city map. The allowed actions are still rebuilt for the current route, visible trains and remaining stock. A thread retains at most 2,048 paths of up to 256 vertices. Longer paths are checked normally.

Across 191 development frames, 5,677 proposed edits produced exactly the same 5,269 admitted indices in their original order. Median CPU time for four passes fell from 3.397 to 3.147 seconds, a 7.35% reduction for this geometry workload. This measurement covers the public legality calculation only. [Paired timings and inputs](experiments/london-public-mask-cpu-v6/result.json). Run `python scripts/verify_london_public_mask.py` with the built extension to verify the complete lists.


## Paired test of the public action mask

With the same PPO update-120 weights, filtering action operands using public geometry raised the mean from 1,090.34 to 1,167.72 on 32 diagnostic cities. The paired median gain was 17 passengers. The mask improved 18 games and lowered 14. Rejections fell from 18.95% to 11.18% of decisions. The independent verifier replayed every command and all 85,701 boardings across both sets of games. These cities had been used for an earlier checkpoint study. [Weights, per-city scores, audit and reproduction](experiments/london-attention-mask-v6/README.md).


## Averaging spatial PPO weights through update 160

An arithmetic mean of the weights at updates 144, 152 and 160 scored 1,247.56 on 16 development cities. On the 32 official cities, its raw mean was **1,059.375** and its median was 1,192. It improved 23 paired scores over update 120, while five games ended below 500. The incumbent mean of 1,068.6875 was higher. One averaged-weight game reached 1,544. The native verifier reproduced the 37,966 boardings in the submission. Its operating conditions were a 100-tick decision interval and unmasked decoding.

A separate screen on six development cities favored the same weights with a 65-tick interval and public legality mask. On all 16 development cities this setting reached 1,337.8125. Simulation time advances at the ordinary rate between input opportunities. [Nomination, raw scores, training lineage and development comparisons](experiments/london-attention-swa160-v6.json).

## Twenty-city test of a faster decision interval and public masking

On 20 diagnostic cities selected in advance, the frozen spatial PPO average scored **1,326.8** at 65 ticks with the public action mask and **1,232.4** at 100 ticks without it. The same weights and policy random stream improved 15 paired scores and lowered five. The median difference was +61.5 passengers. The native verifier reproduced all 40 games and 62,933 boardings. [Paired results, transcripts and reproducible checkpoints](experiments/london-attention-cadence65-v6/README.md).

## Train placement in richer neural action spaces

Two PPO pilots learned additional controls. On development city 850013, a pointer over visible directed track segments made 11 accepted train transfers while retaining the complete line. Eight moves used three-stop lines, one used four stops and two used five stops. At update 12 it averaged 1,218.19 on 16 development cities against 1,247.56 for its spatial parent. [Observed routes and orders](experiments/london-train-controls-v6/long-route.json) · [Paired development scores](experiments/london-train-controls-v6/long-route-development.json)

A separate policy adds a five-position categorical head to the spatial train order. It can choose either endpoint, a quarter, half or three quarters of the directed track. During its first PPO update the attention weights changed and the actor sampled 922 placements away from its parent's default endpoint across six training cities. In a frozen development game on 850013 it finished at 1,466. Fifteen accepted placements used the three interior positions, and three more used the opposite endpoint. On six development cities this checkpoint averaged 1,296.5 against 1,351.17 for the parent at 65 ticks with public masking. [Placement counts and native audit](experiments/london-train-controls-v6/drop.json) · [Complete recorded game](experiments/london-train-controls-v6/drop-game.json.gz)

## The spatial attention agent averages 1,352.59 on the official panel

At 65 ticks with public masking, the frozen PPO weight average achieved 1,352.59375 deliveries on all 32 official cities and 1,340.8125 on the 32 confirmation cities. It beat the previous certified policy on 62 of the 64 paired maps. All 64 games exceeded 1,000. Eleven exceeded or matched 1,500. Every native fleet, passenger and service check passed. Both panel means are below 1,500. [Official and confirmation certificates, weights and reproduction](experiments/london-attention-cert-v6/swa160-mask65/README.md).

On the six development cities 850001–850006, the same masked weights at input intervals of 32, 44, 53, 65 and 78 ticks averaged 752.83, 956.17, 1,295.50, 1,351.17 and 1,345.00 deliveries respectively. The prespecified six-city screen retained 65. On the ten remaining development cities this setting averaged 1,329.8. The policy RNG, evaluation temperature and simulation clock were fixed across the screen.

The certified attention policy also played the historical seed 42 to natural game over and delivered 1,432 passengers. It extended a line to five stops, selected seven weekly rewards and installed two interchanges. The original recorded policy on the same seed drew 1,123 two-stop routes in the v4 game with the boarding bug. [Comparison across the three recordings](experiments/london-seed42-retired-track.md#os-comandos-usados-na-seed-42).

## Controlled follow-ups to the 65-tick attention policy

| Change | Outcome on separate complete games |
| --- | --- |
| Use temperature 0.40 for the action family and 0.22 for its operands | Gained 77.9 passengers on ten development cities after selection on six others. Gained 5.95 on the separate 20-city diagnostic, with 9 wins and 11 losses. Its paired 95% bootstrap interval was −64.0 to +73.7. |
| Add a learned public estimate of acceptance to the train selector | Accepted 60.97% of compound transfers against 51.13% for the parent, over 16 development maps. The paired score gain was 1.06, with 7 wins and 9 losses. |
| Train only three new projections for segment-preserving fleet orders | In six cities the engine accepted 51 such orders, including 45 transfers. The mean after three PPO updates was 1,192.17 against 1,372.67 for the frozen reference. |
| Rank two spatial orders by a learned 16-decision delivery return | Trained and evaluated on 757 paired branches divided by city. The critic ranked 45.3% of the non-tied held-out pairs correctly. On four further cities the mean was 1,286.75 against 1,311.25, with one win. |
| Perturb the two attention blocks and rank by final deliveries on four common fresh cities | In generation one the selected perturbation gained 111.0 points on those four cities and lost 12.0 on six others. In a second generation the selected variant lost 53.25 on the four new search cities and gained 42.83 on its six other cities. |

Each experiment retained the previously certified checkpoint. The calibration diagnostic and the fleet pilot share some map seeds. The rows are separate experiments with different controls. [Paired scores, move counts and held-out comparisons](experiments/london-attention-followups-v6.json).
