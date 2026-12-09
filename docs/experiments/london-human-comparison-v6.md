# Comparing a London agent with human players

## What the public results measure

Steam’s London table contained 1,224,931 account entries on November 28, 2026. The median recorded score was 1,041. The 75th, 90th and 95th percentiles were 1,430, 1,895 and 2,261 passengers. Each account can occupy one row per leaderboard, regardless of how many cities the player started. Someone playing once and someone playing a hundred times each contribute one row. The data supports comparisons to ranks among account scores. An average over a player’s attempts requires the individual attempts and their sampling method. [Recorded November ranks](london-steam-2026-11-28.json) · [Valve’s leaderboard specification](https://partner.steamgames.com/doc/features/leaderboards).

On December 9 the public Steam catalog listed 40 boards, including London and London (Extreme). London had 1,226,146 entries. Its row at rank 613,074 still contained a score of 1,041. The sampled rows include an opaque game-specific detail field. Its meaning and any correspondence to the simulator’s station and demand generators were unverified. [December catalog snapshot](london-human-catalog-2026-12-09.json) · [Original Steam catalog](https://steamcommunity.com/stats/287980/leaderboards/?xml=1) · [Sampled London rows](https://steamcommunity.com/stats/287980/leaderboards/325559/?xml=1&start=613070&end=613075).

The original game’s Daily Challenge offers a shared map and records the first attempt. That design can measure first-attempt performance among people who opted in on that day. A community tournament published actual passenger counts over multiple days, with examples on Paris and Washington, DC. The organizers accepted volunteer sign-ups and specified eligible Normal-mode days. The commercial challenge dates and the 32 London v6 certification seeds have no verified mapping. The repository’s Daily mode derives its own London seed from the UTC date. [Developer description](https://dinopoloclub.com/2015/11/07/welcome-to-mini-metro/) · [Developer release notes for repeat attempts](https://store.steampowered.com/oldnews/?appgroupname=Mini+Metro&appids=287980&enddate=1577865600&feed=steam_community_announcements) · [Tournament rules](https://www.reddit.com/r/MiniMetro/comments/j1ghwi/) · [Organizers’ results](https://www.reddit.com/r/MiniMetro/comments/j5wur5/) · [Local daily seed and score logic](../../crates/metro-sim/src/application/session/daily.rs).

We also checked a human London playthrough which measured station appearance times, and an academic human–AI teaming study using the 3D Space Transit game. Neither source supplies an attempt-level distribution for the simulator’s fixed London Normal maps. The sources reviewed through December 9 furnished no paired human score panel for this benchmark. [London playthrough report](https://kertisjones.weebly.com/mini-metro-analysis.html) · [Human–AI teaming study](https://ojs.aaai.org/index.php/AAAI-SS/article/view/35579).

## The certified agent on the scale of Steam's account scores

The median of the 32 official simulated games was **1,371**. On December 9, **71.88–72.03%** of the 1,226,151 account entries on the public London board had scores strictly below 1,371. The bounds come from the ranks of public scores on either side of the threshold. The total entry count stayed constant across all queries. On the same scale, the 1,500-point milestone exceeded 78.13–78.28% of account scores and the 2,000-point milestone exceeded 91.72–91.87%. [Public ranks, scores and query timestamps](london-steam-account-ranks-2026-12-09.json) · [Valve's description of entries per user](https://partner.steamgames.com/doc/features/leaderboards).

All 32 official games and all 32 confirmation games cleared the recorded November account median of 1,041. Eleven official games and seven confirmation games cleared the November 75th percentile of 1,430. The Steam board combines accounts with different numbers of attempts and does not record the simulator's seed panel. A claim about how often this policy beats a person on the same maps needs first-attempt paired scores. [Agent certificate and scores](london-attention-cert-v6/swa160-mask65/README.md) · [November reference scores](london-steam-2026-11-28.json).

## Recording a paired test in this repository

Assign each volunteer a pseudonym such as `p001` and the 32 certification seeds 890001 through 890032. Agree on the checkpoint, seed list, player experience to record, and the rules for pause and speed before collecting results. The December comparison uses the frozen 65-tick policy. Volunteers can practice on other seeds and can play the panel in different preassigned orders. Withhold the agent scores until the volunteer finishes. [Frozen agent and decision interval](london-attention-cert-v6/swa160-mask65/nomination.json).

For one attempt, run this from the checkout with rules v6. Use the same output directory and participant ID for all the volunteer’s maps.

```sh
cargo run --locked --release -- --human-panel artifacts/human-london-v6 --participant p001 --seed 890001
```

The usual graphical controls open directly on a fresh London Normal city. Play to natural overcrowding and close the window. Use the next assigned seed for the next game. The client reserves each participant–seed combination before showing the city. It stores the engine’s delivered-passenger count and elapsed simulation time at natural game over. An early restart seals the attempt as restarted. An ordinary exit marks it interrupted. A crash can leave a reserved or started record open. Launching the same combination a second time preserves the original file and exits. The player’s regular saved game, personal records and preferences are isolated from these games. [Desktop entry point](../../src/main.rs) · [Recorder](../../src/platform/human_panel.rs) · [Shared seed setup](../../crates/metro-sim/src/lib.rs).

After the games, compare the journals with the nominated 65-tick checkpoint. The scorer verifies the archive for this agent and the contents of the desktop attempt journals. Omitting both model arguments reproduces the earlier update-120 comparison.

```sh
python3 scripts/score_london_humans.py artifacts/human-london-v6 \
  --agent-run docs/experiments/london-attention-cert-v6/swa160-mask65 \
  --checkpoint models/london-attention-swa160-mask65-v6.pt
```

The report gives a paired raw score difference for each completed seed. It computes a volunteer’s 32-game mean, wins, ties and losses only after all 32 first attempts finished. It gives the count of volunteers contributing to the group mean. Report the remaining incomplete volunteers as well. A zero-passenger natural loss counts as a completed attempt. An interrupted city keeps its missing result. [Scoring script](../../scripts/score_london_humans.py) · [Per-seed agent scores](london-attention-cert-v6/swa160-mask65/panel.json).

For inference beyond the people and maps tested, account for repeated observations of each participant and each seed. Report the human interface settings alongside the agent’s fixed decision interval of 65 ticks. The client excludes its built-in agent and replay interfaces from this mode. Local journals record what the running client observed. Verifying who used the keyboard, detecting external input automation or authenticating a file modified afterward would require independently observed sessions. The tests use temporary synthetic journals and synthetic game states.
