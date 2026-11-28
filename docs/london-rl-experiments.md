# London Normal learning experiments

The targets are means of 1,000, 1,500 and 2,000 delivered passengers over the same 32 London Normal games. Certification uses seeds 890001 through 890032 inclusive. Each frozen policy plays from a fresh city to game over. A game that reaches the one-million-tick safety horizon invalidates the measurement. All seeds count, including immediate losses. Report the frozen checkpoint digest, mean, median, range, individual scores and decision interval.

New policies select parameters on separate development seeds (850001–850016). Seeds 870001–870032 are reserved for independent confirmation. Training receives public game observations and command outcomes. Seed identifiers and future demand stay outside the policy. The 2,000-passenger goal is an absolute benchmark. A percentile relative to human players would require comparable human results.

From the repository root, use an unused run directory to evaluate a frozen model. Running the command again without `--evaluate` audits the stored run and its checkpoint.

```sh
uv run --no-sync python scripts/score_london.py artifacts/agents/london-benchmark --evaluate models/london-normal.pt
```

| Experiment | Evidence and decision |
| --- | --- |
| Starting policy, commit `efe47bf` | 126.625 mean, 133 median, 57–223 range. The 32 games all reached game over. Model SHA-256 `a98ea085fccbee103b008d3e6540c442d3a22ec3c188ee3286a6176c747daeb7`. |
| Single-map specialization | On London seed 42, 2,100 population-search games raised the record from 61 to 239. Another 960 local perturbations reached 240. This specializes to a seen map and supplies no certification evidence. |
| Public legality applied to the original weights | On 32 separate development games the refusal rate fell from 54.23% to 9.83%, while mean deliveries fell from 134.56 to 129.81. Preserve the original policy's behavior. Retrain policies that use this action mask. |
| Failure diagnosis | In the previous 64-game London benchmark, the highest-pressure station on the last observation had an operating train line in 40 games. Of those 40 stations, 37 were circles. More coverage alone cannot prevent these queues. |
