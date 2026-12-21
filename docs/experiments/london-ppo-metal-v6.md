# Apple Metal for the London spatial attention encoder

A PPO update of 128 transitions took a median of 678 ms on CPU and 465 ms using Metal on an Apple M1. The GPU finished first in all seven warmed pairs. The first use took 1.13 s with Metal and 0.74 s on CPU. The timing includes computing advantages, four PPO epochs, gradient clipping, attention-gradient checks, AdamW and device transfers. Collection and frozen evaluation ran separately.

The input consists of the final 64 decisions from each of two complete development games. The script collected both from the published update-120 policy with a fixed sampling seed. Each timed repetition began with the same weights and a fresh optimizer. The comparison measures this workload on one machine with other jobs running. It does not measure full-game training throughput or playing strength. [Individual timings](london-ppo-metal-v6.json).

Pass `--ppo-mps-encoder` to the London trainer to use Metal for the spatial encoder during full optimizer minibatches. The original model parameters, optimizer, action heads and value head reside on CPU. A partial minibatch also runs on CPU. Floating-point gradients can differ slightly between devices. The normal evaluation interface loads the resulting model on CPU.

```sh
PYTHONPATH=python python scripts/benchmark_london_ppo_mps.py models/london-attention-1000-v6.pt --repeats 7
PYTHONPATH=python python -m pytest -q python/tests/test_london_mps_ppo_encoder.py
```
