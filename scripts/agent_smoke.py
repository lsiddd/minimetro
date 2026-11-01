#!/usr/bin/env python3
"""Bounded real-engine collection, PPO update, resume and policy evaluation."""
from dataclasses import replace
from pathlib import Path
import tempfile
from minimetro_agent.learning.config import TrainConfig
from minimetro_agent.runtime.training import train
from minimetro_agent.runtime.evaluation import evaluate


def main():
    root = Path(tempfile.mkdtemp(prefix="minimetro-agent-smoke-"))
    config = TrainConfig(episodes=1, workers=1, simulation_workers=1, width=8, graph_layers=0,
                         max_ticks=300, validation_every=0, ppo_epochs=1)
    run = train(config, directory=root / "train")
    train(replace(config, episodes=2), resume=run)
    evaluate(agent="policy", seeds=[57001], checkpoint=run, max_ticks=60, directory=root / "evaluate")
    print(root)


if __name__ == "__main__":
    main()
