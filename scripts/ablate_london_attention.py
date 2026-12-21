import argparse
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from minimetro_agent.policy.loading import load_policy
from train_london_attention import play


@contextmanager
def neutralize_attention(model):
    def zero(_, inputs, result):
        if isinstance(result, tuple):
            return torch.zeros_like(result[0]), None
        return torch.zeros_like(result)

    with ExitStack() as stack:
        for layer in [*(block.attention for block in model.blocks), model.edge_attention]:
            stack.enter_context(layer.register_forward_hook(zero))
        yield


def paired_scores(weights, seeds, workers):
    session, _ = load_policy(weights)
    model = session.model
    if not isinstance(model.config, dict) or model.config.get("control_version") != 2:
        raise ValueError("expected a relational London control checkpoint")
    c = SimpleNamespace(
        workers=workers,
        interval=session.decision_ticks,
        eval_temperature=session.temperature,
        policy_rng=model.evaluation_rng,
    )

    def scores():
        _, rows = play(model, seeds, c, False)
        return np.array([row["score"] for row in rows])

    intact = scores()
    with neutralize_attention(model):
        muted = scores()
    diff = intact - muted
    resamples = np.random.default_rng(701339).choice(diff, size=(30000, len(seeds))).mean(axis=1)
    return dict(
        seeds=seeds,
        intact=intact.tolist(),
        neutralized=muted.tolist(),
        mean_intact=float(intact.mean()),
        mean_neutralized=float(muted.mean()),
        mean_difference=float(diff.mean()),
        paired_interval_95=np.quantile(resamples, [0.025, 0.975]).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Measure the contribution of attention with the same frozen policy and cities."
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(paired_scores(args.weights, list(range(830001, 830021)), args.workers), indent=2)
    )
