"""Export the published rules-v2 London actor for a frozen rules-v3 comparison."""

import argparse
import hashlib
import io
from pathlib import Path

import torch
from minimetro_agent.artifacts.atomic import atomic_bytes
from minimetro_agent.engine.native import RULES_VERSION
from minimetro_agent.policy.loading import (
    CHECKPOINT_SCHEMA,
    build_model,
    model_config,
    model_payload,
)

REFERENCE_SHA256 = "a98ea085fccbee103b008d3e6540c442d3a22ec3c188ee3286a6176c747daeb7"


def export_reference(source: Path, destination: Path) -> None:
    raw = source.read_bytes()
    if RULES_VERSION != 3 or hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("this comparison requires the published London v2 actor and the v3 engine")
    source_actor = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if source_actor["rules_version"] != 2 or source_actor["schema_version"] != CHECKPOINT_SCHEMA:
        raise ValueError("unexpected source checkpoint version")
    model = build_model(model_config(source_actor["model_config"]))
    model.load_state_dict(source_actor["model_state"], strict=True)
    exported = {
        "schema_version": CHECKPOINT_SCHEMA,
        **model_payload(model),
        "train_config": source_actor["train_config"],
        "training_rules_version": 2,
        "source_checkpoint_sha256": REFERENCE_SHA256,
    }
    for name, tensor in exported["model_state"].items():
        assert torch.equal(tensor, source_actor["model_state"][name])
    output = io.BytesIO()
    torch.save(exported, output)
    atomic_bytes(destination, output.getvalue(), replace=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_reference(args.source, args.destination)
