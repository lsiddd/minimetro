"""The supported policy representation, explicitly versioned."""

from dataclasses import dataclass

ARCHITECTURE_VERSION = 7


@dataclass(frozen=True)
class ModelConfig:
    width: int = 64
    graph_layers: int = 2
    architecture_version: int = ARCHITECTURE_VERSION
    shaping_coefficient: float = 0.0
    actor_distribution: str = "hierarchical"

    def __post_init__(self):
        if (
            type(self.width) is not int
            or self.width < 1
            or type(self.graph_layers) is not int
            or self.graph_layers < 0
        ):
            raise ValueError("width must be positive and graph_layers nonnegative integers")
        if self.architecture_version != ARCHITECTURE_VERSION:
            raise ValueError(
                "unsupported architecture; historical models require archive/pre-refactor-20261101"
            )
        if self.shaping_coefficient != 0 or self.actor_distribution != "hierarchical":
            raise ValueError("the supported policy uses raw rewards and a hierarchical actor")

    @classmethod
    def from_checkpoint(cls, value):
        if value.get("architecture_version") != ARCHITECTURE_VERSION:
            raise ValueError("checkpoint must declare the supported architecture")
        return cls(**value)
