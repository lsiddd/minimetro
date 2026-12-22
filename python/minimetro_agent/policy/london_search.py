"""Planning from the London player's observations, with independent simulated worlds."""

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from minimetro_agent.contracts import plan, public_observation
from minimetro_agent.engine.native import native_module

from .london_attention import frame
from .london_control_actions import control_plan, control_ticks
from .london_control_state import ControlHistory
from .london_halving import HalvingResult, q_improvement, sequential_halving
from .london_values import discounts, value_estimates

CANDIDATES = 16


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 32
    seconds: int = 20
    workers: int = 4
    scale: float = 5.0
    shaping: float = 1.0

    def __post_init__(self):
        for name, low, high in (("simulations", 16, 32), ("seconds", 20, 40), ("workers", 1, 256)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"search {name} must be an integer in {low}..{high}")
        if (
            any(
                type(x) not in (float, int) or not math.isfinite(x)
                for x in (self.scale, self.shaping)
            )
            or self.scale <= 0
        ):
            raise ValueError("search needs a finite shaping coefficient and positive reward scale")


@dataclass(slots=True)
class Transition:
    delivered: int
    elapsed: int
    before: float
    after: float
    terminal: bool
    accepted: bool


@dataclass
class SearchResult:
    actions: np.ndarray
    tree: HalvingResult
    simulated_ticks: int
    decisions: int
    transition: Transition | None = None
    value_target: np.ndarray | None = None

    @property
    def action(self):
        return self.actions[self.tree.selected]


@dataclass(slots=True)
class _Edge:
    proposals: int = 0
    visits: int = 0
    total: np.ndarray = field(default_factory=lambda: np.zeros(2))
    children: list = field(default_factory=list)

    def child(self, refused, observation):
        # Most edges see just one sensor reading. Compare immutable public snapshots
        # on revisits only. A structural revision alone would miss changes in traffic.
        for previous_refusal, snapshot, node in self.children:
            if previous_refusal == refused and snapshot == observation:
                return node
        node = _Node()
        self.children.append((refused, observation, node))
        return node


class _Node:
    """Use the empirical prior of controls drawn with replacement at an interior node."""

    def __init__(self):
        self.edges: dict[tuple, _Edge] = defaultdict(_Edge)
        self.features = None

    def read(self, observation, history):
        if self.features is None:
            f = frame(observation, history)
            if f.memory:
                self.features = f, history.current.copy()
            return f
        return history.revisit(*self.features)

    def needs_prior(self, proposed):
        return len(self.edges) > 1 or (len(self.edges) == 1 and proposed not in self.edges)

    def choose(self, proposed, prior_value):
        self.edges[proposed].proposals += 1
        if len(self.edges) == 1:
            return proposed, self.edges[proposed]
        edges = list(self.edges.values())
        visits = np.array([e.visits for e in edges])
        completed = (prior_value + sum(e.total for e in edges)) / (1 + visits.sum())
        q = np.array([e.total / e.visits if e.visits else completed for e in edges])
        weights = np.array([e.proposals for e in edges]) * np.exp(q_improvement(q, visits))
        index = int(np.argmax(weights / weights.sum() - visits / (1 + visits.sum())))
        return list(self.edges)[index], edges[index]


@dataclass
class SearchRoot:
    observation: dict
    history: ControlHistory
    actions: np.ndarray
    logp: np.ndarray
    scores: np.ndarray
    rng: np.random.Generator
    temperature: float


class _Search:
    def __init__(self, model, root, config, catalog_pool=None):
        self.catalog_pool = catalog_pool
        self.model = model
        self.observation = root.observation
        self.history = root.history
        self.actions = root.actions
        self.rng = root.rng
        self.config = config
        self.temperature = root.temperature
        self.deadline = self.observation["tick"] + config.seconds * 60
        self.roots = [_Edge() for _ in self.actions]
        self.simulated_ticks = self.decisions = 0

    def evaluate(self, indices):
        seeds = self.rng.integers(0, 2**63, size=len(indices), dtype=np.uint64).tolist()
        workers = min(self.config.workers, len(indices))
        with closing(native_module().fork_public_belief(self.observation, seeds, workers)) as batch:
            return self._simulate(batch, indices)

    def _values(self, frames):
        raw = pad_sequence([torch.from_numpy(f.x) for f in frames], batch_first=True)
        state = self.model.critic(raw, None, frames)
        return value_estimates(self.model.value(state)).numpy()

    def _simulate(self, batch, indices):
        active = list(range(len(indices)))
        observations = [self.observation] * len(indices)
        histories = [self.history.fork() for _ in indices]
        paths: list[list] = [[] for _ in indices]
        edges = [self.roots[i] for i in indices]
        phi = batch.training_potentials()
        depth = 0
        while active:
            # Search a full edit combination. Then let service run to the horizon,
            # stopping for mandatory weekly choices and natural terminal states.
            tail = depth > 4
            actions = {}
            if depth == 0:
                actions = {i: self.actions[j] for i, j in enumerate(indices)}
            else:
                work = [i for i in active if not tail or observations[i]["upgrade_offers"]]
                if work:
                    nodes = [edges[i].child(histories[i].refused, observations[i]) for i in work]
                    # Tail waits don't have tree edges, so their feedback may differ
                    # even if they reach the same mandatory weekly choice.
                    fs = [
                        (frame if tail else node.read)(observations[i], histories[i])
                        for i, node in zip(work, nodes, strict=True)
                    ]
                    for f in fs:
                        f.retain_for_replay = False
                    (proposals,) = self.model.decide(
                        fs,
                        uniforms=self.rng.random((len(fs), 6)),
                        temperature=self.temperature,
                        actions_only=True,
                        _catalog_pool=self.catalog_pool,
                    )
                    values = None
                    for j, (i, node, proposal) in enumerate(
                        zip(work, nodes, map(tuple, proposals.tolist()), strict=True)
                    ):
                        # Only competing proposals need a prior. Keep the full batch
                        # shape for identical critic rounding, including repeated nodes.
                        if values is None and node.needs_prior(proposal):
                            values = self._values(fs)
                        value = None if values is None else values[j]
                        actions[i], edges[i] = node.choose(proposal, value)
            commands, ticks = [], []
            for i in active:
                left = self.deadline - observations[i]["tick"]
                if i in actions:
                    commands.append(control_plan(observations[i], actions[i]))
                    ticks.append(min(control_ticks(actions[i]), left))
                else:
                    commands.append(plan())
                    ticks.append(left)
            result = batch.step_active(
                active, commands, ticks, controls=True, events=not tail, potentials=True
            )
            if result["indices"] != active or any(result["truncated"]):
                raise RuntimeError("incomplete public search transition")
            next_phi = result["potentials"]
            self.decisions += len(actions)
            keep = []
            for j, i in enumerate(active):
                after = result["observations"][j]
                elapsed = result["executed_ticks"][j]
                accepted = result["outcomes"][j]["accepted"]
                if (
                    tail
                    and not elapsed
                    and not after["terminal"]
                    and (not accepted or (i not in actions and not after["upgrade_offers"]))
                ):
                    raise RuntimeError("public search failed to advance the event clock")
                self.simulated_ticks += elapsed
                gamma = discounts(elapsed, after["terminal"])
                reward = result["rewards"][j] + self.config.shaping * (gamma * next_phi[i] - phi[i])
                paths[i].append(
                    (edges[i] if i in actions else None, reward / self.config.scale, gamma)
                )
                histories[i].observe(observations[i]["tick"], commands[j], accepted)
                observations[i] = after
                if not after["terminal"] and after["tick"] < self.deadline:
                    keep.append(i)
            phi, active = next_phi, keep
            depth += 1

        estimates = np.zeros((len(indices), 2))
        live = [i for i, obs in enumerate(observations) if not obs["terminal"]]
        if live:
            fs = [frame(observations[i], histories[i]) for i in live]
            estimates[live] = self._values(fs)
        for i, path in enumerate(paths):
            for edge, reward, gamma in reversed(path):
                estimates[i] = reward + gamma * estimates[i]
                if edge is not None:
                    edge.total += estimates[i]
                    edge.visits += 1
        return estimates


def public_search_rng(seed, decision):
    """Replaying a public choice must not depend on city seeds or batch neighbors."""
    return np.random.default_rng([seed, decision])


@torch.inference_mode()
def prepare_search(model, root, history, rng, *, temperature, compact):
    """Record the root's recurrent state and replay masks in the owning episode."""
    if model.config.get("control_version") != 2 or root.public["terminal"]:
        raise ValueError("planning requires a live London graph control policy")
    actions, logp, scores = model.gumbel_candidates(
        root, CANDIDATES, rng, temperature=temperature, compact=compact
    )
    # The first simulated command commits the encoded root. Its hidden state
    # already summarizes the replay window, which stays with the PPO episode.
    if history.memory and history.pending is not None and history.pending.hidden is not None:
        history = replace(history, memory=())
    return SearchRoot(
        public_observation(root.public, copy=False),
        history,
        actions,
        logp,
        scores,
        rng,
        temperature,
    )


@torch.inference_mode()
def evaluate_search(model, root, config):
    # The simulator owners are idle while the network chooses the next control.
    # Use one free core for legal masks alongside attention, within the search budget.
    parallel = config.workers > 1 and model.legality
    with ThreadPoolExecutor(1) if parallel else nullcontext() as catalog_pool:
        search = _Search(model, root, config, catalog_pool)
        tree = sequential_halving(root.logp, root.scores, config.simulations, search.evaluate)
    return SearchResult(root.actions, tree, search.simulated_ticks, search.decisions)


def search_control(model, root, history, rng, config, *, temperature=1.0, compact=False):
    prepared = prepare_search(model, root, history, rng, temperature=temperature, compact=compact)
    return evaluate_search(model, prepared, config)
